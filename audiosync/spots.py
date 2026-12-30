"""Where a dub leaves the video, from short windows alone.

A survey of six windows says a great deal more than whether a pair is one
delay. Windows the waveforms confirmed are each right to a fraction of a
millisecond, so six of them that disagree are not noise: they are the film's
own cuts, or its speed, or both, read at six places. What separates two of
them that differ is found by asking for a window between them, and then one
between those: six short reads place a cut anywhere in twenty-five minutes to
within fifteen seconds.

The other way to know is to lay the dub along the whole video, which places a
cut to the millisecond and costs both files read end to end. A track cannot be
read out of a film without reading the film: 195 MB of a 195 MB test file, and
all thirty gigabytes of a Blu-ray remux. That is minutes a pair from a hard
disk, for a question a dozen windows answer.

Nothing here opens a file. The reads are asked for through a function the
caller gives, which keeps this testable without one.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

# How long a window read between two others is. The survey's own are three
# times that; one this short still confirms on its waveform, and a cut cannot
# be placed closer than the window that reads it.
PROBE_S = 15.0

# The most windows that may be asked for between two of the survey's. A cut
# takes six; a stretch that takes more than this is a different edit
# throughout, and what is known by then says so.
PROBES_PER_GAP = 18

# How many gaps are searched at once.
GAPS_AT_ONCE = 4


@dataclass(frozen=True)
class Read:
    """One window the waveforms confirmed."""

    position_s: float
    length_s: float
    offset_ms: float
    """Where the dub sits, on the clock of the pair's speed: held constant by
    a dub that follows the video, whatever speed it runs at."""
    asked: bool = False
    """Asked for between the survey's windows, not one of them."""

    @property
    def end_s(self) -> float:
        return self.position_s + self.length_s


Probe = Callable[[float, float, float, bool], Optional[Read]]
"""Reads one window from a position, where the dub is expected at one of two
offsets -- or, asked to look anywhere, at neither. None where the waveforms
confirmed nothing."""


@dataclass
class Level:
    """A stretch of the video the dub follows at one offset."""

    reads: List[Read] = field(default_factory=list)

    @property
    def offset_ms(self) -> float:
        return float(np.median([read.offset_ms for read in self.reads]))

    @property
    def survey(self) -> "Level":
        """The survey's own windows in it, or every one where it has under two
        of those: how closely the cuts were looked for never moves the delay."""
        own = [read for read in self.reads if not read.asked]
        return Level(own) if len(own) >= 2 else self

    @property
    def witnesses(self) -> int:
        """How many windows speak for it. One asked for on top of another
        heard the same audio again, and counts for nothing."""
        counted: List[Read] = []
        for read in sorted(self.reads, key=lambda r: r.asked):
            if not read.asked or all(read.end_s <= c.position_s or c.end_s <= read.position_s for c in counted):
                counted.append(read)
        return len(counted)


def on_clock(position_s: float, native_ms: float, speed: float) -> float:
    """An offset between the files as they are, on the clock of ``speed``."""
    return ((position_s + native_ms / 1000.0) * speed - position_s) * 1000.0


def off_clock(position_s: float, offset_ms: float, speed: float) -> float:
    """The inverse of ``on_clock``."""
    return ((position_s + offset_ms / 1000.0) / speed - position_s) * 1000.0


def speed_of(
    windows: Sequence[Tuple[float, float]], measured: float, standards: Sequence[float], tolerance_ms: float
) -> float:
    """The speed the dub runs at, from windows a cut may lie between.

    ``windows`` are (position, native offset). A conversion moves every window
    by the same amount a second, and a cut moves the ones after it once: so
    neighbours are compared, not the whole. At the right speed most of them
    hold the same offset and the ones either side of a cut do not. The speed
    the windows were measured at stands unless a standard conversion explains
    more of the pairs than it does, most of them, and three at the least.
    """
    def holds(speed: float) -> int:
        offsets = [on_clock(position, native, speed) for position, native in windows]
        return sum(1 for a, b in zip(offsets, offsets[1:]) if abs(b - a) <= tolerance_ms)

    best, most = measured, holds(measured)
    for speed in standards:
        count = holds(speed)
        if count >= 3 and 2 * count > len(windows) - 1 and count > most:
            best, most = speed, count
    return best


def _grouped(reads: Sequence[Read], tolerance_ms: float) -> List[Level]:
    levels: List[Level] = []
    for read in sorted(reads, key=lambda r: r.position_s):
        if levels and abs(read.offset_ms - levels[-1].offset_ms) <= tolerance_ms:
            levels[-1].reads.append(read)
        else:
            levels.append(Level([read]))
    return levels


def _between(
    first: Read, second: Read, probe: Probe,
    probe_s: float, tolerance_ms: float, spend: Callable[[], bool],
) -> List[Read]:
    """Windows between two that disagree, each halving where the change can be."""
    found: List[Read] = []
    # A stretch in the middle that read neither: where the video has a scene
    # the dub lacks, there is nothing in it to find.
    blank: Optional[Tuple[float, float]] = None

    def reads(read: Read, side: Read) -> bool:
        return abs(read.offset_ms - side.offset_ms) <= tolerance_ms

    while True:
        # Either side of a blank is closed in on by itself, the wider first.
        left = (first.position_s, blank[0] + probe_s if blank else second.end_s)
        right = (blank[1], second.end_s) if blank else left
        lower, upper = left if left[1] - left[0] >= right[1] - right[0] else right
        # What the dub lacks is part of the span and no doubt about it.
        missing_s = max(0.0, (first.offset_ms - second.offset_ms) / 1000.0)
        if upper - lower <= 2.0 * probe_s or second.end_s - first.position_s - missing_s <= 2.0 * probe_s:
            return found
        middle = (lower + upper - probe_s) / 2.0
        read = None
        # Silence, or talk one track has and the other does not, says nothing
        # about either side. The next scene over usually does.
        spots = [middle] if blank else [middle, middle - 1.5 * probe_s, middle + 1.5 * probe_s]
        for spot in spots:
            if not first.position_s < spot or not spot + probe_s < second.end_s:
                continue
            if not spend():
                return found
            # Anywhere at all is a long search, so it is asked for once.
            read = probe(spot, first.offset_ms, second.offset_ms, spot == middle and not blank)
            if read is not None:
                break
        if read is None:
            if blank is None:
                blank = (middle, middle)
            else:
                blank = (min(blank[0], middle), max(blank[1], middle))
            continue
        found.append(read)
        if reads(read, first):
            first = read
        elif reads(read, second):
            second = read
        else:
            # A third offset between the two: two changes, not one.
            return (
                found + _between(first, read, probe, probe_s, tolerance_ms, spend)
                + _between(read, second, probe, probe_s, tolerance_ms, spend)
            )
        if blank and not (first.position_s < blank[0] and blank[1] < second.end_s):
            # The blank was talk, not a gap: something past it read this side.
            blank = None


def follow(
    last: Read, lost_s: float, probe: Callable[[float], Optional[Read]], probe_s: float, tolerance_ms: float
) -> Read:
    """How far towards ``lost_s``, where nothing was found, the dub still
    holds the offset ``last`` read. Works in either direction."""
    blank_s = lost_s
    while abs(blank_s - last.position_s) > 2.0 * probe_s:
        middle = (last.position_s + blank_s) / 2.0
        read = probe(middle)
        if read is not None and abs(read.offset_ms - last.offset_ms) <= tolerance_ms:
            last = read
        else:
            blank_s = middle
    return last


def lay(
    reads: Sequence[Read], probe: Probe, probe_s: float, tolerance_ms: float, locate: bool = True,
) -> List[Level]:
    """The offsets the dub holds, in order, with each change between them
    closed in on.

    ``probe`` reads ``probe_s`` a time. Offsets closer than ``tolerance_ms``
    are the same. Without ``locate`` windows are asked for only beside an
    offset a single one read, to know whether it is there at all.

    An offset only one window ever read is not one the dub holds: that is what
    music that repeats looks like, and the windows asked for beside it read
    what the rest of the film does.
    """
    reads = sorted(reads, key=lambda r: r.position_s)
    levels = _grouped(reads, tolerance_ms)
    gaps = [
        (before.reads[-1], after.reads[0]) for before, after in zip(levels, levels[1:])
        if locate or min(before.witnesses, after.witnesses) < 2
    ]

    def search(gap: Tuple[Read, Read]) -> List[Read]:
        spent = [0]

        def spend() -> bool:
            spent[0] += 1
            return spent[0] <= PROBES_PER_GAP

        return _between(*gap, probe, probe_s, tolerance_ms, spend)

    if gaps:
        with ThreadPoolExecutor(max_workers=min(GAPS_AT_ONCE, len(gaps)), thread_name_prefix="audiosync-spot") as pool:
            for more in pool.map(search, gaps):
                reads.extend(more)

    levels = _grouped(reads, tolerance_ms)
    while len(levels) > 1:
        lone = next((level for level in levels if level.witnesses < 2), None)
        if lone is None:
            break
        levels = _grouped([read for level in levels if level is not lone for read in level.reads], tolerance_ms)
    return levels


def change_between(before: Level, after: Level) -> Tuple[float, float]:
    """The span a change of offset must begin in: after the last window that
    read the one offset started, and before the first that read the other
    ended -- less the scene itself, where the dub lacks one, since nothing in
    the video can read the second offset until that scene is over."""
    missing_s = max(0.0, (before.offset_ms - after.offset_ms) / 1000.0)
    earliest = before.reads[-1].position_s
    return earliest, max(earliest, after.reads[0].end_s - missing_s)


def starts_at(level: Level) -> float:
    """The offset at the start of the film, from the windows of its first
    stretch. They follow a line where the dub's speed is a hair from the
    standard one, and the delay is where that line starts."""
    if len(level.reads) < 3:
        return level.offset_ms
    positions = np.array([read.position_s for read in level.reads])
    offsets = np.array([read.offset_ms for read in level.reads])
    slope, intercept = np.polyfit(positions, offsets, 1)
    left = float(np.sqrt(np.sum((offsets - (slope * positions + intercept)) ** 2) / (len(offsets) - 2)))
    spread = float(np.sqrt(np.sum((positions - positions.mean()) ** 2)))
    # Only a slope the windows measured (see ``analyze._slope_trust``).
    return float(intercept) if abs(slope) * spread > 5.0 * max(left, 1e-6) else level.offset_ms
