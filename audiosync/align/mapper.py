"""From the evidence to the map: which moment of the dub plays under each
moment of the video.

A dub differs from the video it was made for in a small number of ways, and
each leaves the evidence in a recognisable shape:

*   It runs at another speed (a frame-rate conversion, a drifting clock):
    the lag walks steadily. Found first, and taken off, so that everything
    after it is a constant lag.
*   Something was cut from it, or added to it, or it starts elsewhere: the
    lag is one constant up to a point and another after it.
*   A scene sits somewhere else in it: the same, with the lag going back.
*   Part of it is other material, or silence: no lag fits there at all.

So the map is a handful of *lines* -- a lag, and the part of the video over
which the dub repeats the video at that lag -- and the work is in three
steps that each ask the evidence one kind of question:

1.  ``discover``: which lags exist. Windows of the video are searched for
    in the dub; every lag found is a line.
2.  ``decode``: which line each frame belongs to. The agreement of every
    line is read frame by frame, and the most likely sequence of lines (or
    of nothing) is taken through them, changing line only where the
    evidence pays for the change.
3.  ``place``: where exactly each line starts and stops, from the same
    agreement at fine steps around each change.

Video that no line explains is then searched for in the dub that no line
used -- a scene moved, a short piece between two cuts -- and the steps run
again with what that finds.

The evidence is the waveform (``wave.Waves``) wherever the two tracks share
one, and the band onsets (``rises.Rises``) where they do not. Both answer
through the same few methods; what differs between them is in their
``Tuning``. Where a stretch of dub shares neither with the video -- voices
over another bed, or over none -- the one thing left is that dubbed voices
speak when the original's do, and that is asked last (``Levels.activity``).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from .pcm import SR, Pcm
from .rises import Rises
from .wave import Peak, Waves

LogFn = Callable[[str], None]

# -- speed --------------------------------------------------------------------

SPEED_CLASSES = (1.0, 25.0 / 24.0, 24.0 / 25.0)
"""Speeds tried outright. Anything within a part in a thousand of one of
these is then found from the way the lag walks, so the two PAL conversions
(from 24 and from 23.976) and both NTSC pulls need no entry of their own."""
STANDARD_SPEEDS = (
    1.0,
    1001.0 / 1000.0, 1000.0 / 1001.0,
    25.0 / 24.0, 24.0 / 25.0,
    25025.0 / 24000.0, 24000.0 / 25025.0,
)
"""Exact conversions between the frame rates releases use. A speed measured
to within the evidence's own precision of one of them is that one."""
PROBES = 12
PROBE_MIN_HITS = 3
PROBE_REACH_S = 180.0
SPEED_ROUNDS = 5
WALK_STEP_S = 2.0
"""How far on a probe is measured again to see whether its lag is walking."""
CLASS_REACH = 1.5e-3
"""A lag that walks faster than this is not this speed: what agreed was the
grains a pitch-keeping speed change leaves of the original waveform."""
ANCHORS_MIN = 12
"""A walk is fitted through at least this many anchors where the file has
room for them side by side."""
ANCHORS_MAX = 120
"""...and through no more than this many, spread over the whole of it. What
tells a speed is how far apart the first and last are, which a longer file
gives by itself: a film read every 15 s had five hundred, each a transform
at 16 kHz, to fit a slope a hundred fix as well."""
LEFT_WALK_S = 0.00002
"""A walk measured to be this much or less from the first anchor to the
last is left as it is: a third of a sample."""
SNAP_WALK_S = 0.0003
"""A measured speed is taken for the standard one next to it when the two
would part by less than this over the anchors it was measured from."""
WALK_MAX = 0.12
"""No film is sped or slowed by more than this: a lag walking faster under
the probes is not a speed."""
WALK_ACROSS_SHARE = 0.6
"""This share of the neighbouring probes on one line is a walk, with cuts
between the rest."""
CONTINUE_S = 10.0
"""The window beside a find that must agree too is this long, or the find's
own length if that is shorter (and never under half of it)."""
CONTINUE_REACH_S = 0.05
"""...at the find's lag to within this: what a speed a part in a thousand
out walks between two windows, and more."""

# -- a dub that wanders -------------------------------------------------------

GRAIN_REACH_S = 0.06
"""How far a dub stretched with its pitch kept strays from one lag, at most:
the stretcher lays it down a grain at a time, each where it joins the last
best, and what it makes wanders a frame or so either side of the video's
time without ever settling. Two windows further apart than this are at two
lags."""
GRAIN_SHARE = 0.5
"""Neighbouring windows of a sound dub sit at one lag to a fraction of a
millisecond, and part only at a cut. When this share of them part by more
than the search can misread and less than ``GRAIN_REACH_S``, the dub is
wandering and is laid by its windows (``map_grains``)."""
GRAIN_MIN_WINDOWS = 8
GRAIN_SNAP_S = 0.005
"""A speed read from the windows is the standard one beside it when the two
would part by less than this from the first window to the last: what a
thousand readings a frame out can tell apart, with room."""
GRAIN_MEMORY = 5
"""Windows whose middle lag says where a run of them stands."""
GRAIN_RUN = 2
"""Windows that must stand together to be a stretch; fewer are a window
that lay across a cut, or a repeated cue."""
GRAIN_EDGE_S = 2.0
GRAIN_EDGE_STEP_S = 0.5
"""A cut between two runs is looked for with windows this long, this far
apart: it is placed to about the second of these..."""
GRAIN_FINE_S = 0.5
GRAIN_FINE_STEP_S = 0.1
"""...and then, where windows this short are found on both sides of it, to
about a tenth of a second."""
GRAIN_SEARCH_S = 0.5
GRAIN_EDGE_Z = 6.0
"""A short window says which side of a cut it is on when it is found this
clearly at one lag and no better than three quarters as clearly at the
other."""

# -- discovery ----------------------------------------------------------------

REACH_S = 120.0
STRIDE_SHARE = 0.8
"""A window found just where the last one was, with this share of its frames
agreeing, has said all the next window would: windows overlap by half, so
that one is passed over and the one after it carries on. Anything less -- a
window that moved, that agrees only in part, or that had to be looked for --
and every window is asked again."""
CLOSE_S = 1.0
"""A window is looked for this close to where the last one was found before
it is looked for across REACH_S. Nearly every window of a film is there --
a cut is the exception -- and a search of two seconds of lags is a fortieth
of the work of one of four minutes, which is what a two-hour film spent most
of its time on. A window not found this close is searched as it always was."""
WIDE_AFTER_S = 30.0
"""Audible video that goes by with no window found before one is looked for
in the whole dub."""
MIN_FRAMES = 3
"""Frames that must agree at a lag for it to be real."""
Z_EXACT = 8.0
"""A lag read to the sample is trusted from this agreement up."""

# -- decoding -----------------------------------------------------------------

GAIN_CAP = 12.0
"""No single frame argues more than this, however well it agrees."""
MISS_COST_PER_S = 4.0
"""What a second that does not agree argues against its line, where the pair
agrees nearly everywhere else..."""
MISS_FLOOR_SHARE = 0.02
"""...scaled down as that 'nearly' weakens: in a pair whose shared bed is
buried under dialogue a third of the time, a second without it says little."""
SILENT_COST_PER_S = 24.0
"""A second where the dub is silent under a video that is not."""
SWITCH_COST = 10.0
LEAVE_COST = 8.0
ENTER_COST = 8.0

SILENT_SHARE = 0.03
"""The dub is silent where its level is under this share of its own..."""
SILENT_FLOOR = 1.2
"""...and under this many 16-bit steps as well, in the band the levels are
read in: -80 dBFS. Silence laid where a scene was is digital silence, or a
codec's noise floor. A dialogue-forward mix with its bed ducked sits at -60
to -75 dBFS in its pauses, which is quiet, not missing: the original is not
played over a pause."""
AUDIBLE_SHARE = 0.03
"""The video is audible above this share of its own level."""

# -- placing ------------------------------------------------------------------

"""Two edges this close to what a clean cut would leave are one cut."""
PLATEAU_SHARE = 0.004
"""Places for a cut within this share of the best are as good as the best."""
WEAK_Z = 4.0
# A span shorter than this is too short to ask anything of.
LEAN_MIN_S = 0.15
# What an edge moved outwards by a clean cut must have behind it: less than
# a span argued on its own, since the cut itself argues for it.
CUT_Z = 2.0
"""A line under dialogue is still there when its agreement, added up over
the span, stands this many deviations above nothing."""
VOICE_MIN_S = 3.0
"""Voice activity says nothing over less than this."""
VOICE_Z = 2.5
"""...and over more, the dub's voices follow the video's when their
agreement stands this far above what other lags give..."""
VOICE_R = 0.2
"""...and is at least this in itself."""
VOICE_MARGIN = 0.15
"""...and, where the question is which of two lags they keep, this much
above what the other gives."""
VOICE_DECOYS_S = (-19.0, -14.5, -11.0, -8.3, -6.1, -4.4, 4.7, 6.3, 8.9, 11.7, 15.1, 18.7)
VOICE_WEIGHT = 3.0
MIN_STRETCH_S = 0.25
# The shortest run of a line its lag is measured on again.
SETTLE_MIN_S = 1.0
# A span inside a stretch in which the line does not agree is taken out of
# it from this length up; under it, it is a breath between two notes.
UNMATCHED_MIN_S = 1.0
# The dub falling silent for this long under audible video is a dropout.
SILENT_RUN_S = 0.25
MIN_GAP_S = 0.02
SAME_LAG_S = 0.005
ROUGH_BINS = 2.0
"""A lag no window could read exactly is the search's own reading of it,
good to about one ``Tuning.lag_bin_s`` either way. Two such stretches that
touch, this many bins apart or less, are at one lag."""
"""Two stretches whose lags are this close are one scene of the dub."""
NEAR_LAG_S = 0.1
"""...and this close, the same scene conformed a frame or two apart:
nothing is missing between them, and the worst that playing the dub across
the join can do is put a few seconds this far out of lip-sync, where the
original there is the other language over a scene the dub has. A step
larger than this may be a shot cut out, and is treated as a cut."""
BRIDGE_STEP_S = 2.0
"""A span the dub is audible across but agrees nowhere in, whose two sides
sit up to this far apart, is still the dub's scene with a trim somewhere
inside it..."""
BRIDGE_EXPOSURE_S = 1.0
"""...and so is one the dub lacks more of, in which a trim put in the wrong
place would misplace no more than this much dub. Not one the dub has more
in (an insert): what lies between is then mostly the insert."""
EDGE_CLEAR = 2.0
"""One stretch is clearly better placed than its neighbour when its
agreement, times the share of it that agrees, is this many times the
other's: its edge is where the dub was cut, and the neighbour's -- found
under dialogue, or in the bass alone -- is only where it could first be
heard."""
OTHER_MIN_S = 5.0
"""Under this, nothing can be said about what a span's music is."""
BED_SHARE = 0.25
"""A track has music and effects over a span when its stereo difference is
at least this share of what it typically is."""
REUSE_MIN_S = 0.25
# One claim on a piece of dub is clearly the weaker below this share of the
# other's agreement there.
REUSE_CLEAR = 0.5
# A stretch plays "on either side" of a piece of dub when it has this much
# of its own beyond each end of it.
REUSE_INSIDE_S = 1.0
"""Two stretches playing more than this much of the same dub is one of them
in the wrong place, not an edge a little out."""
MAX_ROUNDS = 24
DRAFTS_WHILE_FINDING = 8
"""How many times the windows found so far are shown as a draft while the
video is still being gone through."""
SKETCH_LAG_S = 0.05
"""Windows this close in lag are one stretch in such a draft."""

# -- rescue -------------------------------------------------------------------

RESCUE_ROUNDS = 4
RESCUE_MIN_S = 0.6
RESCUE_GLOBAL_MIN_S = 4.0
GLOBAL_BUDGET_S = 45.0

FAINT_MIN_S = 20.0
"""Video with nothing placed for this long, and this much dub that nothing
plays, is worth the dear search (``Waves.fine_search``)."""
FAINT_WINDOW_S = 10.0
FAINT_RANGE_S = 240.0
"""Lags asked in one transform: a few million samples, tens of megabytes."""
FAINT_Z = 9.0
"""The tallest of that many lags of noise reaches five or six."""
FAINT_STEP_S = 2.5
"""Once a lag is known, the dub is followed along it in steps this long:
the shortest a bed thirty decibels under the dialogue says anything in..."""
FAINT_STEP_Z = 5.0
"""...each of which agrees at this, to the sample: of the hundred lags
either side that a step is asked about, noise reaches three and a half."""
FAINT_MISSES = 4
"""This many steps in a row that do not agree end the stretch."""
FAINT_BUDGET_S = 30.0

# -- a lag that walks ---------------------------------------------------------

TRACE_MIN_S = 5.0
"""A run between two stretches at least this long may be one in which the
lag walks from the one to the other..."""
TRACE_WALK = 2e-3
"""...when the two are no further apart than a walk this fast would take
them: a scene, or a reel, mastered a touch fast or slow."""
TRACE_PIECE_S = 2.5
"""It is laid in pieces this long, each at the lag read in it: at the
fastest walk followed, no part of a piece is more than 2.5 ms from its
lag."""
TRACE_WINDOW_S = 0.25
"""One reading is this much waveform: short enough that the lag does not
walk out from under it."""
TRACE_READINGS = 5
"""...and a piece is read at up to this many places, of which the best
counts."""
TRACE_REACH_S = 0.004
"""How far from where the last reading puts it a lag is looked for."""
TRACE_MISSES = 2
"""A walk is lost after this many pieces in a row with nothing to read..."""
TRACE_SHARE = 0.6
"""...and is one only if this share of its pieces could be read."""
TRACE_MEET_S = 0.005
"""Followed to its end, it must arrive this close to the stretch after."""


@dataclass
class Hit:
    """A window of the video found in the dub."""

    start_s: float
    length_s: float
    lag_s: float
    z: float
    sign: float
    share: float = 0.0
    """How much of the window agrees at the lag, frame by frame."""


@dataclass
class Line:
    """A lag, and how well the dub repeats the video at it."""

    lag_s: float
    """To the sample, once a window has been measured finely."""
    sign: float
    first: int
    """First frame of the grid the line may own."""
    last: int
    """One past the last."""
    z: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    """Agreement of frames ``first`` to ``last`` (zero where it was not read)."""
    read: List[Tuple[int, int]] = field(default_factory=list)
    """Frame ranges the agreement was read over."""
    silent: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    """Frames where the dub is silent at this lag under an audible video."""
    rough_s: float = 0.0
    """The lag as the wide search read it, which is what later windows of
    the same line are recognised by."""
    banned: List[Tuple[float, float]] = field(default_factory=list)
    exact: bool = False
    """Whether the lag has been measured on frames the line was given (see
    ``_settle_lag``), and not only on the window it was first seen in."""
    """Frame ranges the line may not own: it was placed there on dub that
    another stretch plays, and lost to it."""


@dataclass
class Stretch:
    """A run of the video and what the dub has for it."""

    start_s: float
    end_s: float
    lag_s: Optional[float]
    """None where the dub has nothing that belongs here."""
    sign: float = 1.0
    z: float = 0.0
    """Typical agreement of its frames."""
    covered: float = 0.0
    """Share of its frames that agree."""
    reason: str = ""
    """For an unmatched run. ``head`` and ``tail``: the dub has not begun,
    or has ended. ``lead`` and ``trail``: it is audible before the first
    stretch, or after the last, at that stretch's lag, and agrees with
    nothing. Between two stretches, see ``_between``."""
    start_doubt_s: float = 0.0
    end_doubt_s: float = 0.0
    line: Optional[Line] = None
    step_s: Optional[float] = None
    """For an unmatched run the dub is audible across, with its two sides
    at different lags (``near``, ``step``): where the first side would best
    give way, if the dub is kept across it. At an end of the run when that
    side's stretch is clearly the better placed of the two, and its edge
    therefore the cut; None when neither is, and the middle is as good a
    guess as any."""

    @property
    def length_s(self) -> float:
        return self.end_s - self.start_s


@dataclass
class Mapping:
    speed: float = 1.0
    speed_confirmed: bool = False
    evidence: str = "waveform"
    """``waveform``, ``grains`` or ``bands``: what the two tracks were found
    to share. Grains are the waveform a few tens of milliseconds at a time:
    what a speed change that kept the pitch leaves of it."""
    wander_s: float = 0.0
    """For ``grains``: how far the dub strays either side of the lag it is
    laid at."""
    stretches: List[Stretch] = field(default_factory=list)
    share: float = 0.0
    """Share of frames inside matched stretches that agree: how much of the
    dub is the video's own recording."""
    strength: float = 0.0
    """Typical agreement of the frames that agree."""
    notes: List[str] = field(default_factory=list)
    error: Optional[str] = None

    @property
    def matched(self) -> List[Stretch]:
        return [s for s in self.stretches if s.lag_s is not None]


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _combine(rows: np.ndarray, sign: float) -> np.ndarray:
    """One agreement per frame from the channels': the strongest."""
    return (rows * sign).max(axis=0)


def _frame_of(ev, time_s: float) -> int:
    return int(np.floor(time_s / ev.hop_s))


def _clock(seconds: float) -> str:
    ms = int(round(max(0.0, seconds) * 1000.0))
    hours, rest = divmod(ms, 3_600_000)
    minutes, rest = divmod(rest, 60_000)
    return f"{hours}:{minutes:02d}:{rest / 1000.0:06.3f}"


def confirm(ev, start_s: float, length_s: float, lag_s: float) -> Tuple[int, float, float]:
    """Whether the video's window really is in the dub at ``lag_s``: the
    number of frames that agree, the polarity, and their typical agreement."""
    first = max(0, _frame_of(ev, start_s))
    count = max(1, int((length_s - ev.frame_s) / ev.hop_s) + 1)
    rows = ev.frames(lag_s, first, count, spread=0.5)
    strongest = rows[np.argmax(np.abs(rows), axis=0), np.arange(rows.shape[1])]
    sign = 1.0 if float(strongest.sum()) >= 0 else -1.0
    values = strongest * sign
    good = values >= ev.tune.z_frame
    return int(good.sum()), sign, float(np.median(values[good])) if good.any() else 0.0


def _silence(ev) -> float:
    """The level under which the dub has nothing to hear."""
    return min(SILENT_FLOOR, SILENT_SHARE * ev.levels.level("dub"))


def _quiet_span(ev, lo_s: float, hi_s: float) -> bool:
    """Whether the video has nothing to hear between two times."""
    values = ev.levels.steps("video", lo_s, hi_s)
    if len(values) < 4:
        return True
    return float(np.percentile(values, 90)) < AUDIBLE_SHARE * ev.levels.level("video")


def voices_follow(ev, lag_s: float, lo_s: float, hi_s: float) -> Tuple[float, float]:
    """How the dub's voice activity follows the video's over a span at a
    lag: the agreement itself, and how far it stands above what the same
    span gives at lags where nothing lines up."""
    if hi_s - lo_s < VOICE_MIN_S:
        return 0.0, 0.0
    values = ev.levels.activity(lag_s, lo_s, hi_s)
    if len(values) == 0:
        return 0.0, 0.0
    here = float(values.mean())
    others = []
    for decoy in VOICE_DECOYS_S:
        other = ev.levels.activity(lag_s + decoy, lo_s, hi_s)
        if len(other):
            others.append(float(other.mean()))
    if len(others) < 4:
        return here, 0.0
    return here, (here - float(np.mean(others))) / (float(np.std(others)) + 1e-6)


def wave_lean(ev, line: Line, lo_s: float, hi_s: float) -> float:
    """How far the line's agreement, added up over a span, stands above
    what a span of nothing adds up to.

    Under dialogue each step agrees too faintly to count, but they all lean
    the same way, and a span of nothing leans neither."""
    if hi_s - lo_s < LEAN_MIN_S:
        return float("inf")
    _centres, values = _fine(ev, line, lo_s, hi_s)
    if len(values) == 0:
        return 0.0
    return float(values.mean()) * float(np.sqrt(len(values) / ev.tune.overlap))


def wave_follows(ev, line: Line, lo_s: float, hi_s: float) -> bool:
    """Whether the dub is the video's at the line's lag over a span the
    frames could not vouch for: all the way along it.

    A span that only reaches into the line at one end -- an edge placed a
    fifth of a second late, with a second of something else before it --
    adds up to as much as one that follows the line faintly throughout. So
    each half is asked as well, for the half of it a whole that just
    passes would bring."""
    if wave_lean(ev, line, lo_s, hi_s) < WEAK_Z:
        return False
    if hi_s - lo_s < 4.0 * LEAN_MIN_S:
        return True
    middle = (lo_s + hi_s) / 2.0
    return min(wave_lean(ev, line, lo_s, middle), wave_lean(ev, line, middle, hi_s)) >= WEAK_Z / 2.0


def voices_keep(ev, line: Line, lo_s: float, hi_s: float, rival: Optional[Line] = None) -> bool:
    """Whether the dub's voices keep the video's time at the line's lag.

    Voices keep time loosely -- a few tenths of a second either way reads
    the same -- so where the choice is between this line and a ``rival``
    they only count when they tell the two apart."""
    here, above = voices_follow(ev, line.lag_s, lo_s, hi_s)
    if here < VOICE_R or above < VOICE_Z:
        return False
    if rival is None:
        return True
    other = ev.levels.activity(rival.lag_s, lo_s, hi_s)
    return len(other) == 0 or here - float(other.mean()) >= VOICE_MARGIN


def follows(ev, line: Line, lo_s: float, hi_s: float, rival: Optional[Line] = None) -> bool:
    """Either of the two."""
    return wave_follows(ev, line, lo_s, hi_s) or voices_keep(ev, line, lo_s, hi_s, rival)


# ---------------------------------------------------------------------------
# Speed
# ---------------------------------------------------------------------------


def _continues(ev, start_s: float, length_s: float, lag_s: float) -> bool:
    """Whether the dub is the video's at ``lag_s`` in the window before or
    after one found there, where the evidence needs that asked of it (see
    ``Tuning.continue_z``).

    A window with a cut close on both sides has neither, and is not taken
    on its own word: with this kind of evidence, a piece that short cannot
    be told from a coincidence."""
    need = ev.tune.continue_z
    if need <= 0.0:
        return True
    beside = max(length_s / 2.0, min(length_s, CONTINUE_S))
    for start in (start_s + length_s, start_s - beside):
        lo = max(0.0, start, -lag_s)
        hi = min(ev.video_s, start + beside, ev.dub_s - lag_s)
        if hi - lo < beside / 2.0:
            continue
        peak = ev.refine(lo, hi - lo, lag_s, reach_s=CONTINUE_REACH_S)
        if peak is not None and peak.z >= need and abs(peak.lag_s - lag_s) <= CONTINUE_REACH_S:
            return True
    return False


def _probe(ev, speed: float, times: Sequence[float], reach_s: float) -> List[Hit]:
    ev.set_speed(speed)
    hits: List[Hit] = []
    for t in times:
        peaks = ev.search(t, ev.tune.probe_s, -reach_s, reach_s, count=1)
        if not peaks or peaks[0].z < ev.tune.z_search:
            continue
        frames, sign, _z = confirm(ev, t, ev.tune.probe_s, peaks[0].lag_s)
        if frames >= 2 and _continues(ev, t, ev.tune.probe_s, peaks[0].lag_s):
            hits.append(Hit(t, ev.tune.probe_s, peaks[0].lag_s, peaks[0].z, sign))
    return hits


def _anchors(ev, length_s: float, start_lag_s: float) -> List[Tuple[float, float]]:
    """(time, exact lag) at steps through the video, following the lag from
    one to the next."""
    out: List[Tuple[float, float]] = []
    lag = start_lag_s
    # A short file is stepped through more closely, so that it too has
    # enough of them to fit a walk through: a clip of half a minute had two,
    # and its speed was left at the nearest round figure -- 25/24 for a dub
    # that was 25/23.976.
    span = ev.video_s - length_s - 2.0
    step = max(min(ev.tune.anchor_step_s, max(length_s, span / ANCHORS_MIN)), span / ANCHORS_MAX)
    for t in np.arange(1.0, ev.video_s - length_s - 1.0, step):
        found = None
        for reach in (0.3, REACH_S):
            peaks = ev.search(float(t), length_s, lag - reach, lag + reach, count=1)
            if peaks and peaks[0].z >= ev.tune.z_search:
                found = peaks[0]
                break
        if found is None:
            continue
        exact = ev.refine(float(t), length_s, found.lag_s, reach_s=0.004)
        if exact is None or exact.z < Z_EXACT:
            continue
        lag = exact.lag_s
        out.append((float(t) + length_s / 2.0, exact.lag_s))
    return out


def _slope(anchors: List[Tuple[float, float]], bin_s: float, step_s: float = 15.0) -> Optional[float]:
    """How fast the lag walks, in seconds per second, from anchors that may
    have cuts between them.

    ``step_s`` is how far apart anchors are when a file is short enough to
    have them all (``Tuning.anchor_step_s``). Two with no cut between them
    are no further apart in lag than 50 ms over that, and in proportion
    where a long file's are spread wider: a film's anchors are a minute
    apart, and 24 against 23.976 walks 63 ms between two of them."""
    if len(anchors) < 4:
        return None
    t = np.array([a[0] for a in anchors])
    lag = np.array([a[1] for a in anchors])
    apart = np.diff(t)
    steps = np.diff(lag) / apart
    near = np.abs(np.diff(lag)) < 0.05 * np.maximum(1.0, apart / step_s)
    if near.sum() < 3:
        return None
    rough = float(np.median(steps[near]))
    # Runs with no cut inside, each fitted on its own; the long ones decide.
    flat = lag - rough * t
    breaks = np.where(np.abs(np.diff(flat)) > max(0.0015, 3.0 * bin_s))[0] + 1
    top = bottom = 0.0
    for part_t, part_lag in zip(np.split(t, breaks), np.split(lag, breaks)):
        if len(part_t) < 3:
            continue
        centred = part_t - part_t.mean()
        top += float(np.dot(centred, part_lag - part_lag.mean()))
        bottom += float(np.dot(centred, centred))
    return top / bottom if bottom > 0 else rough


def _walk(ev, hits: List[Hit]) -> Optional[float]:
    """How fast the lag is walking under the probes themselves, in seconds
    per second: each is measured again a little further on. Cuts between
    probes do not enter into it, as they would if the probes were compared
    with each other."""
    steps = []
    for hit in hits:
        peaks = ev.search(hit.start_s + WALK_STEP_S, hit.length_s, hit.lag_s - 0.25, hit.lag_s + 0.25, count=1)
        if peaks and peaks[0].z >= ev.tune.z_search:
            steps.append((peaks[0].lag_s - hit.lag_s) / WALK_STEP_S)
    return float(np.median(steps)) if len(steps) >= PROBE_MIN_HITS else None


def _walk_across(ev, hits: List[Hit]) -> Optional[float]:
    """How fast the lag walks from one probe to the next, in seconds per
    second, where that is what the probes lie along.

    A dub sped up with its pitch kept is the video's waveform in grains,
    each copied whole and laid a little further along. A probe then finds
    the dub, at the lag of whichever grain in it is loudest, and the window
    two seconds on finds another grain or none: nothing under one probe
    says the lag walks. Between probes it does, all along one line. Cuts
    put probes on different lags as well, but by whatever was cut, not in
    proportion to the time between them."""
    if len(hits) < 4:
        return None
    ordered = sorted(hits, key=lambda h: h.start_s)
    apart = np.array([b.start_s - a.start_s for a, b in zip(ordered, ordered[1:])])
    slopes = np.array([b.lag_s - a.lag_s for a, b in zip(ordered, ordered[1:])]) / apart
    walk = float(np.median(slopes))
    if not CLASS_REACH < abs(walk) <= WALK_MAX:
        return None
    # A probe reads the lag somewhere in its own length: that much either
    # way is all two probes on one line may differ by.
    slack = (abs(walk) * ev.tune.probe_s + 10.0 * ev.tune.lag_bin_s) / apart
    along = np.abs(slopes - walk) <= slack
    if along.sum() < 3 or along.mean() < WALK_ACROSS_SHARE:
        return None
    return float(np.median(slopes[along]))


def find_speed(
    ev, log: LogFn, speed: Optional[float] = None, hint: Optional[float] = None,
) -> Tuple[float, bool, float, Optional[float], List[float]]:
    """The speed the dub must be played at, whether the audio bore it out,
    a lag to start looking from, -- when it was not borne out but the lag
    was seen to walk -- the speed that walk implies, and every lag seen on
    the way.

    ``hint`` is such a speed from other evidence, tried first.
    """
    video_s = ev.video_s
    times = [video_s * (i + 0.5) / PROBES for i in range(PROBES)]
    times = [t for t in times if t + ev.tune.probe_s + WALK_STEP_S < video_s] or [0.0]
    native_s = ev.dub.duration_s
    best: Tuple[int, float, List[Hit]] = (0, 1.0, [])
    if speed is not None:
        classes = [speed]
    elif hint is not None:
        classes = [hint] + sorted(SPEED_CLASSES, key=lambda c: abs(c - hint))
    else:
        classes = sorted(SPEED_CLASSES, key=lambda c: (c != 1.0, abs(native_s * c - video_s)))
    implied: Optional[float] = None
    for candidate in classes:
        reach = PROBE_REACH_S + abs(native_s * candidate - video_s)
        hits = _probe(ev, candidate, times, reach)
        walk = _walk(ev, hits) if speed is None else None
        if speed is None and (walk is None or abs(walk) > CLASS_REACH):
            # Not seen to hold under the probes: what they say between them.
            across = _walk_across(ev, hits)
            walk = across if across is not None else walk
        if walk is not None and abs(walk) > CLASS_REACH:
            log(f"speed {candidate:.6f}: {len(hits)} of {len(times)} probes agree, but the lag walks "
                f"{walk * 1000:+.1f} ms/s under them: not this speed")
            implied = candidate / (1.0 + walk)
            continue
        log(f"speed {candidate:.6f}: {len(hits)} of {len(times)} probes agree")
        if len(hits) > best[0]:
            best = (len(hits), candidate, hits)
        if len(hits) >= max(PROBE_MIN_HITS, len(times) // 2):
            break
    count, chosen, hits = best
    if count < min(PROBE_MIN_HITS, len(times)):
        ev.set_speed(speed if speed is not None else 1.0)
        return ev.speed, False, 0.0, implied, []
    ev.set_speed(chosen)
    start_lag = float(np.median([h.lag_s for h in hits]))
    seen = [h.lag_s for h in hits]
    if speed is not None:
        if hasattr(ev, "focus"):
            ev.focus([(h.start_s, h.length_s, h.lag_s) for h in hits])
        return chosen, True, start_lag, None, seen

    spans = [(h.start_s, h.length_s, h.lag_s) for h in hits]
    for round_index in range(SPEED_ROUNDS):
        length = ev.tune.anchor_s[min(round_index, len(ev.tune.anchor_s) - 1)]
        anchors = _anchors(ev, length, start_lag)
        slope = _slope(anchors, ev.tune.lag_bin_s, ev.tune.anchor_step_s)
        if slope is None:
            break
        start_lag = anchors[0][1]
        spans = [(t - length / 2.0, length, lag) for t, lag in anchors]
        seen += [lag for _t, lag in anchors]
        log(f"lag walks {slope * 1e6:+.2f} ppm at {ev.speed:.7f}x ({len(anchors)} anchors)")
        done = abs(slope) < ev.tune.speed_done
        # A walk too slow to need another round is still taken off where it
        # adds up: left in, 0.2 ppm is a millisecond and a half by the end
        # of a film, which the map then lays as a staircase of lags half a
        # millisecond apart, and puts a cut where two of its steps meet.
        if not done or abs(slope) * (anchors[-1][0] - anchors[0][0]) > LEFT_WALK_S:
            ev.set_speed(ev.speed / (1.0 + slope))
        if done:
            break
    # A standard speed within what the anchors could tell apart is that
    # speed: over a short file, a third of a millisecond end to end.
    covered = max(s[0] + s[1] for s in spans) - min(s[0] for s in spans)
    snap = max(ev.tune.speed_snap, SNAP_WALK_S / max(covered, 1.0))
    for standard in STANDARD_SPEEDS:
        if abs(ev.speed / standard - 1.0) < snap:
            ev.set_speed(standard)
            break
    if hasattr(ev, "focus"):
        ev.focus(spans)
    return ev.speed, True, start_lag, None, seen


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------


def _accept(ev, start_s: float, length_s: float, lo_s: float, hi_s: float, count: int = 4) -> List[Hit]:
    hits: List[Hit] = []
    for peak in ev.search(start_s, length_s, lo_s, hi_s, count=count):
        if peak.z < ev.tune.z_search:
            continue
        frames, sign, _z = confirm(ev, start_s, length_s, peak.lag_s)
        if frames >= MIN_FRAMES and _continues(ev, start_s, length_s, peak.lag_s):
            total = max(1, int((length_s - ev.frame_s) / ev.hop_s) + 1)
            hits.append(Hit(start_s, length_s, peak.lag_s, peak.z, sign, frames / total))
    return hits


def _lag_ranges(lags: Sequence[float], reach_s: float, but: Tuple[float, float]) -> List[Tuple[float, float]]:
    """The lags within ``reach_s`` of any of ``lags``, as ranges, less the
    range ``but``."""
    out: List[Tuple[float, float]] = []
    for lag in sorted(lags):
        lo, hi = lag - reach_s, lag + reach_s
        if out and lo <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], hi))
        else:
            out.append((lo, hi))
    pieces: List[Tuple[float, float]] = []
    for lo, hi in out:
        for a, b in ((lo, min(hi, but[0])), (max(lo, but[1]), hi)):
            if b - a > 1.0:
                pieces.append((a, b))
    return pieces


def _sketch(hits: List[Hit]) -> List[Stretch]:
    """The windows found so far as rough stretches, for a draft: windows
    that follow one another at one lag run together."""
    out: List[Stretch] = []
    window = -1.0
    for hit in sorted(hits, key=lambda h: (h.start_s, -h.z)):
        if hit.start_s == window:
            continue   # the same window at a weaker lag
        window = hit.start_s
        last = out[-1] if out else None
        if last is not None and abs(last.lag_s - hit.lag_s) <= SKETCH_LAG_S and hit.start_s <= last.end_s:
            last.end_s = hit.start_s + hit.length_s
        else:
            out.append(Stretch(hit.start_s, hit.start_s + hit.length_s, hit.lag_s))
    return out


def discover(
    ev, start_lag_s: float, progress: Callable[[float], None], seen: Sequence[float] = (),
    show: Optional[Callable[[List[Hit]], None]] = None,
) -> List[Hit]:
    """Every lag at which a window of the video is found in the dub.

    Each window is looked for near the lag the last one was found at, which
    is where it is unless something was cut or moved just there. When it is
    not, it is looked for near every other lag met so far (``seen``: the
    lags the speed was found from, to begin with) -- a cut that takes
    minutes out puts the next scene further off than "near" reaches, and a
    scene that sits elsewhere in the dub further still. When video has gone
    by for a while with nothing found, one window is looked for in the
    whole dub, and then at longer and longer intervals: the dub may simply
    not have this part.

    ``show`` is given the windows found so far, a few times on the way.
    """
    hits: List[Hit] = []
    shown = 0
    lag = start_lag_s
    known: List[float] = []

    def learn(value: float) -> None:
        if not any(abs(value - other) < 1.0 for other in known):
            known.append(value)

    for value in seen:
        learn(value)
    starts = np.arange(0.0, max(ev.tune.step_s, ev.video_s - ev.frame_s), ev.tune.step_s)
    chunk = ev.tune.chunk_s
    lost_s, wait_s = 0.0, WIDE_AFTER_S
    strides = 2.0 * ev.tune.step_s <= chunk
    steady = passed = False
    for index, start in enumerate(starts):
        start = float(start)
        if passed and index + 1 < len(starts):
            passed = False
            if index % 4 == 0:
                progress(index / max(1, len(starts)))
            continue
        near = (lag - REACH_S, lag + REACH_S)
        close = _accept(ev, start, chunk, lag - CLOSE_S, lag + CLOSE_S)
        found = close or _accept(ev, start, chunk, *near)
        # The same lag, whole, twice running: the window that starts half-way
        # through this one is passed over.
        still = (
            len(close) == 1 and abs(close[0].lag_s - lag) <= ev.tune.lag_bin_s and close[0].share >= STRIDE_SHARE
        )
        passed = strides and still and steady
        steady = still
        if not found and not _quiet_span(ev, start, start + chunk):
            for lo, hi in _lag_ranges(known, REACH_S, near):
                found += _accept(ev, start, chunk, lo, hi)
            if not found:
                lost_s += ev.tune.step_s
                if lost_s >= wait_s:
                    found = _accept(ev, start, chunk, -start, ev.dub_s - start - chunk)
                    lost_s, wait_s = 0.0, 2.0 * wait_s
        if found:
            lag = max(found, key=lambda h: h.z).lag_s
            for hit in found:
                learn(hit.lag_s)
            hits.extend(found)
            lost_s, wait_s = 0.0, WIDE_AFTER_S
        if index % 4 == 0:
            progress(index / max(1, len(starts)))
        if show is not None and len(hits) > shown and (index + 1) % max(1, len(starts) // DRAFTS_WHILE_FINDING) == 0:
            shown = len(hits)
            show(hits)
    if show is not None and len(hits) > shown:
        show(hits)
    return hits


def _one_per_window(hits: List[Hit]) -> List[Hit]:
    """Each window at the lag it was found at most clearly, in order."""
    best: dict = {}
    for hit in hits:
        if hit.start_s not in best or hit.z > best[hit.start_s].z:
            best[hit.start_s] = hit
    return [best[start] for start in sorted(best)]


def wanders(ev, hits: List[Hit]) -> bool:
    """Whether the dub strays about the video's time instead of holding it:
    see ``GRAIN_SHARE``."""
    if not hasattr(ev, "fine_search"):
        return False
    found = _one_per_window(hits)
    steps = [
        abs(after.lag_s - before.lag_s) for before, after in zip(found, found[1:])
        if after.start_s - before.start_s <= 2.0 * ev.tune.step_s + 1e-6
    ]
    if len(steps) < GRAIN_MIN_WINDOWS:
        return False
    strayed = sum(1 for step in steps if ROUGH_BINS * ev.tune.lag_bin_s < step <= GRAIN_REACH_S)
    return strayed >= GRAIN_SHARE * len(steps)


def _grain_turn(
    ev, a_lag_s: float, b_lag_s: float, lo_s: float, hi_s: float, fine: bool = False,
) -> Optional[Tuple[float, float]]:
    """Where between two times the dub stops sitting near one lag and starts
    sitting near another, and how surely: the middle of what lies between
    the last short window found at the first and the first found at the
    second, and half the distance between two windows.

    Coarsely with the search, two seconds at a time, which always answers;
    then ``fine`` -- half a second at a time at the full rate -- which
    answers only where windows that short are found on both sides.
    """
    reach = min(GRAIN_REACH_S, abs(a_lag_s - b_lag_s) / 2.0)
    length, step = (GRAIN_FINE_S, GRAIN_FINE_STEP_S) if fine else (GRAIN_EDGE_S, GRAIN_EDGE_STEP_S)

    def clear(start_s: float, lag_s: float) -> float:
        if fine:
            peak = ev.refine(start_s, length, lag_s, reach_s=reach)
            return peak.z if peak is not None else 0.0
        peaks = ev.search(start_s, length, lag_s - GRAIN_SEARCH_S, lag_s + GRAIN_SEARCH_S, count=3)
        return max([p.z for p in peaks if abs(p.lag_s - lag_s) <= reach], default=0.0)

    bar = Z_EXACT if fine else GRAIN_EDGE_Z
    votes: List[Tuple[float, bool]] = []
    for start in np.arange(lo_s, max(lo_s + step, hi_s - length), step):
        first, second = clear(float(start), a_lag_s), clear(float(start), b_lag_s)
        if max(first, second) >= bar and min(first, second) <= 0.75 * max(first, second):
            votes.append((float(start) + length / 2.0, first > second))
    if not votes:
        return None if fine else ((lo_s + hi_s) / 2.0, (hi_s - lo_s) / 2.0)
    # The turn that leaves the fewest windows on the wrong side of it.
    wrong = [
        sum(1 for _at, is_first in votes[:k] if not is_first) + sum(1 for _at, is_first in votes[k:] if is_first)
        for k in range(len(votes) + 1)
    ]
    k = int(np.argmin(wrong))
    if fine and (k < 2 or len(votes) - k < 2 or wrong[k] > 0):
        return None
    before = votes[k - 1][0] if k > 0 else lo_s
    after = votes[k][0] if k < len(votes) else hi_s
    return (before + after) / 2.0, step


def _grain_runs(found: List[Hit]) -> List[List[Hit]]:
    """Windows that stand together, as runs: each within ``GRAIN_REACH_S``
    of where the few before it stand."""

    def level(run: List[Hit], ending: bool) -> float:
        part = run[-GRAIN_MEMORY:] if ending else run[:GRAIN_MEMORY]
        return float(np.median([h.lag_s for h in part]))

    runs: List[List[Hit]] = []
    for hit in found:
        if runs and abs(hit.lag_s - level(runs[-1], True)) <= GRAIN_REACH_S:
            runs[-1].append(hit)
        else:
            runs.append([hit])
    solid: List[List[Hit]] = []
    for run in runs:
        if len(run) < GRAIN_RUN:
            continue
        # With a stray window between them dropped, two runs may be one.
        if solid and abs(level(solid[-1], True) - level(run, False)) <= GRAIN_REACH_S:
            solid[-1].extend(run)
        else:
            solid.append(run)
    return solid


def _grain_walk(runs: List[List[Hit]]) -> Optional[float]:
    """How fast the lag still walks along the runs, in seconds per second:
    one slope through all of them, each about its own middle."""
    above = below = 0.0
    for run in runs:
        if len(run) < GRAIN_MIN_WINDOWS:
            continue
        at = np.array([h.start_s for h in run])
        lag = np.array([h.lag_s for h in run])
        at, lag = at - at.mean(), lag - lag.mean()
        above += float((at * lag).sum())
        below += float((at * at).sum())
    return above / below if below > 0.0 else None


def map_grains(ev, result: Mapping, hits: List[Hit], say: LogFn) -> None:
    """Lay a dub that wanders, from where its windows were found.

    A speed change that keeps the pitch cuts the dub into grains a few tens
    of milliseconds long and lays each where it joins the one before best.
    What comes out follows the video without holding any lag: every window
    of it is found, a frame or so from the last. Lines of exact lags have
    nothing to rest on there -- there are dozens, the path goes from one to
    the next every few seconds, and every step of it is placed as a cut.

    So this dub is laid by its windows: runs of them that stay within
    ``GRAIN_REACH_S`` of one another are a stretch, at their middle lag,
    and where a run gives way to another further off the dub was cut. The
    cut is placed with short windows: to a tenth of a second where they are
    found on both sides of it, to half a second otherwise.
    """
    found = _one_per_window(hits)
    step, chunk = ev.tune.step_s, ev.tune.chunk_s
    solid = _grain_runs(found)
    # The speed, again, from every window: the anchors it was found from
    # are a hundred readings each a frame out, and leave a walk in the lags
    # that the windows -- fifteen times as many -- do not.
    walk = _grain_walk(solid)
    if walk is not None:
        span = found[-1].start_s - found[0].start_s
        speed = ev.speed / (1.0 + walk)
        for standard in STANDARD_SPEEDS:
            if abs(speed / standard - 1.0) * span <= GRAIN_SNAP_S:
                speed = standard
                break
        ratio = speed / ev.speed
        if abs(ratio - 1.0) * span > ROUGH_BINS * ev.tune.lag_bin_s:
            say(f"the windows walk {walk * 1e6:+.2f} ppm at {ev.speed:.7f}x: speed {speed:.7f}")
            # Where each window sits at the new speed: its place in the dub,
            # scaled, less its place in the video.
            found = [
                replace(h, lag_s=(h.start_s + h.length_s / 2.0 + h.lag_s) * ratio - (h.start_s + h.length_s / 2.0))
                for h in found
            ]
            ev.set_speed(speed)
            result.speed = float(speed)
            solid = _grain_runs(found)
    if not solid:
        result.error = "No part of the dub could be matched to the video"
        return

    stretches: List[Stretch] = []
    strays: List[float] = []
    for run in solid:
        lags = np.array([h.lag_s for h in run])
        lag = float(np.median(lags))
        strays.extend(np.abs(lags - lag).tolist())
        windows = int(round((run[-1].start_s - run[0].start_s) / step)) + 1
        stretches.append(Stretch(
            run[0].start_s, run[-1].start_s + run[-1].length_s, lag,
            sign=1.0 if sum(h.sign for h in run) >= 0 else -1.0,
            z=float(np.median([h.z for h in run])), covered=min(1.0, len(run) / max(1, windows)),
        ))
    for index in range(1, len(stretches)):
        last, this = stretches[index - 1], stretches[index]
        need = max(0.0, last.lag_s - this.lag_s)
        middle, doubt = _grain_turn(
            ev, last.lag_s, this.lag_s, solid[index - 1][-1].start_s, solid[index][0].start_s + chunk)
        closer = _grain_turn(
            ev, last.lag_s, this.lag_s, middle - need / 2.0 - GRAIN_EDGE_S, middle + need / 2.0 + GRAIN_EDGE_S,
            fine=True)
        if closer is not None:
            middle, doubt = closer
        cut = min(max(middle - need / 2.0, last.start_s + MIN_STRETCH_S), this.end_s - need - MIN_STRETCH_S)
        last.end_s, this.start_s = cut, cut + need
        last.end_doubt_s = this.start_doubt_s = doubt
        say(f"the dub goes from {last.lag_s:+.3f}s to {this.lag_s:+.3f}s at about {_clock(cut)}")
    # The first and last windows found are the dub's ends where they are the
    # video's.
    first, final = stretches[0], stretches[-1]
    if solid[0][0].start_s <= step:
        first.start_s = max(0.0, -first.lag_s)
    if solid[-1][-1].start_s + chunk >= ev.video_s - step:
        final.end_s = min(ev.video_s, ev.dub_s - final.lag_s)

    starts = len(np.arange(0.0, max(step, ev.video_s - ev.frame_s), step))
    result.evidence = "grains"
    result.share = min(1.0, len(found) / max(1, starts))
    result.strength = float(np.median([h.z for h in found]))
    result.wander_s = float(np.percentile(strays, 95)) if strays else 0.0
    say(f"the dub wanders {result.wander_s * 1000.0:.0f} ms either side of the video's time: a speed change that "
        f"kept the pitch; laid by its windows, {len(stretches)} stretch{'es' if len(stretches) != 1 else ''}")
    result.stretches = _fill_in(ev, [s for s in stretches if s.length_s >= MIN_STRETCH_S], result.notes)
    if not result.matched:
        result.error = "No part of the dub could be matched to the video"


def build_lines(ev, hits: List[Hit], lines: Optional[List[Line]] = None) -> List[Line]:
    """One line per distinct lag among ``hits``, added to ``lines``."""
    lines = list(lines or [])
    total = ev.frame_count
    for hit in sorted(hits, key=lambda h: h.lag_s):
        lo = max(0, _frame_of(ev, hit.start_s - ev.tune.line_margin_s))
        hi = min(total, _frame_of(ev, hit.start_s + hit.length_s + ev.tune.line_margin_s) + 1)
        if hi <= lo:
            continue
        line = next((l for l in lines if abs(l.rough_s - hit.lag_s) <= ev.tune.lag_bin_s), None)
        if line is None:
            # The wide search reads a lag roughly; an edge is placed from
            # fine frames, which need it exactly.
            exact = ev.refine(hit.start_s, hit.length_s, hit.lag_s, reach_s=0.002)
            lag = exact.lag_s if exact is not None and exact.z >= Z_EXACT else hit.lag_s
            line = Line(lag, hit.sign, lo, hi, rough_s=hit.lag_s)
            lines.append(line)
        _read(ev, line, lo, hi)
    for line in lines:
        _grow(ev, line, total)
    return lines


def _read(ev, line: Line, lo: int, hi: int) -> None:
    """Read the line's agreement over frames ``lo`` to ``hi`` (those not
    read yet), widening what it may own to hold them."""
    first, last = min(line.first, lo), max(line.last, hi)
    if first != line.first or last != line.last or len(line.z) != last - first:
        z = np.zeros(last - first, dtype=np.float32)
        if len(line.z):
            z[line.first - first: line.first - first + len(line.z)] = line.z
        line.z, line.first, line.last = z, first, last
    todo = [(lo, hi)]
    for a, b in line.read:
        todo = [piece for x, y in todo for piece in ((x, min(y, a)), (max(x, b), y)) if piece[1] > piece[0]]
    for a, b in todo:
        line.z[a - line.first: b - line.first] = _combine(ev.frames(line.lag_s, a, b - a, spread=0.5), line.sign)
        line.read.append((a, b))
    line.read = _merge_ranges(line.read)


def _merge_ranges(ranges: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    for a, b in sorted(ranges):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def _grow(ev, line: Line, total: int) -> None:
    """Keep reading past each end of what was read while the line still
    agrees there, so a line found in one window is followed as far as it
    goes."""
    edge = max(2, int(1.0 / ev.hop_s))
    step = max(4, int(10.0 / ev.hop_s))
    for _ in range(4000):
        grew = False
        for a, b in list(line.read):
            head = line.z[a - line.first: a - line.first + edge]
            if a > 0 and len(head) and np.mean(head >= ev.tune.z_frame) >= 0.5:
                _read(ev, line, max(0, a - step), a)
                grew = True
            tail = line.z[b - line.first - edge: b - line.first]
            if b < total and len(tail) and np.mean(tail >= ev.tune.z_frame) >= 0.5:
                _read(ev, line, b, min(total, b + step))
                grew = True
        if not grew:
            break


# ---------------------------------------------------------------------------
# Decoding
# ---------------------------------------------------------------------------


def _mark_silence(ev, lines: List[Line], audible: np.ndarray) -> None:
    floor = _silence(ev)
    for line in lines:
        starts = (line.first + np.arange(line.last - line.first)) * ev.hop_s + line.lag_s
        dub = ev.levels.windows("dub", starts, ev.frame_s)
        inside = (starts >= 0) & (starts + ev.frame_s <= ev.dub_s)
        line.silent = inside & (dub < floor) & audible[line.first: line.last]


def agreement_share(ev, lines: List[Line]) -> Tuple[float, float]:
    """Of the frames some line agrees near, the share that agree -- how much
    of the time this pair's shared material can be heard at all -- and how
    strongly those typically agree."""
    if not lines:
        return 0.0, 0.0
    first = min(l.first for l in lines)
    last = max(l.last for l in lines)
    best = np.zeros(last - first, dtype=np.float32)
    for line in lines:
        part = best[line.first - first: line.last - first]
        np.maximum(part, line.z, out=part)
    good = best >= ev.tune.z_frame
    if not good.any():
        return 0.0, 0.0
    # Within a second of a frame that agrees.
    reach = max(1, int(1.0 / ev.hop_s))
    near = np.convolve(good.astype(np.float32), np.ones(2 * reach + 1, dtype=np.float32), mode="same") > 0
    return float(good.sum() / max(1, near.sum())), float(np.median(best[good]))


def decode(ev, lines: List[Line], total: int, share: float, quiet: np.ndarray) -> np.ndarray:
    """The line each frame belongs to (its index), or -1 for none.

    ``quiet`` marks the frames in which the video has nothing to hear: no
    line is expected to agree there, so not agreeing argues nothing."""
    states = len(lines) + 1
    weak = min(1.0, np.log(max(1e-6, 1.0 - share)) / np.log(MISS_FLOOR_SHARE)) if share < 1.0 else 1.0
    miss = max(0.02, MISS_COST_PER_S * ev.hop_s * float(weak))
    gain = np.full((total, states), -np.inf, dtype=np.float32)
    gain[:, 0] = 0.0
    for index, line in enumerate(lines, start=1):
        value = np.clip(line.z - ev.tune.z_zero, -miss, GAIN_CAP)
        still = quiet[line.first: line.last]
        value[still] = np.maximum(value[still], 0.0)
        value[line.silent] -= SILENT_COST_PER_S * ev.hop_s
        for lo_s, hi_s in line.banned:
            # Every frame whose middle lies in the span.
            a = int(np.ceil((lo_s - ev.frame_s / 2.0) / ev.hop_s))
            b = int(np.floor((hi_s - ev.frame_s / 2.0) / ev.hop_s)) + 1
            value[max(a, line.first) - line.first: max(0, min(b, line.last) - line.first)] = -np.inf
        gain[line.first: line.last, index] = value

    score = np.full(states, -np.inf, dtype=np.float64)
    score[0] = 0.0
    back = np.zeros((total, states), dtype=np.int16)
    ids = np.arange(1, states)
    for frame in range(total):
        row = gain[frame].astype(np.float64)
        mine = score[1:]
        order = np.argsort(mine)
        top = int(order[-1])
        # The best line to have come from, for each line: the best other one.
        other = np.full(states - 1, top, dtype=np.int64)
        if len(order) > 1:
            other[top] = int(order[-2])
            from_line = mine[other] - SWITCH_COST
        else:
            from_line = np.full(states - 1, -np.inf)
        choice = np.stack([mine, from_line, np.full(states - 1, score[0] - ENTER_COST)])
        pick = np.argmax(choice, axis=0)
        lines_now = choice[pick, np.arange(states - 1)] + row[1:]
        source = np.where(pick == 0, ids, np.where(pick == 1, other + 1, 0))
        leave = mine[top] - LEAVE_COST
        if leave > score[0]:
            none_now, none_source = leave + row[0], top + 1
        else:
            none_now, none_source = score[0] + row[0], 0
        score = np.concatenate([[none_now], lines_now])
        back[frame, 0] = none_source
        back[frame, 1:] = source
    path = np.zeros(total, dtype=np.int64)
    state = int(np.argmax(score))
    for frame in range(total - 1, -1, -1):
        path[frame] = state
        state = int(back[frame, state])
    return path - 1


def _runs(path: np.ndarray) -> List[Tuple[int, int, int]]:
    """(state, first frame, one past the last) for each run of the path."""
    if len(path) == 0:
        return []
    cuts = np.flatnonzero(np.diff(path)) + 1
    edges = np.concatenate([[0], cuts, [len(path)]])
    return [(int(path[a]), int(a), int(b)) for a, b in zip(edges[:-1], edges[1:])]


# ---------------------------------------------------------------------------
# Placing
# ---------------------------------------------------------------------------


def _fine(ev, line: Line, lo_s: float, hi_s: float) -> Tuple[np.ndarray, np.ndarray]:
    """The line's agreement at fine steps between two times."""
    lo_s = max(0.0, lo_s)
    count = max(1, int((hi_s - lo_s) / ev.fine_step_s))
    centres, rows = ev.fine_frames(lo_s, count, line.lag_s)
    # The channels added, not the stronger of them: the stronger of two
    # averages above nothing where nothing lines up, and what is asked of
    # these values is exactly whether they average above nothing.
    return centres, rows.sum(axis=0) * (line.sign / np.sqrt(len(rows)))


def _edge_time(ev, centres: np.ndarray, index: int) -> float:
    """The time between fine step ``index - 1`` and ``index``."""
    if index <= 0:
        return float(centres[0] - ev.fine_step_s / 2.0)
    if index >= len(centres):
        return float(centres[-1] + ev.fine_step_s / 2.0)
    return float((centres[index - 1] + centres[index]) / 2.0)


def place_edge(ev, line: Line, near_s: float, ending: bool) -> Tuple[float, float]:
    """Where the line stops (or starts) agreeing, near ``near_s``, and how
    far that could be out.

    The agreement is high on the line's side of the edge and nothing on the
    other. The edge is put where that split fits best: every step counted
    for the line when it is above half the line's own level here, against
    it when below."""
    reach = ev.tune.edge_reach_s
    centres, values = _fine(ev, line, near_s - reach, near_s + reach)
    third = max(1, len(values) // 3)
    inside = values[:third] if ending else values[-third:]
    evidence = values - max(0.25, 0.5 * float(np.mean(inside)))
    run = np.concatenate([[0.0], np.cumsum(evidence)])
    scores = (2.0 * run - run[-1]) if ending else (run[-1] - 2.0 * run)
    index = int(np.argmax(scores))
    # Doubt: how far the nearest agreeing step on the line's side is.
    good = evidence > 0
    side = good[:index] if ending else good[index:]
    if side.any():
        away = (len(side) - 1 - int(np.flatnonzero(side)[-1])) if ending else int(np.flatnonzero(side)[0])
    else:
        away = len(side)
    return _edge_time(ev, centres, index), away * ev.fine_step_s


def place_cut(
    ev, before: Line, after: Line, end_s: float, start_s: float, hole_s: float, voices: bool = False,
) -> Tuple[float, float]:
    """Both edges of a clean edit as one question.

    Where the dub was simply cut (or had something put in), the moment the
    first line stops in the dub is the moment the second starts there: the
    two edges are one unknown. ``hole_s`` is the video between the two that
    the dub has nothing for: what the lag fell by for a cut, nothing for an
    insert or a scene that sits elsewhere.

    Each line's agreement averages nothing where it does not hold and
    something where it does, however faintly, so the cut is where "the
    first line before, the second after" adds up highest: no threshold, and
    a line buried under dialogue still pulls the cut to its true end. Where
    neither has anything to say over a long span, the voices do: the dub's
    speak when the video's do at the lag that is right.

    Returns the video time the first line ends at and the one the second
    starts at.
    """
    reach = ev.tune.edge_reach_s
    lo = max(0.0, min(end_s, start_s - hole_s) - reach)
    hi = max(end_s, start_s - hole_s) + reach
    centres, values_a = _fine(ev, before, lo, hi)
    _centres_b, values_b = _fine(ev, after, lo + hole_s, hi + hole_s)
    n = min(len(values_a), len(values_b))
    values_a, values_b, centres = values_a[:n], values_b[:n], centres[:n]
    # Position k: steps [0, k) to the first line, [k, n) to the second.
    first = np.concatenate([[0.0], np.cumsum(values_a)])
    second = np.concatenate([[0.0], np.cumsum(values_b)])
    joint = (first + (second[-1] - second)) / np.sqrt(ev.tune.overlap)
    if voices and (start_s - hole_s) - end_s >= VOICE_MIN_S:
        voices_a = ev.levels.activity(before.lag_s, lo, hi)
        voices_b = ev.levels.activity(after.lag_s, lo + hole_s, hi + hole_s)
        m = min(len(voices_a), len(voices_b))
        if m > 8:
            run_a = np.concatenate([[0.0], np.cumsum(voices_a[:m])])
            run_b = np.concatenate([[0.0], np.cumsum(voices_b[:m])])
            at = np.clip(np.arange(n + 1) * ev.fine_step_s / ((hi - lo) / m), 0, m)
            joint = joint + VOICE_WEIGHT * np.interp(at, np.arange(m + 1), run_a + (run_b[-1] - run_b))
    index = int(np.argmax(joint))
    level = joint[index] - PLATEAU_SHARE * float(joint.max() - joint.min())
    left = right = index
    while left > 0 and joint[left - 1] >= level:
        left -= 1
    while right < n and joint[right + 1] >= level:
        right += 1
    cut = (_edge_time(ev, centres, left) + _edge_time(ev, centres, right)) / 2.0
    return cut, cut + hole_s


def _settle_lag(ev, line: Line, first: int, last: int) -> None:
    """Measure the line's lag on frames ``first`` to ``last``, which are its
    own.

    A line is first seen in a search window, and a window may lie across a
    cut: its lag is then read from a mixture and can be a few samples out.
    That is nothing to half-second frames and everything to the fine ones
    an edge is placed from, which stop agreeing and put the edge wherever
    they happen to."""
    start = first * ev.hop_s
    length = (last - 1 - first) * ev.hop_s + ev.frame_s
    if length < SETTLE_MIN_S:
        return
    if length > ev.tune.chunk_s:
        start += (length - ev.tune.chunk_s) / 2.0
        length = ev.tune.chunk_s
    peak = ev.refine(start, length, line.lag_s, reach_s=4.0 * ev.tune.lag_bin_s)
    if peak is not None and peak.z >= Z_EXACT:
        line.lag_s = peak.lag_s
    line.exact = True


def _dub_gone(ev, lag_s: float, lo_s: float, hi_s: float) -> Optional[Tuple[float, float]]:
    """Where, between two times, the dub at ``lag_s`` has nothing at all
    while the video has something: from the start of its first silence to
    the end of its last. None if it has none.

    No stretch reaches across that, whatever the material on either side
    of it adds up to."""
    floor = _silence(ev)
    runs = [
        (a - lag_s, b - lag_s)
        for a, b in ev.levels.quiet_runs("dub", lo_s + lag_s, hi_s + lag_s, floor, SILENT_RUN_S)
        if not _quiet_span(ev, a - lag_s, b - lag_s)
    ]
    return (runs[0][0], runs[-1][1]) if runs else None


def _backed(ev, last: Stretch, this: Stretch, cut: Tuple[float, float]) -> Optional[Tuple[float, float]]:
    """The cut, if what it adds to either stretch has that line's agreement
    behind it.

    The cut is put where the two lines add up best, which says where it is
    if they meet and nothing about whether they do: with other material
    between them -- or one of the two a passing likeness -- the best place
    is wherever the noise happens to peak."""
    end_s, start_s = cut
    if end_s > last.end_s and wave_lean(ev, last.line, last.end_s, end_s) < CUT_Z:
        return None
    if start_s < this.start_s and wave_lean(ev, this.line, start_s, this.start_s) < CUT_Z:
        return None
    return cut


def place(ev, lines: List[Line], path: np.ndarray) -> List[Stretch]:
    """The path as stretches with exact edges."""
    video_s, dub_s = ev.video_s, ev.dub_s
    z_frame = ev.tune.z_frame
    stretches: List[Stretch] = []
    for state, a, b in _runs(path):
        if state < 0:
            continue
        line = lines[state]
        good = np.flatnonzero(line.z[a - line.first: b - line.first] >= z_frame)
        if len(good) < MIN_FRAMES:
            continue
        # From its first agreeing frame to its last, each edge then placed
        # finely from the agreement around it.
        a, b = a + int(good[0]), a + int(good[-1]) + 1
        if not line.exact:
            _settle_lag(ev, line, a, b)
        z = line.z[a - line.first: b - line.first]
        stretch = Stretch(a * ev.hop_s, (b - 1) * ev.hop_s + ev.frame_s, line.lag_s, line.sign,
                          z=float(np.median(z[z >= z_frame])), covered=float(np.mean(z >= z_frame)), line=line)
        if a > 0:
            stretch.start_s, stretch.start_doubt_s = place_edge(
                ev, line, a * ev.hop_s + 0.7 * ev.frame_s, ending=False)
        else:
            stretch.start_s = 0.0
        if b < len(path):
            stretch.end_s, stretch.end_doubt_s = place_edge(
                ev, line, (b - 1) * ev.hop_s + 0.3 * ev.frame_s, ending=True)
        else:
            stretch.end_s = video_s
        stretches.append(stretch)

    # Two lines meeting: one cut, where the evidence allows it to be.
    for index in range(1, len(stretches)):
        last, this = stretches[index - 1], stretches[index]
        if last.line is this.line:
            continue
        gap = this.start_s - last.end_s
        need = max(0.0, last.lag_s - this.lag_s)
        cut = None
        slack = ev.tune.edit_slack_s
        if gap - need < -slack:
            # The dub goes back further than the video has room for: a scene
            # that sits elsewhere in it. The video itself runs on.
            if gap <= slack:
                cut = _backed(ev, last, this, place_cut(ev, last.line, this.line, last.end_s, this.start_s, 0.0))
        elif gap - need <= slack:
            cut = _backed(ev, last, this, place_cut(ev, last.line, this.line, last.end_s, this.start_s, need))
        else:
            # More between them than the cut took: a span neither line's
            # frames vouch for. Whose is it?
            a, b = last.end_s, this.start_s
            trial = place_cut(ev, last.line, this.line, a, b, need)
            if _quiet_span(ev, a, b - need) or _quiet_span(ev, a + need, b):
                # A cut made in a silence can sit anywhere in it.
                cut = trial
            elif wave_follows(ev, last.line, a, trial[0]) and wave_follows(ev, this.line, trial[1], b):
                # Both lines are there under the dialogue, up to the cut.
                cut = trial
            elif voices_keep(ev, this.line, a + need, b, last.line):
                # No shared bed, but the dub's voices keep the video's time
                # at the second lag all the way back: the cut is where the
                # first line stopped.
                cut = (a, a + need)
            elif voices_keep(ev, last.line, a, b - need, this.line):
                cut = (b - need, b)
            else:
                trial = place_cut(ev, last.line, this.line, a, b, need, voices=True)
                if follows(ev, last.line, a, trial[0], this.line) and follows(ev, this.line, trial[1], b, last.line):
                    cut = trial
            # Otherwise it is other material, and the edges stay where the
            # agreement stopped.
        if cut is not None:
            last.end_s, this.start_s = cut
            last.end_doubt_s = this.start_doubt_s = 0.0

    # Silence at either end of a stretch is the stretch's, and so is dub
    # whose voices keep the video's time.
    for index, stretch in enumerate(stretches):
        before = stretches[index - 1] if index > 0 else None
        after = stretches[index + 1] if index + 1 < len(stretches) else None
        floor = max(0.0, -stretch.lag_s, before.end_s if before is not None else 0.0)
        if stretch.start_s > floor and (before is None or before.line is stretch.line):
            gone = _dub_gone(ev, stretch.lag_s, floor, stretch.start_s)
            if gone is not None:
                floor = min(stretch.start_s, gone[1])
            # Nor back over what the line was barred from.
            floor = max([floor] + [min(stretch.start_s, y) for x, y in stretch.line.banned if x < stretch.start_s and y > floor])
            if stretch.start_s > floor and (
                _quiet_span(ev, floor, stretch.start_s) or follows(ev, stretch.line, floor, stretch.start_s)
            ):
                stretch.start_s, stretch.start_doubt_s = floor, 0.0
        roof = min(video_s, dub_s - stretch.lag_s, after.start_s if after is not None else video_s)
        if stretch.end_s < roof and (after is None or after.line is stretch.line):
            gone = _dub_gone(ev, stretch.lag_s, stretch.end_s, roof)
            if gone is not None:
                roof = max(stretch.end_s, gone[0])
            roof = min([roof] + [max(stretch.end_s, x) for x, y in stretch.line.banned if y > stretch.end_s and x < roof])
            if stretch.end_s < roof and (
                _quiet_span(ev, stretch.end_s, roof) or follows(ev, stretch.line, stretch.end_s, roof)
            ):
                stretch.end_s, stretch.end_doubt_s = roof, 0.0

    out: List[Stretch] = []
    for stretch in stretches:
        # Never outside either file, never over the stretch before.
        stretch.start_s = max(stretch.start_s, 0.0, -stretch.lag_s)
        stretch.end_s = min(stretch.end_s, video_s, dub_s - stretch.lag_s)
        if out and stretch.start_s < out[-1].end_s:
            middle = min(stretch.end_s, max(stretch.start_s, (stretch.start_s + out[-1].end_s) / 2.0))
            out[-1].end_s = stretch.start_s = middle
        if out and out[-1].line is stretch.line and stretch.start_s - out[-1].end_s < MIN_GAP_S:
            # The same line with nothing between: one stretch.
            total = out[-1].length_s + stretch.length_s
            out[-1].z = (out[-1].z * out[-1].length_s + stretch.z * stretch.length_s) / max(total, 1e-9)
            out[-1].covered = (out[-1].covered * out[-1].length_s + stretch.covered * stretch.length_s) / max(total, 1e-9)
            out[-1].end_s, out[-1].end_doubt_s = stretch.end_s, stretch.end_doubt_s
            continue
        if stretch.length_s >= MIN_STRETCH_S:
            out.append(stretch)
    return out


# ---------------------------------------------------------------------------
# Dub played twice
# ---------------------------------------------------------------------------


def _mass(stretch: Stretch) -> float:
    return stretch.z * stretch.covered * stretch.length_s


def _claim(ev, stretch: Stretch, lo_s: float, hi_s: float) -> float:
    """How strongly the stretch's line agrees over a span of the video."""
    line = stretch.line
    if hi_s - lo_s >= ev.frame_s + MIN_FRAMES * ev.hop_s:
        a = max(line.first, int(np.ceil(lo_s / ev.hop_s)))
        b = min(line.last, int(np.floor((hi_s - ev.frame_s) / ev.hop_s)) + 1)
        return float(np.mean(line.z[a - line.first: b - line.first])) if b > a else 0.0
    _centres, values = _fine(ev, line, lo_s, hi_s)
    return float(values.mean()) if len(values) else 0.0


def resolve_reuse(ev, stretches: List[Stretch]) -> bool:
    """Where two stretches play the same dub, take it from the weaker.

    The same music under two scenes is found in the dub twice: once where
    it belongs, and once, more faintly, where the other scene's copy of it
    is. The second claims dub that already has a place. Over the dub both
    claim, the one that agrees more strongly there keeps it -- between two
    that agree alike, the one with more behind it as a whole -- and the
    other line is barred from that part of the video, to be decoded again
    without it. Only that part: two good stretches whose edges were placed
    a little over each other give up the overlap, not themselves.

    Returns whether anything was barred. A stretch placed back onto what
    it was barred from is trimmed here and now, so this always ends.
    """
    barred = False
    ordered = sorted(stretches, key=lambda s: s.start_s)
    for i, first in enumerate(ordered):
        for second in ordered[i + 1:]:
            lo = max(first.start_s + first.lag_s, second.start_s + second.lag_s)
            hi = min(first.end_s + first.lag_s, second.end_s + second.lag_s)
            if hi - lo <= REUSE_MIN_S:
                continue
            # A stretch that plays on either side of the contested dub has
            # its own continuity for it; one that only reaches into it has
            # an edge that may be out.
            inside = [
                lo - (s.start_s + s.lag_s) > REUSE_INSIDE_S and (s.end_s + s.lag_s) - hi > REUSE_INSIDE_S
                for s in (first, second)
            ]
            claims = [max(0.0, _claim(ev, s, lo - s.lag_s, hi - s.lag_s)) for s in (first, second)]
            if inside[0] != inside[1]:
                loser = second if inside[0] else first
            elif min(claims) < REUSE_CLEAR * max(claims):
                loser = first if claims[0] < claims[1] else second
            else:
                loser = first if _mass(first) < _mass(second) else second
            x, y = lo - loser.lag_s, hi - loser.lag_s
            if any(x >= a - 0.01 and y <= b + 0.01 for a, b in loser.line.banned):
                # Barred already, and the edges were placed back onto it.
                if x - loser.start_s > MIN_STRETCH_S and loser.end_s - y > MIN_STRETCH_S:
                    stretches.append(replace(loser, start_s=y, start_doubt_s=0.0))
                    loser.end_s, loser.end_doubt_s = x, 0.0
                elif x - loser.start_s <= loser.end_s - y:
                    loser.start_s = min(loser.end_s, y)
                else:
                    loser.end_s = max(loser.start_s, x)
                continue
            # Up to the stretch's own edge, the frames hanging over it too.
            pad = ev.frame_s / 2.0
            loser.line.banned.append((
                x - pad if x <= loser.start_s + 0.05 else x,
                y + pad if y >= loser.end_s - 0.05 else y,
            ))
            barred = True
    if not barred:
        for last, this in zip(ordered[:-1], ordered[1:]):
            rewind = (last.end_s + last.lag_s) - (this.start_s + this.lag_s)
            if 0.0 < rewind <= REUSE_MIN_S and this.end_s + this.lag_s > last.start_s + last.lag_s:
                this.start_s = min(this.end_s, this.start_s + rewind)
        stretches[:] = [s for s in stretches if s.length_s >= MIN_STRETCH_S]
    return barred


# ---------------------------------------------------------------------------
# Rescue
# ---------------------------------------------------------------------------


def _unused_dub(stretches: List[Stretch], dub_s: float) -> List[Tuple[float, float]]:
    """Spans of the dub (on the video's clock) that no stretch plays."""
    used = sorted((s.start_s + s.lag_s, s.end_s + s.lag_s) for s in stretches if s.lag_s is not None)
    out: List[Tuple[float, float]] = []
    cursor = 0.0
    for a, b in used:
        if a > cursor:
            out.append((cursor, a))
        cursor = max(cursor, b)
    if cursor < dub_s:
        out.append((cursor, dub_s))
    return out


def _unmatched_video(stretches: List[Stretch], video_s: float) -> List[Tuple[float, float]]:
    out: List[Tuple[float, float]] = []
    cursor = 0.0
    for stretch in sorted(stretches, key=lambda s: s.start_s):
        if stretch.lag_s is None:
            continue
        if stretch.start_s > cursor:
            out.append((cursor, stretch.start_s))
        cursor = max(cursor, stretch.end_s)
    if cursor < video_s:
        out.append((cursor, video_s))
    return out


def rescue(ev, stretches: List[Stretch], tried: set, budget: List[float], log: LogFn) -> List[Hit]:
    """Look for video no stretch explains in dub no stretch plays, and, for
    long runs, anywhere in the dub."""
    hits: List[Hit] = []
    shortest = max(RESCUE_MIN_S, ev.frame_s + 2 * ev.hop_s)
    unused = [(a, b) for a, b in _unused_dub(stretches, ev.dub_s) if b - a >= shortest]
    for lo, hi in _unmatched_video(stretches, ev.video_s):
        if hi - lo < shortest or _quiet_span(ev, lo, hi):
            continue
        length = min(ev.tune.chunk_s, hi - lo)
        starts = np.arange(lo, hi - length + 1e-6, max(length, ev.tune.step_s)) if hi - lo > length else [lo]
        # The whole dub is asked for the first window of a gap, then for
        # every second, fourth, eighth: a scene that sits elsewhere is found
        # by any window of it, and one the dub lacks by none.
        ask, every = 0, 1
        for number, start in enumerate(starts):
            key = (round(float(start), 2), round(length, 2))
            if key in tried:
                continue
            tried.add(key)
            found: List[Hit] = []
            for a, b in unused:
                # Any placement that overlaps the unused span by half.
                found += _accept(ev, float(start), length, a - start - length / 2.0, b - start - length / 2.0)
            if not found and length >= RESCUE_GLOBAL_MIN_S and budget[0] > 0 and number >= ask:
                began = time.monotonic()
                found = _accept(ev, float(start), length, -start, ev.dub_s - start - length)
                budget[0] -= time.monotonic() - began
                every *= 2
                ask = number + every
            if found:
                ask, every = number + 1, 1
            hits += found
    if hits:
        log(f"{len(hits)} more windows found for video nothing explained")
    return hits


def _faint_step(ev, start_s: float, lag_s: float) -> float:
    """How well one step of the video is in the dub at exactly ``lag_s``;
    nothing when it is not."""
    peak = ev.refine(start_s, FAINT_STEP_S, lag_s, reach_s=0.002)
    if peak is None or abs(peak.lag_s - lag_s) > 1.5 / SR:
        return 0.0
    return float(peak.z)


def _faint_stretch(ev, lo_s: float, hi_s: float, dub: Tuple[float, float], start_s: float, lag_s: float) -> Optional[Stretch]:
    """The stretch of video between ``lo_s`` and ``hi_s`` that the dub has
    at ``lag_s``, followed step by step both ways from a window found
    there; within the span of dub ``dub`` and no further."""
    lo_s, hi_s = max(lo_s, dub[0] - lag_s), min(hi_s, dub[1] - lag_s)
    values: dict = {}

    def walk(first: int, direction: int) -> None:
        missed, k = 0, first
        while missed < FAINT_MISSES:
            at = start_s + k * FAINT_STEP_S
            if at < lo_s - 1e-6 or at + FAINT_STEP_S > hi_s + 1e-6:
                break
            values[k] = _faint_step(ev, at, lag_s)
            missed = 0 if values[k] >= FAINT_STEP_Z else missed + 1
            k += direction

    walk(0, 1)
    walk(-1, -1)
    good = sorted(k for k, value in values.items() if value >= FAINT_STEP_Z)
    if len(good) < 4:
        return None
    first, last = good[0], good[-1]
    inside = [values[k] for k in range(first, last + 1)]
    return Stretch(
        start_s + first * FAINT_STEP_S, start_s + (last + 1) * FAINT_STEP_S, lag_s,
        z=float(np.median([v for v in inside if v >= FAINT_STEP_Z])), covered=len(good) / len(inside),
        start_doubt_s=FAINT_STEP_S, end_doubt_s=FAINT_STEP_S,
    )


def _meet(ev, stretch: Stretch, before: Optional[Stretch], after: Optional[Stretch]) -> None:
    """Bring a faint stretch's ends, known to a step, up to its neighbours'
    where the dub runs straight on from one to the other.

    A neighbour found the ordinary way ends to the millisecond. When what
    lies between it and this stretch is no more than a step, less what the
    dub lacks there, there is nothing else between them: this stretch
    begins where the dub carries on from the neighbour."""
    if before is not None and before.end_doubt_s < 0.05:
        begins = before.end_s + max(before.lag_s - stretch.lag_s, 0.0)
        if abs(stretch.start_s - begins) <= FAINT_STEP_S + 0.05 and begins < stretch.end_s:
            stretch.start_s, stretch.start_doubt_s = begins, 0.0
    if after is not None and after.start_doubt_s < 0.05:
        ends = after.start_s - max(stretch.lag_s - after.lag_s, 0.0)
        if abs(stretch.end_s - ends) <= FAINT_STEP_S + 0.05 and ends > stretch.start_s:
            stretch.end_s, stretch.end_doubt_s = ends, 0.0


def rescue_faint(ev, stretches: List[Stretch], notes: List[str], log: LogFn) -> List[Stretch]:
    """Place the dub over long runs of video nothing was found for, where
    it shares too little with the video for the ordinary search to see.

    Under a scene of dialogue the music and effects two mixes share can
    lie thirty decibels down. The search that every window gets listens to
    the lowest kilohertz, where the voices are loudest, and hears nothing;
    the whole spectrum still holds the bed, above the voices and below
    them. So where video is left over, and dub that nothing plays, a few
    windows are looked for at the full rate, and a lag found is followed
    along in steps long enough to tell.
    """
    if not hasattr(ev, "fine_search"):
        return stretches
    budget = FAINT_BUDGET_S
    for _round in range(3):
        added = False
        unused = [(a, b) for a, b in _unused_dub(stretches, ev.dub_s) if b - a >= FAINT_MIN_S]
        ordered = sorted(stretches, key=lambda s: s.start_s)
        for lo, hi in _unmatched_video(stretches, ev.video_s):
            if not unused or budget <= 0.0:
                break
            if hi - lo < FAINT_MIN_S or _quiet_span(ev, lo, hi):
                continue
            found: Optional[Stretch] = None
            for share in (0.5, 0.2, 0.8):
                start = lo + (hi - lo - FAINT_WINDOW_S) * share
                began = time.monotonic()
                best, where = None, None
                for a, b in unused:
                    reach_lo, reach_hi = a - start, b - start - FAINT_WINDOW_S
                    for piece in np.arange(reach_lo, reach_hi, FAINT_RANGE_S):
                        peak = ev.fine_search(start, FAINT_WINDOW_S, float(piece), float(min(reach_hi, piece + FAINT_RANGE_S)))
                        if peak is not None and (best is None or peak.z > best.z):
                            best, where = peak, (a, b)
                budget -= time.monotonic() - began
                if best is None or best.z < FAINT_Z:
                    continue
                exact = ev.refine(start, FAINT_WINDOW_S, best.lag_s, reach_s=0.002)
                if exact is None or exact.z < Z_EXACT:
                    continue
                found = _faint_stretch(ev, lo, hi, where, start, exact.lag_s)
                if found is not None:
                    found.sign = exact.sign
                    break
            if found is None:
                continue
            before = next((s for s in reversed(ordered) if s.end_s <= found.start_s + 1e-6), None)
            after = next((s for s in ordered if s.start_s >= found.end_s - 1e-6), None)
            _meet(ev, found, before, after)
            log(f"found the dub for {_clock(found.start_s)} - {_clock(found.end_s)} at {found.lag_s:+.3f}s by "
                f"the full-rate search: {100 * found.covered:.0f}% of it agrees")
            notes.append(
                f"the dub's music and effects are faint across {_clock(found.start_s)} - {_clock(found.end_s)}: it "
                f"was placed from the little of them that shows, to the sample, but its ends only to a few seconds"
                if max(found.start_doubt_s, found.end_doubt_s) > 0.05 else
                f"the dub's music and effects are faint across {_clock(found.start_s)} - {_clock(found.end_s)}: it "
                f"was placed from the little of them that shows"
            )
            stretches.append(found)
            added = True
            break
        if not added:
            break
    return stretches


# ---------------------------------------------------------------------------
# The whole thing
# ---------------------------------------------------------------------------


def _trace(ev, before: Stretch, after: Stretch, lo_s: float, hi_s: float) -> Optional[List[Stretch]]:
    """The run between two stretches as pieces along a walking lag, or None
    when the lag does not walk from the one to the other."""
    count = int(np.ceil((hi_s - lo_s) / TRACE_PIECE_S))
    edges = np.linspace(lo_s, hi_s, count + 1)
    times, lags, strengths = [lo_s], [float(before.lag_s)], []
    slope, misses = 0.0, 0
    for a, b in zip(edges, edges[1:]):
        best: Optional[Tuple[float, Peak]] = None
        room = max(0.0, (b - a) - TRACE_WINDOW_S)
        for start in a + room * (np.arange(TRACE_READINGS) + 0.5) / TRACE_READINGS:
            centre = float(start) + TRACE_WINDOW_S / 2.0
            guess = lags[-1] + slope * (centre - times[-1])
            peak = ev.refine(float(start), TRACE_WINDOW_S, guess, reach_s=TRACE_REACH_S * (1 + misses))
            if peak is not None and peak.z >= Z_EXACT and (best is None or peak.z > best[1].z):
                best = (centre, peak)
        if best is None:
            misses += 1
            if misses > TRACE_MISSES:
                return None
            continue
        centre, peak = best
        if centre - times[-1] >= 1.0:
            slope = float(np.clip((peak.lag_s - lags[-1]) / (centre - times[-1]), -TRACE_WALK, TRACE_WALK))
        times.append(centre)
        lags.append(float(peak.lag_s))
        strengths.append(peak.z)
        misses = 0
    if len(strengths) < TRACE_SHARE * count:
        return None
    arrived = lags[-1] + slope * (hi_s - times[-1])
    if abs(arrived - after.lag_s) > TRACE_MEET_S * (1 + misses):
        return None
    times.append(hi_s)
    lags.append(float(after.lag_s))
    z = float(np.median(strengths))
    return [
        Stretch(float(a), float(b), float(np.interp((a + b) / 2.0, times, lags)), sign=before.sign, z=z,
                covered=len(strengths) / count)
        for a, b in zip(edges, edges[1:])
    ]


def follow_walks(ev, stretches: List[Stretch], notes: List[str], log: LogFn) -> List[Stretch]:
    """Lay the dub along a lag that walks, where one does.

    A scene mastered a touch fast holds no lag for longer than a frame or
    two of sound: the windows searched for find it weakly or not at all,
    and what is left is a run of video with the dub a few tens of
    milliseconds further on at its end than at its start. Read a quarter of
    a second at a time the lag is plain all the way along, and the run is
    laid in short pieces, each at its own.
    """
    if not hasattr(ev, "fine_search"):
        return stretches
    ordered = sorted(stretches, key=lambda s: s.start_s)
    out: List[Stretch] = []
    for index, stretch in enumerate(ordered):
        out.append(stretch)
        after = ordered[index + 1] if index + 1 < len(ordered) else None
        if after is None:
            continue
        lo, hi = stretch.end_s, after.start_s
        step = abs(stretch.lag_s - after.lag_s)
        if hi - lo < TRACE_MIN_S or not SAME_LAG_S / 10.0 < step <= TRACE_WALK * (hi - lo):
            continue
        pieces = _trace(ev, stretch, after, lo, hi)
        if pieces is None:
            continue
        log(f"the lag walks {(after.lag_s - stretch.lag_s) * 1000.0:+.1f} ms across {_clock(lo)} - {_clock(hi)}; "
            f"followed in {len(pieces)} pieces")
        notes.append(
            f"the dub drifts by {(after.lag_s - stretch.lag_s) * 1000.0:+.0f} ms across {_clock(lo)} - {_clock(hi)} "
            f"(that part runs {'fast' if after.lag_s < stretch.lag_s else 'slow'}); it is followed in "
            f"{len(pieces)} short pieces, each at its own offset"
        )
        out.extend(pieces)
    return out


def _measure(ev, stretch: Stretch) -> Optional[float]:
    """The stretch's lag as exactly as the evidence reads it, from windows
    inside it. None where no window of it reads one."""
    length = min(ev.tune.chunk_s, stretch.length_s)
    if length < 0.3:
        return None
    count = int(min(7, max(1, stretch.length_s // (2 * ev.tune.chunk_s) + 1)))
    lags = []
    for index in range(count):
        start = stretch.start_s + (stretch.length_s - length) * (index + 0.5) / count
        peak = ev.refine(start, length, stretch.lag_s, reach_s=0.003)
        if peak is not None and peak.z >= Z_EXACT:
            lags.append(peak.lag_s)
    return float(np.median(lags)) if lags else None


def _level_rough(ev, stretches: List[Stretch], rough: List[Stretch]) -> None:
    """Give each stretch whose lag could not be read exactly the lag of the
    stretch it touches, where the two are no further apart than the search
    could tell.

    A scene that shares only its bass with the video is found by the search
    and by nothing finer, and the search reads its lag a third of a
    millisecond either way. Its windows then fall in two bins and make two
    lines, and the path lays the one scene in pieces that go from one line
    to the other and back -- three or four "edits" of half a millisecond
    where there is none. Which of the two readings a piece has is chance;
    what the scene's lag is, the piece of it that could be read says.

    Only between stretches that touch, and never by more than
    ``ROUGH_BINS``: a lag that walks is a staircase of stretches too, but
    each of its steps is read exactly and is left alone.
    """
    if not rough or not hasattr(ev, "fine_search"):
        return
    reach = ROUGH_BINS * ev.tune.lag_bin_s
    ordered = sorted((s for s in stretches if s.lag_s is not None), key=lambda s: s.start_s)
    unread = {id(s) for s in rough}

    def beside(index: int) -> List[Stretch]:
        here = ordered[index]
        out = []
        if index > 0 and here.start_s - ordered[index - 1].end_s < MIN_GAP_S:
            out.append(ordered[index - 1])
        if index + 1 < len(ordered) and ordered[index + 1].start_s - here.end_s < MIN_GAP_S:
            out.append(ordered[index + 1])
        return [o for o in out if o.sign == here.sign and abs(o.lag_s - here.lag_s) <= reach]

    while unread:
        # From the stretches that were read, outwards through those that
        # were not.
        moved = True
        while moved:
            moved = False
            for index, stretch in enumerate(ordered):
                if id(stretch) not in unread:
                    continue
                read = [o for o in beside(index) if id(o) not in unread]
                if read:
                    stretch.lag_s = max(read, key=lambda o: o.length_s).lag_s
                    unread.discard(id(stretch))
                    moved = True
        # What is left touches nothing that was read: the longest of it is
        # the best reading there is, and stands as one.
        left = [s for s in ordered if id(s) in unread]
        if left:
            unread.discard(id(max(left, key=lambda s: s.length_s)))


def _split_unmatched(ev, stretches: List[Stretch]) -> List[Stretch]:
    """Take out of each stretch any span in which its line does not agree.

    The path stays on a line across a few seconds of nothing -- leaving it
    and coming back costs more than waiting -- so a stretch can hold a span
    in which the dub is not the video's at all: a shot replaced, a
    dropout. What it is is for ``_fill_in`` to say; here it is only found,
    and its edges placed.
    """
    out: List[Stretch] = []
    shortest = max(1, int(np.ceil(UNMATCHED_MIN_S / ev.hop_s)))
    for stretch in stretches:
        line = stretch.line
        if line is None:
            # Placed by ``rescue_faint``: it has no frames to ask.
            out.append(stretch)
            continue
        a = max(line.first, _frame_of(ev, stretch.start_s))
        b = min(line.last, _frame_of(ev, stretch.end_s - ev.frame_s) + 1)
        if b - a < shortest + 2:
            out.append(stretch)
            continue
        bad = (line.z[a - line.first: b - line.first] < ev.tune.z_zero).astype(np.int8)
        edges = np.flatnonzero(np.diff(np.concatenate([[0], bad, [0]])))
        current = stretch
        for i, j in zip(edges[::2].tolist(), edges[1::2].tolist()):
            if j - i < shortest or i == 0 or j == len(bad):
                continue
            # The frames either side agree; the span lies inside the first
            # and last that do not.
            lo, _doubt = place_edge(ev, line, (a + i) * ev.hop_s + 0.5 * ev.frame_s, ending=True)
            hi, _doubt = place_edge(ev, line, (a + j - 1) * ev.hop_s + 0.5 * ev.frame_s, ending=False)
            lo, hi = max(lo, current.start_s + MIN_STRETCH_S), min(hi, current.end_s - MIN_STRETCH_S)
            if hi - lo < UNMATCHED_MIN_S or _quiet_span(ev, lo, hi) or wave_follows(ev, line, lo, hi):
                continue
            out.append(replace(current, end_s=lo, end_doubt_s=0.0))
            current = replace(current, start_s=hi, start_doubt_s=0.0)
        out.append(current)
    return out


def _dub_silent(ev, lag_s: float, lo_s: float, hi_s: float) -> bool:
    """Whether the dub at ``lag_s`` has nothing to hear over a span."""
    steps = ev.levels.steps("dub", lo_s + lag_s, hi_s + lag_s)
    return len(steps) > 0 and float(np.median(steps)) < _silence(ev)


def _own_beds(ev, lag_s: float, lo_s: float, hi_s: float) -> bool:
    """Whether the video and the dub at ``lag_s`` both carry music and
    effects over a span.

    Asked of a span in which they do not agree: with a bed in both and no
    agreement between them, the dub's is another one -- another scene, or
    another score. A dub that kept its lines and lost its bed there has
    none; a mono pair cannot say, and is not called anything."""
    if hi_s - lo_s < OTHER_MIN_S:
        return False
    ours = ev.levels.bed("video", lo_s, hi_s)
    theirs = ev.levels.bed("dub", lo_s + lag_s, hi_s + lag_s)
    return ours is not None and theirs is not None and ours >= BED_SHARE and theirs >= BED_SHARE


def _between(ev, before: Stretch, after: Stretch, lo_s: float, hi_s: float) -> str:
    """Why nothing is placed between two stretches.

    ``kept``: the dub's voices keep the video's time there, so it is the
    dub's own version of the scene. ``silent``: the dub runs on but has
    nothing to hear. ``other``: it has other music and effects than the
    video. ``unmatched``: it is audible at the one lag both sides sit at
    and agrees with nothing -- its lines over another bed, or over none.
    ``near``: the same with the two sides a frame or two apart. ``step``:
    the same with a small step somewhere inside. ``cut``: the dub does not
    have this part of the video.
    """
    step = before.lag_s - after.lag_s
    if _dub_silent(ev, before.lag_s, lo_s, hi_s) and _dub_silent(ev, after.lag_s, lo_s, hi_s):
        return "silent" if abs(step) <= NEAR_LAG_S else "cut"
    if abs(step) <= SAME_LAG_S:
        here, above = voices_follow(ev, before.lag_s, lo_s, hi_s)
        if here >= VOICE_R and above >= VOICE_Z:
            return "kept"
        return "other" if _own_beds(ev, before.lag_s, lo_s, hi_s) else "unmatched"
    if abs(step) <= NEAR_LAG_S:
        return "other" if _own_beds(ev, before.lag_s, lo_s, hi_s) else "near"
    # What of the span the dub has anything for: the rest is what it lacks.
    room = (hi_s - lo_s) - max(step, 0.0)
    if room < MIN_GAP_S:
        return "cut"
    # Kept across, the dub plays what lies between its two sides. Where it
    # lacks video that is all it has there, so only when it would sit: a
    # little of it, or by a little. Where it has more than the video (an
    # insert), most of what lies between is the insert, and which part is
    # the video's is anyone's guess unless the insert is small.
    if not (abs(step) <= BRIDGE_STEP_S or (step > 0.0 and room / 2.0 <= BRIDGE_EXPOSURE_S)):
        return "cut"
    if _dub_silent(ev, before.lag_s, lo_s, lo_s + room):
        return "cut"
    return "other" if _own_beds(ev, before.lag_s, lo_s, lo_s + room) else "step"


def _fill_in(ev, stretches: List[Stretch], notes: List[str]) -> List[Stretch]:
    """Add the unmatched runs between the stretches, each with its reason
    (see ``Stretch.reason``)."""
    video_s, dub_s = ev.video_s, ev.dub_s
    out: List[Stretch] = []
    matched = sorted(stretches, key=lambda s: s.start_s)
    cursor = 0.0
    for stretch in matched + [None]:
        lo, hi = cursor, (stretch.start_s if stretch is not None else video_s)
        before = out[-1] if out and out[-1].lag_s is not None else None
        if hi - lo >= MIN_GAP_S and (before is not None or stretch is not None):
            if before is None:
                # Before the first stretch: the dub has not begun, or it has
                # and is something else, or nothing.
                begun = min(hi, max(lo, -stretch.lag_s))
                if begun - lo >= MIN_GAP_S:
                    out.append(Stretch(lo, begun, None, reason="head"))
                    lo = begun
                if hi - lo >= MIN_GAP_S:
                    silent = _dub_silent(ev, stretch.lag_s, lo, hi)
                    out.append(Stretch(lo, hi, None, reason=("silent" if lo < MIN_GAP_S else "head") if silent else "lead"))
            elif stretch is None:
                ended = max(lo, min(hi, dub_s - before.lag_s))
                if ended - lo >= MIN_GAP_S:
                    silent = _dub_silent(ev, before.lag_s, lo, ended)
                    out.append(Stretch(
                        lo, ended, None, reason=("silent" if hi - ended < MIN_GAP_S else "tail") if silent else "trail"))
                    lo = ended
                if hi - lo >= MIN_GAP_S:
                    out.append(Stretch(lo, hi, None, reason="tail"))
            else:
                reason = _between(ev, before, stretch, lo, hi)
                if reason == "kept":
                    # Not the video's bed, but the dub's voices keep the
                    # video's time: the dub's own version of the scene.
                    notes.append(
                        f"the dub is kept across {_clock(lo)} - {_clock(hi)}: its music and effects are not the "
                        f"video's there, but its voices speak when the video's do"
                    )
                    before.end_s, before.end_doubt_s = stretch.end_s, stretch.end_doubt_s
                    cursor = stretch.end_s
                    continue
                gap = Stretch(lo, hi, None, reason=reason)
                if reason in ("near", "step"):
                    room = max(0.0, (hi - lo) - max(before.lag_s - stretch.lag_s, 0.0))
                    ours, theirs = before.z * before.covered, stretch.z * stretch.covered
                    if ours >= EDGE_CLEAR * theirs:
                        gap.step_s = lo
                    elif theirs >= EDGE_CLEAR * ours:
                        gap.step_s = lo + room
                out.append(gap)
        elif hi > lo and before is not None:
            # Too short to be a gap: the stretch before runs on.
            before.end_s = hi
        if stretch is not None:
            out.append(stretch)
            cursor = stretch.end_s
    return out


def _map_with(
    ev, result: Mapping, start_lag: float, say: LogFn, report: Callable[[float, str], None],
    draft: Optional[Callable[[List[Stretch]], None]] = None, seen: Sequence[float] = (),
) -> None:
    report(0.15, "finding the offsets")
    hits = discover(
        ev, start_lag, lambda f: report(0.15 + 0.45 * f, "finding the offsets"), seen,
        (lambda found: draft(_sketch(found))) if draft is not None else None,
    )
    if wanders(ev, hits):
        report(0.9, "measuring the offsets")
        map_grains(ev, result, hits, say)
        return
    lines = build_lines(ev, hits)
    say(f"{len(hits)} windows found, {len(lines)} distinct lags")
    if not lines:
        result.error = "No part of the dub could be matched to the video"
        return

    total = ev.frame_count
    starts = np.arange(total) * ev.hop_s
    quiet = ev.levels.windows("video", starts, ev.frame_s) < AUDIBLE_SHARE * ev.levels.level("video")
    tried: set = set()
    budget = [GLOBAL_BUDGET_S]
    stretches: List[Stretch] = []
    rescues = 0
    for round_index in range(MAX_ROUNDS):
        report(0.6 + 0.3 * round_index / MAX_ROUNDS, "placing the cuts")
        _mark_silence(ev, lines, ~quiet)
        result.share, result.strength = agreement_share(ev, lines)
        path = decode(ev, lines, total, result.share, quiet)
        stretches = place(ev, lines, path)
        if draft is not None:
            draft(stretches)
        if resolve_reuse(ev, stretches):
            continue
        if rescues >= RESCUE_ROUNDS:
            break
        rescues += 1
        more = rescue(ev, stretches, tried, budget, say)
        if not more:
            break
        lines = build_lines(ev, more, lines)

    report(0.88, "looking for what is left")
    stretches = rescue_faint(ev, stretches, result.notes, say)
    report(0.9, "measuring the offsets")
    rough: List[Stretch] = []
    for stretch in stretches:
        if stretch.line is not None:
            exact = _measure(ev, stretch)
            if exact is None:
                rough.append(stretch)
            else:
                stretch.lag_s = exact
    _level_rough(ev, stretches, rough)
    stretches = follow_walks(ev, stretches, result.notes, say)
    result.stretches = _fill_in(ev, _split_unmatched(ev, stretches), result.notes)
    if draft is not None and result.matched:
        draft(result.matched)
    if not result.matched:
        result.error = "No part of the dub could be matched to the video"


def map_tracks(
    video: Pcm,
    dub: Pcm,
    speed: Optional[float] = None,
    log: Optional[LogFn] = None,
    progress: Optional[Callable[[float, str], None]] = None,
    token=None,
    draft: Optional[Callable[[List[Stretch]], None]] = None,
) -> Mapping:
    """Map the video onto the dub.

    Args:
        speed: the dub's playback speed when it is known; found otherwise.
        progress: called with 0.0-1.0 and what is being done.
        token: a ``media.CancellationToken``; asked at every report.
        draft: shown the stretches as they stand after each round of
            placing, before they are final.
    """
    say = log or (lambda _m: None)

    def report(fraction: float, stage: str) -> None:
        if token is not None:
            token.raise_if_cancelled()
        if progress is not None:
            progress(fraction, stage)

    result = Mapping()

    report(0.0, "reading the waveforms")
    waves = Waves(video, dub)
    report(0.05, "finding the speed")
    result.speed, result.speed_confirmed, start_lag, implied, seen = find_speed(waves, say, speed)
    ev = waves
    if not result.speed_confirmed:
        # Nothing of one waveform in the other at any speed. The same film
        # through a process that rebuilt the samples still has its onsets.
        say("the tracks share no waveform; comparing when sound arrives in each band instead")
        report(0.08, "comparing the tracks band by band")
        rises = Rises(video, dub, waves.levels)
        result.speed, result.speed_confirmed, start_lag, _implied, seen = find_speed(rises, say, speed, hint=implied)
        if not result.speed_confirmed:
            result.error = "The two tracks do not appear to be the same material"
            return result
        ev = rises
        result.evidence = "bands"
    say(f"speed {result.speed:.7f}, starting lag {start_lag:+.3f}s, by the {result.evidence}")
    _map_with(ev, result, start_lag, say, report, draft, seen)
    report(1.0, "done")
    return result
