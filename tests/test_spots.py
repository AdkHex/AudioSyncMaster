"""Tests for finding cuts from short windows, without reading a file whole."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from audiosync.spots import (  # noqa: E402
    PROBES_PER_GAP,
    Level,
    Read,
    change_between,
    follow,
    lay,
    off_clock,
    on_clock,
    speed_of,
    starts_at,
)

NTSC = 1000.0 / 1001.0
SURVEY = [5.0 + 1500.0 * i for i in range(6)]


def film(cuts, start_ms=350.0):
    """A dub cut at these places: [(video time, how far the offset jumps)].
    A window across a cut reads the side that fills most of it, and one inside
    a scene the dub lacks reads nothing."""
    asked = []

    def offset_at(begins, ends):
        level, half = start_ms, (ends - begins) / 2.0
        for at, jump in cuts:
            resumes = at + max(0.0, -jump / 1000.0)
            if ends - resumes >= half:
                level += jump
            elif at - begins < half:
                return None
        return level

    def probe(position, one, other, anywhere=False):
        asked.append(position)
        level = offset_at(position, position + 15.0)
        if level is None or not (anywhere or min(abs(level - one), abs(level - other)) <= 2000.0):
            return None
        return Read(position, 15.0, level, asked=True)

    reads = [Read(at, 45.0, offset_at(at, at + 45.0)) for at in SURVEY if offset_at(at, at + 45.0) is not None]
    return reads, probe, asked


def test_each_cut_is_found_and_placed_from_a_few_short_windows():
    cuts = [(1600.0, -500.0), (3900.0, -1000.0), (6100.0, 1000.0)]
    reads, probe, asked = film(cuts)
    levels = lay(reads, probe, 15.0, 20.0)
    assert [level.offset_ms for level in levels] == [350.0, -150.0, -1150.0, -150.0]
    for (at, _jump), before, after in zip(cuts, levels, levels[1:]):
        earliest, latest = change_between(before, after)
        assert earliest <= at <= latest and latest - earliest <= 32.0, (at, earliest, latest)
    assert len(asked) <= 3 * 12, f"{len(asked)} windows for three cuts"


def test_two_cuts_between_the_same_two_windows_are_two():
    reads, probe, _ = film([(3300.0, -500.0), (4000.0, -1000.0)])
    levels = lay(reads, probe, 15.0, 20.0)
    assert [level.offset_ms for level in levels] == [350.0, -150.0, -1150.0]


def test_a_missing_scene_is_placed_where_it_starts_and_not_searched_for_ever():
    """No window inside a scene the dub lacks finds anything, and one was asked
    for there again and again until its share ran out."""
    for scene_s in (45.0, 240.0):
        reads, probe, asked = film([(2700.0, -1000.0 * scene_s)])
        before, after = lay(reads, probe, 15.0, 20.0)
        earliest, latest = change_between(before, after)
        assert after.offset_ms - before.offset_ms == -1000.0 * scene_s
        assert earliest - 1.0 <= 2700.0 <= latest + 1.0 and latest - earliest <= 47.0, (scene_s, earliest, latest)
        assert len(asked) <= PROBES_PER_GAP, f"{len(asked)} windows for a {scene_s:.0f} s scene"


def test_an_offset_only_one_window_read_is_not_a_cut():
    """A cue the film repeats confirms wherever it was heard before; the audio
    either side of it reads what the rest of the film does."""
    reads, probe, _ = film([])
    for stray in (0, 3, 5):
        odd = [Read(r.position_s, r.length_s, r.offset_ms + (8000.0 if i == stray else 0.0)) for i, r in enumerate(reads)]
        levels = lay(odd, probe, 15.0, 20.0)
        assert [level.offset_ms for level in levels] == [350.0], (stray, levels)
    # One asked for on top of the stray hears the cue again: no second witness.
    assert Level([Read(100.0, 45.0, 1.0), Read(110.0, 15.0, 1.0, asked=True)]).witnesses == 1
    assert Level([Read(100.0, 45.0, 1.0), Read(150.0, 15.0, 1.0, asked=True)]).witnesses == 2


def test_with_the_cut_check_off_nothing_is_asked_that_the_delay_does_not_need():
    reads, probe, asked = film([(3500.0, -1000.0)])
    off = lay(reads, probe, 15.0, 20.0, locate=False)
    assert not asked and [level.offset_ms for level in off] == [350.0, -650.0]
    on = lay(reads, probe, 15.0, 20.0)
    assert asked and starts_at(on[0].survey) == starts_at(off[0].survey)


def test_the_speed_is_read_from_neighbours_so_a_cut_does_not_hide_it():
    """A second lost at 50 minutes turned a film at 24 against 23.976 into a
    drift no conversion makes, and a delay 95 ms from the truth."""
    def windows(speed, jumps=()):
        return [(at, off_clock(at, 100.0 + sum(j for p, j in jumps if at >= p), speed)) for at in SURVEY]

    standards = [NTSC, 1.0 / NTSC, 25.0 / 24.0, 24.0 / 25.0]
    assert speed_of(windows(NTSC, [(3000.0, -1000.0)]), 1.0, standards, 45.0) == NTSC
    assert speed_of(windows(25.0 / 24.0, [(3000.0, 700.0)]), 1.0, standards, 45.0) == 25.0 / 24.0
    # Cuts are not a speed, however many there are.
    assert speed_of(windows(1.0, [(1000.0, -500.0), (4000.0, -1000.0)]), 1.0, standards, 45.0) == 1.0
    assert speed_of(windows(1.0, [(at - 500.0, -1500.0 - 37.0 * i) for i, at in enumerate(SURVEY[1:])]), 1.0, standards, 45.0) == 1.0
    assert abs(on_clock(3000.0, off_clock(3000.0, 123.4, NTSC), NTSC) - 123.4) < 1e-6


def test_how_far_the_dub_is_followed_is_closed_in_on():
    def probe(at):
        return Read(at, 15.0, 350.0) if at < 7000.0 else None

    last = follow(Read(6000.0, 45.0, 350.0), 7500.0, probe, 15.0, 20.0)
    assert 6950.0 <= last.position_s <= 7000.0, last
    first = follow(Read(1500.0, 45.0, 350.0), 5.0, lambda at: Read(at, 15.0, 350.0) if at > 400.0 else None, 15.0, 20.0)
    assert 400.0 <= first.position_s <= 450.0, first


def test_the_delay_is_where_the_first_stretch_starts():
    # A hair off the standard speed: the windows measured the line, so it is followed.
    line = Level([Read(at, 45.0, 100.0 + 0.001 * at) for at in SURVEY[:4]])
    assert abs(starts_at(line) - 100.0) < 0.01
    # Scatter is not a line.
    scatter = Level([Read(at, 45.0, 100.0 + off) for at, off in zip(SURVEY, (2.0, -3.0, 1.0, 4.0))])
    assert starts_at(scatter) == scatter.offset_ms
