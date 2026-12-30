"""Tests for ``audiosync.align``: the waveform map of a dub onto its video.

The material is synthetic and the truth exact. Both tracks share a stereo
music-and-effects bed, sample for sample, and each has its own "dialogue"
in the centre -- what a dub is. The dub is then assembled from pieces of
the video's timeline, so every lag and every cut is known to the sample.
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

from audiosync.align import mapper  # noqa: E402
from audiosync.align.mapper import map_tracks  # noqa: E402
from audiosync.align.pcm import decode  # noqa: E402
from audiosync.align.planner import plan_tracks  # noqa: E402
from audiosync.align.wave import frame_agreement  # noqa: E402
from audiosync.dubsync import UNMATCHED_NOTE, plan_dubsync  # noqa: E402

SR = 48000


class Workspace:
    def __enter__(self):
        self.root = tempfile.mkdtemp(prefix="audiosync-align-")
        return self

    def __exit__(self, *exc):
        shutil.rmtree(self.root, ignore_errors=True)

    def path(self, name):
        return os.path.join(self.root, name)


def _bursts(seconds: float, seed: int, lo: float = 0.05, hi: float = 0.3) -> np.ndarray:
    """Broadband noise in bursts: dense transients, as a real stem has."""
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    envelope = np.zeros(n)
    pos = 0
    while pos < n:
        burst = int(rng.uniform(lo, hi) * SR)
        gap = int(rng.uniform(0.03, 0.25) * SR)
        envelope[pos: min(n, pos + burst)] = rng.uniform(0.2, 1.0)
        pos += burst + gap
    envelope = np.convolve(envelope, np.ones(256) / 256.0, mode="same")
    return (rng.standard_normal(n) * envelope).astype(np.float32)


def _dialogue(seconds: float, seed: int) -> np.ndarray:
    """Speech-like: syllable-length bursts in 300-3400 Hz, with pauses."""
    rng = np.random.default_rng(seed)
    raw = _bursts(seconds, seed, lo=0.08, hi=0.25).astype(np.float64)
    spectrum = np.fft.rfft(raw)
    freqs = np.fft.rfftfreq(len(raw), 1.0 / SR)
    spectrum[(freqs < 300.0) | (freqs > 3400.0)] = 0.0
    voice = np.fft.irfft(spectrum, len(raw))
    # Lines and the pauses between them.
    gate = np.zeros(len(raw))
    pos = 0
    while pos < len(raw):
        line = int(rng.uniform(1.0, 4.0) * SR)
        gate[pos: pos + line] = 1.0
        pos += line + int(rng.uniform(0.3, 2.5) * SR)
    voice *= gate
    return (voice / (np.max(np.abs(voice)) + 1e-9)).astype(np.float32)


def _film(seconds: float, seed: int = 1):
    """The video's mix and the dub's, both the length of the film: the same
    bed under different voices. Stereo, (n, 2)."""
    common = _bursts(seconds, seed)
    left = common + 0.6 * _bursts(seconds, seed + 1)
    right = common + 0.6 * _bursts(seconds, seed + 2)
    bed = np.stack([left, right], axis=1)
    bed /= np.max(np.abs(bed))
    floor = 1e-3
    video = 0.35 * bed + 0.45 * _dialogue(seconds, seed + 3)[:, None]
    dub = 0.28 * bed + 0.45 * _dialogue(seconds, seed + 4)[:, None]
    video += floor * np.random.default_rng(seed + 5).standard_normal(video.shape)
    dub += floor * np.random.default_rng(seed + 6).standard_normal(dub.shape)
    return video.astype(np.float32), dub.astype(np.float32)


def _assemble(dub_full: np.ndarray, pieces, seed: int = 50):
    """The dub's file from ``pieces`` in order: ``("org", a, b)`` is the
    video's a-b seconds, ``("extra", s)`` material only the dub has,
    ``("silence", s)`` nothing. Returns it and the expected stretches as
    (video start, video end, lag)."""
    parts, expected = [], []
    cursor = 0.0
    for piece in pieces:
        if piece[0] == "org":
            _, a, b = piece
            parts.append(dub_full[int(round(a * SR)): int(round(b * SR))])
            expected.append((a, b, cursor - a))
            cursor += b - a
        elif piece[0] == "extra":
            seed += 1
            other = 0.3 * _bursts(piece[1], seed)
            parts.append(np.stack([other, 0.5 * other], axis=1) + 0.3 * _dialogue(piece[1], seed + 100)[:, None])
            cursor += piece[1]
        else:
            parts.append(np.zeros((int(piece[1] * SR), 2), dtype=np.float32))
            cursor += piece[1]
    return np.concatenate(parts).astype(np.float32), expected


def _write(ws, video: np.ndarray, dub: np.ndarray) -> None:
    sf.write(ws.path("org.wav"), video, SR)
    sf.write(ws.path("dub.wav"), dub, SR)


def _map(ws, **kwargs):
    with decode(ws.path("org.wav"), in_memory=True) as video, decode(ws.path("dub.wav"), in_memory=True) as dub:
        return map_tracks(video, dub, **kwargs)


def _describe(mapping) -> str:
    return "\n".join(
        f"  {s.start_s:9.3f} - {s.end_s:9.3f}  " + (f"lag {s.lag_s:+.4f}" if s.lag_s is not None else s.reason)
        for s in mapping.stretches
    )


def _check(mapping, expected, edge_s: float = 0.03, lag_s: float = 0.001) -> None:
    assert mapping.error is None, mapping.error
    matched = mapping.matched
    assert len(matched) == len(expected), f"{len(matched)} stretches, expected {len(expected)}:\n{_describe(mapping)}"
    for got, (start, end, lag) in zip(matched, expected):
        assert abs(got.lag_s - lag) <= lag_s, f"lag {got.lag_s:+.4f} at {start}s, expected {lag:+.4f}\n{_describe(mapping)}"
        assert abs(got.start_s - start) <= edge_s, f"starts {got.start_s:.3f}, expected {start:.3f}\n{_describe(mapping)}"
        assert abs(got.end_s - end) <= edge_s, f"ends {got.end_s:.3f}, expected {end:.3f}\n{_describe(mapping)}"


# --- the measure -------------------------------------------------------------


def test_frames_of_one_recording_agree_and_of_two_do_not():
    rng = np.random.default_rng(0)
    a = rng.standard_normal(1024 * 40).astype(np.float32)
    b = rng.standard_normal(1024 * 40).astype(np.float32)
    same = frame_agreement(a, a.copy(), 1024, 256)
    assert np.allclose(same, np.sqrt(1024), atol=0.5), "identical frames agree at the square root of their length"
    other = frame_agreement(a, b, 1024, 256)
    assert abs(float(other.mean())) < 0.5 and float(np.abs(other).max()) < 6.0, "unrelated frames agree at nothing"
    assert float(frame_agreement(a, -a, 1024, 256).mean()) < -30.0, "an inverted copy agrees with the sign turned"
    # Under something louder that the other track does not have, it still
    # agrees: less, and far above nothing.
    buried = frame_agreement(a, a + 3.0 * b, 1024, 256)
    assert 4.0 < float(buried.mean()) < 20.0, float(buried.mean())


# --- the map -----------------------------------------------------------------


def test_one_delay_is_one_stretch_to_the_sample():
    with Workspace() as ws:
        video, dub_full = _film(90)
        dub, expected = _assemble(dub_full, [("extra", 0.75), ("org", 0, 90)])
        _write(ws, video, dub)
        mapping = _map(ws)
        _check(mapping, expected, lag_s=0.0001)
        assert mapping.speed == 1.0 and mapping.speed_confirmed and mapping.evidence == "waveform"


def test_cuts_inserts_and_a_one_frame_trim_are_each_placed():
    with Workspace() as ws:
        video, dub_full = _film(240)
        dub, expected = _assemble(dub_full, [
            ("org", 0, 40), ("org", 52.5, 100), ("extra", 6.0), ("org", 100, 150),
            ("org", 150.042, 200), ("org", 203.2, 240),
        ])
        _write(ws, video, dub)
        mapping = _map(ws)
        _check(mapping, expected)
        cuts = [s for s in mapping.stretches if s.lag_s is None]
        # The one-frame trim is told from a cut: its two sides sit a frame
        # apart, which a plan follows without replacing anything.
        assert [s.reason for s in cuts] == ["cut", "near", "cut"], _describe(mapping)
        assert abs(cuts[0].length_s - 12.5) < 0.03 and abs(cuts[1].length_s - 0.042) < 0.02


def test_scenes_in_another_order_are_each_found_where_they_went():
    with Workspace() as ws:
        video, dub_full = _film(200)
        dub, _ = _assemble(dub_full, [("org", 0, 50), ("org", 120, 200), ("org", 50, 120)])
        _write(ws, video, dub)
        mapping = _map(ws)
        # On the video's timeline: 0-50 as it is, 50-120 from the dub's end,
        # 120-200 from just after its start.
        _check(mapping, [(0, 50, 0.0), (50, 120, 80.0), (120, 200, -70.0)])


def test_a_dropout_is_silence_not_a_cut_and_not_dub():
    with Workspace() as ws:
        video, dub_full = _film(120)
        dub = dub_full.copy()
        dub[int(50 * SR): int(56 * SR)] = 0.0
        _write(ws, video, dub)
        mapping = _map(ws)
        _check(mapping, [(0, 50, 0.0), (56, 120, 0.0)])
        gaps = [s for s in mapping.stretches if s.lag_s is None]
        assert len(gaps) == 1 and gaps[0].reason == "silent", _describe(mapping)


def test_a_scene_the_dub_replaced_is_left_to_the_original():
    with Workspace() as ws:
        video, dub_full = _film(200)
        dub, _ = _assemble(dub_full, [("org", 0, 80), ("extra", 30), ("org", 110, 200)])
        _write(ws, video, dub)
        mapping = _map(ws)
        _check(mapping, [(0, 80, 0.0), (110, 200, 0.0)])
        gaps = [s for s in mapping.stretches if s.lag_s is None]
        # Both tracks carry a stereo bed there and the two do not agree: the
        # dub has another scene, not its own lines over the video's.
        assert len(gaps) == 1 and gaps[0].reason == "other", _describe(mapping)


def test_music_the_video_plays_twice_is_not_taken_from_the_dub_twice():
    """The video repeats a cue the dub has once. The repeat matches that
    one copy as well as the first playing does, and the copy has a place
    already: the repeat is left to the original."""
    with Workspace() as ws:
        base_video, base_dub = _film(170, seed=7)
        cue_v, cue_d = base_video[int(30 * SR): int(40 * SR)], base_dub[int(30 * SR): int(40 * SR)]
        at = int(100 * SR)
        video = np.concatenate([base_video[:at], cue_v, base_video[at:]])
        del cue_d
        _write(ws, video, base_dub)
        mapping = _map(ws)
        _check(mapping, [(0, 100, 0.0), (110, 180, -10.0)])


def test_a_film_speed_difference_is_found_and_named():
    with Workspace() as ws:
        video, dub_full = _film(150)
        speed = 1001.0 / 1000.0
        # The dub's file runs ``speed`` times fast: its own second holds
        # ``speed`` seconds of the film.
        at = np.arange(int(len(dub_full) / speed)) * speed
        dub = np.stack([np.interp(at, np.arange(len(dub_full)), dub_full[:, c]) for c in range(2)], axis=1)
        _write(ws, video, dub.astype(np.float32))
        mapping = _map(ws)
        assert mapping.error is None, mapping.error
        assert abs(mapping.speed - speed) < 1e-9, f"speed {mapping.speed:.9f}, expected {speed:.9f}"
        assert len(mapping.matched) == 1 and abs(mapping.matched[0].lag_s) < 0.0005, _describe(mapping)


def test_probes_along_one_line_are_a_walk_and_probes_apart_by_cuts_are_not():
    """A dub sped up 4% with its pitch kept is the video's waveform in
    grains, so a probe finds it -- at a lag that walks 41 ms a second from
    one probe to the next. It was taken for the video's speed and laid as
    128 pieces, each a step from the last."""
    from types import SimpleNamespace

    from audiosync.align.wave import WAVE_TUNING

    ev = SimpleNamespace(tune=WAVE_TUNING)
    times = [37.0 + 74.0 * i for i in range(12)]
    rng = np.random.default_rng(5)

    def hits(lags, keep=None):
        return [mapper.Hit(t, 3.0, lag, 11.0, 1.0) for i, (t, lag) in enumerate(zip(times, lags)) if keep is None or i in keep]

    # Each probe reads the lag somewhere inside its own three seconds.
    walking = [-1.2 - 0.041 * (t + rng.uniform(0.0, 3.0)) for t in times]
    walk = mapper._walk_across(ev, hits(walking, keep={1, 3, 5, 6, 10, 11}))
    assert walk is not None and abs(walk + 0.041) < 0.001, walk
    # The same with a scene cut out of the dub halfway: two lines, one walk.
    cut = [lag - (30.0 if t > 450.0 else 0.0) for t, lag in zip(times, walking)]
    walk = mapper._walk_across(ev, hits(cut))
    assert walk is not None and abs(walk + 0.041) < 0.001, walk
    # One delay, one big cut, and a film trimmed a frame or two every half
    # minute: lags that differ, and no line.
    assert mapper._walk_across(ev, hits([0.75] * 12)) is None
    assert mapper._walk_across(ev, hits([0.0 if t < 450.0 else -95.0 for t in times])) is None
    trims = np.cumsum(rng.uniform(0.04, 0.13, 12) * rng.integers(1, 4, 12))
    assert mapper._walk_across(ev, hits(list(-trims))) is None
    # Three probes are too few to call a line.
    assert mapper._walk_across(ev, hits(walking, keep={0, 5, 11})) is None


def test_unrelated_audio_is_refused():
    with Workspace() as ws:
        video, _ = _film(60, seed=1)
        other, _ = _film(60, seed=40)
        _write(ws, video, other)
        mapping = _map(ws)
        assert mapping.error is not None and not mapping.matched, _describe(mapping)


def test_a_marginal_overlap_costs_a_stretch_its_overlap_not_itself():
    """Two good stretches whose edges were placed a little over each other
    in the dub: the weaker claim on the overlap gives it up. It used to
    cost the lighter stretch all it had."""
    with Workspace() as ws:
        video, dub_full = _film(150)
        dub, expected = _assemble(dub_full, [("org", 0, 60), ("org", 70, 150)])
        _write(ws, video, dub)
        with decode(ws.path("org.wav"), in_memory=True) as v, decode(ws.path("dub.wav"), in_memory=True) as d:
            seen = {}
            placed = mapper.place

            def nudged(ev, lines, path):
                stretches = placed(ev, lines, path)
                if "done" not in seen and len(stretches) == 2:
                    # The second stretch reaches half a second back over
                    # dub the first one plays.
                    stretches[1].start_s -= 0.5
                    seen["done"] = True
                return stretches

            mapper.place = nudged
            try:
                mapping = map_tracks(v, d)
            finally:
                mapper.place = placed
        assert seen.get("done"), "the two stretches were never placed"
        _check(mapping, expected)


# --- the plan ----------------------------------------------------------------


def test_the_plan_covers_the_video_and_says_why_the_original_plays():
    with Workspace() as ws:
        video, dub_full = _film(200)
        dub, expected = _assemble(dub_full, [("org", 5, 80), ("extra", 30), ("org", 110, 150), ("org", 160, 195)])
        _write(ws, video, dub)
        seen = []
        plan = plan_tracks(ws.path("org.wav"), ws.path("dub.wav"), progress=lambda p, s: seen.append(p))
        assert plan.error is None, plan.error
        segments = plan.segments
        assert segments[0].start_s == 0.0 and abs(segments[-1].end_s - 200.0) < 1e-6
        assert all(abs(a.end_s - b.start_s) < 1e-9 for a, b in zip(segments, segments[1:])), plan.describe()
        dubs = plan.dub_segments
        assert len(dubs) == len(expected), plan.describe()
        for got, (start, end, lag) in zip(dubs, expected):
            assert abs(got.offset_s - lag) < 0.001 and abs(got.start_s - start) < 0.03 and abs(got.end_s - end) < 0.03
            assert abs(got.source_start_s - (got.start_s + got.offset_s)) < 1e-9
        notes = [f.note for f in plan.fill_segments]
        assert notes == ["dub starts late", UNMATCHED_NOTE, "dub is cut here", "past dub end"], plan.describe()
        # The dub's bed is 0.8 of the video's: the original is brought down
        # to it where it fills.
        assert -3.5 < plan.fill_gain_db < 1.0, plan.fill_gain_db
        assert seen and seen[-1] == 100 and seen == sorted(seen), "progress runs forward to 100"
        import json
        json.dumps(plan.to_dict())


def test_a_short_unmatched_span_at_one_lag_keeps_the_dub_unless_told_not_to():
    with Workspace() as ws:
        video, dub_full = _film(120)
        dub, _ = _assemble(dub_full, [("org", 0, 50), ("extra", 4.0), ("org", 54, 120)])
        _write(ws, video, dub)
        kept = plan_tracks(ws.path("org.wav"), ws.path("dub.wav"))
        assert kept.error is None and not kept.fill_segments, kept.describe()
        assert any("kept the dub across" in note for note in kept.notes), kept.notes
        assert kept.delay_only_s is not None and abs(kept.delay_only_s) < 0.001
        filled = plan_tracks(ws.path("org.wav"), ws.path("dub.wav"), keep_unmatched_dub=False)
        assert [f.note for f in filled.fill_segments] == [UNMATCHED_NOTE], filled.describe()
        assert abs(filled.fill_segments[0].start_s - 50) < 0.03 and abs(filled.fill_segments[0].end_s - 54) < 0.03


def test_a_short_run_beside_a_long_insert_is_left_to_the_original():
    """The dub lacks 1.2 s of the video where it has 12 s of its own. What
    lies between its two sides is nearly all insert: kept across, the dub
    played a second of a scene the video does not have."""
    with Workspace() as ws:
        video, dub_full = _film(200)
        dub, expected = _assemble(dub_full, [("org", 0, 80), ("extra", 12.0), ("org", 81.2, 200)])
        _write(ws, video, dub)
        plan = plan_tracks(ws.path("org.wav"), ws.path("dub.wav"))
        assert plan.error is None, plan.error
        fills = plan.fill_segments
        assert [f.note for f in fills] == ["dub is cut here"], plan.describe()
        # This film's shared bed is all but silent for a fifth of a second
        # after 81.2: the dub is taken up again where it is next heard.
        assert abs(fills[0].start_s - 80.0) < 0.03 and -0.03 < fills[0].end_s - 81.2 < 0.25, plan.describe()
        assert [round(d.offset_s, 3) for d in plan.dub_segments] == [round(e[2], 3) for e in expected], plan.describe()
        assert not any("kept the dub across" in text for text in plan.notes + plan.warnings), plan.describe()


def test_the_planner_the_app_calls_is_this_one():
    with Workspace() as ws:
        video, dub_full = _film(60)
        dub, _ = _assemble(dub_full, [("extra", 1.5), ("org", 0, 60)])
        _write(ws, video, dub)
        logs = []
        plan = plan_dubsync(ws.path("org.wav"), ws.path("dub.wav"), log=logs.append)
        assert plan.error is None and abs(plan.delay_only_s - 1.5) < 0.0005, plan.describe()
        assert any("by the waveform" in line for line in logs), logs


def test_unrelated_files_are_an_error_from_either_planner():
    with Workspace() as ws:
        video, _ = _film(60, seed=1)
        other, _ = _film(60, seed=40)
        _write(ws, video, other)
        plan = plan_dubsync(ws.path("org.wav"), ws.path("dub.wav"))
        assert plan.error is not None and not plan.dub_segments


def _encoded(ws, name: str, audio: np.ndarray, *codec: str) -> str:
    """``audio`` written to a container, through FFmpeg."""
    import subprocess

    from audiosync.media import ffmpeg_path

    sf.write(ws.path("source.wav"), audio, SR)
    subprocess.run(
        [ffmpeg_path(), "-y", "-loglevel", "error", "-i", ws.path("source.wav"), *codec, ws.path(name)],
        check=True, capture_output=True,
    )
    return ws.path(name)


def test_a_film_read_in_pieces_is_the_film_read_from_the_top():
    """A two-hour track is decoded ten minutes at a time, side by side. The
    pieces must be the samples a decode from the top gives, at the same
    place: a piece one frame out is a 32 ms cut every ten minutes."""
    from audiosync.align import pcm
    from audiosync.media import probe

    saved = pcm.PIECE_S, pcm.PIECED_FROM_S, pcm._seam_holds
    with Workspace() as ws:
        video, _dub = _film(95)
        path = _encoded(ws, "film.mkv", video, "-c:a", "eac3", "-b:a", "640k")
        info = probe(path)
        whole = pcm._from_the_top(path, 0, None, None, False, info, False)
        try:
            pcm.PIECE_S, pcm.PIECED_FROM_S = 20.0, 60.0
            pieces = pcm._in_pieces(path, 0, None, None, info, False)
            try:
                assert pieces.samples == whole.samples, f"{pieces.samples} samples in pieces, {whole.samples} from the top"
                for which in ("mid", "side"):
                    apart = np.abs(pieces.span(which, 0, whole.samples) - whole.span(which, 0, whole.samples)).max()
                    assert apart * 32767.0 <= 16.0, f"{which} differs by {apart * 32767.0:.0f} steps of 16 bits"
            finally:
                pieces.close()
            # A seam that does not hold is not papered over: the track is
            # read from the top instead, and comes out the same.
            pcm._seam_holds = lambda tail, head: False
            try:
                pcm._in_pieces(path, 0, None, None, info, False)
                raise AssertionError("pieces with a broken seam were accepted")
            except pcm._NotInPieces:
                pass
            with pcm.decode(path) as fallen:
                assert fallen.samples == whole.samples
        finally:
            pcm.PIECE_S, pcm.PIECED_FROM_S, pcm._seam_holds = saved
            whole.close()
        # A stream with no timestamps to seek by cannot be read from the
        # middle exactly, and is not tried.
        raw = _encoded(ws, "film.ac3", video, "-c:a", "ac3", "-b:a", "192k", "-f", "ac3")
        try:
            pcm.PIECE_S, pcm.PIECED_FROM_S = 20.0, 60.0
            try:
                pcm._in_pieces(raw, 0, None, None, probe(raw), False)
                raise AssertionError("a raw stream was read in pieces")
            except pcm._NotInPieces:
                pass
        finally:
            pcm.PIECE_S, pcm.PIECED_FROM_S = saved[0], saved[1]


def test_anchors_a_minute_apart_still_tell_a_speed():
    """A film's anchors are spread a minute apart, and 24 against 23.976
    walks 63 ms between two of them: more than two anchors on one line were
    once allowed to differ by, so the speed went unfound and the film was
    laid as two thousand lags."""
    walk = 0.001001
    wide = [(1.0 + 63.0 * i, 0.1 + walk * 63.0 * i) for i in range(100)]
    slope = mapper._slope(wide, 0.0005, 15.0)
    assert slope is not None and abs(slope - walk) < 1e-7, slope
    # ...and a cut between two of them is still a cut, not a walk.
    cut = [(t, lag + (2.0 if t > 3000.0 else 0.0)) for t, lag in wide]
    slope = mapper._slope(cut, 0.0005, 15.0)
    assert slope is not None and abs(slope - walk) < 1e-7, slope
    close = [(1.0 + 15.0 * i, 0.1 + (0.2 if i % 2 else 0.0)) for i in range(40)]
    assert mapper._slope(close, 0.0005, 15.0) is None, "anchors 200 ms apart every 15 s were taken for a walk"


def test_a_stretch_whose_lag_cannot_be_read_takes_the_lag_of_the_one_it_touches():
    """A scene that shares only its bass with the video is read a third of
    a millisecond either way, falls in two bins and was laid in pieces that
    alternate between them."""
    from audiosync.align.mapper import Stretch, _level_rough

    class Ev:
        fine_search = True

        class tune:
            lag_bin_s = 0.0005

    def scene():
        return [
            Stretch(0.0, 120.0, 0.0),
            Stretch(125.0, 162.5, -5.00041), Stretch(162.5, 177.7, -4.99989),
            Stretch(177.7, 189.0, -5.00041), Stretch(189.0, 280.0, -5.00012),
            Stretch(285.0, 400.0, -10.0),
        ]

    stretches = scene()
    _level_rough(Ev, stretches, stretches[1:4])
    assert [s.lag_s for s in stretches] == [0.0, -5.00012, -5.00012, -5.00012, -5.00012, -10.0], stretches
    # None of them read: the longest stands for those beside it.
    stretches = scene()
    _level_rough(Ev, stretches, stretches[1:5])
    assert [s.lag_s for s in stretches][1:5] == [-5.00012] * 4, stretches
    # A real step, however small, between two stretches that were read is
    # left alone, and so is a rough one further off than the search misreads.
    stretches = [Stretch(0.0, 100.0, 0.0), Stretch(100.0, 200.0, 0.0008), Stretch(200.0, 300.0, 0.004)]
    _level_rough(Ev, stretches, [stretches[2]])
    assert [s.lag_s for s in stretches] == [0.0, 0.0008, 0.004], stretches
    # Nor across a gap.
    stretches = [Stretch(0.0, 100.0, 0.0), Stretch(103.0, 200.0, 0.0006)]
    _level_rough(Ev, stretches, [stretches[1]])
    assert stretches[1].lag_s == 0.0006, stretches


def test_a_dub_slowed_with_its_pitch_kept_is_laid_by_its_windows_and_its_cut_found():
    """Such a dub holds no lag for longer than a grain. Laid on lines of
    exact lags it came back, after many minutes, as a dozen doubtful edits;
    it is one speed and -- here -- one cut."""
    import subprocess

    from audiosync.media import ffmpeg_path

    with Workspace() as ws:
        video, dub_full = _film(400)
        dub, _expected = _assemble(dub_full, [("org", 0, 200), ("org", 202, 400)])
        sf.write(ws.path("org.wav"), video, SR)
        sf.write(ws.path("cut.wav"), dub, SR)
        subprocess.run(
            [ffmpeg_path(), "-y", "-loglevel", "error", "-i", ws.path("cut.wav"),
             "-af", "atempo=0.999000999", ws.path("dub.wav")],
            check=True, capture_output=True,
        )
        mapping = _map(ws)
        assert mapping.error is None, mapping.error
        assert mapping.evidence == "grains", f"laid by its {mapping.evidence}\n{_describe(mapping)}"
        assert abs(mapping.speed - 1000.0 / 1001.0) < 2e-6, f"speed {mapping.speed:.7f}"
        assert 0.0 < mapping.wander_s < 0.06, mapping.wander_s
        matched = mapping.matched
        assert len(matched) == 2, _describe(mapping)
        first, second = matched
        assert abs(first.lag_s) < 0.03 and abs(second.lag_s - first.lag_s + 2.0) < 0.01, _describe(mapping)
        assert abs(first.end_s - 200.0) < 0.3 and abs(second.start_s - 202.0) < 0.3, _describe(mapping)
        assert first.start_s < 0.05 and abs(second.end_s - 400.0) < 0.5, _describe(mapping)

        # The same film with nothing stretched is not mistaken for one.
        sf.write(ws.path("dub.wav"), dub, SR)
        mapping = _map(ws)
        assert mapping.evidence == "waveform", mapping.evidence
        _check(mapping, [(0.0, 200.0, 0.0), (202.0, 400.0, -2.0)])


def test_a_decoded_track_leaves_nothing_behind():
    with Workspace() as ws:
        video, dub_full = _film(20)
        _write(ws, video, dub_full)
        track = decode(ws.path("org.wav"))
        files = list(track._files)
        assert files and all(os.path.exists(f) for f in files)
        assert abs(track.duration_s - 20.0) < 0.01 and track.side is not None
        track.close()
        assert not any(os.path.exists(f) for f in files), "the sample files outlived the track"


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"ok    {name}")
            except Exception as exc:  # noqa: BLE001
                failures += 1
                print(f"FAIL  {name}: {exc}")
    raise SystemExit(1 if failures else 0)
