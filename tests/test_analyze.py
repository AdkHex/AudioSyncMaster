"""Tests for whole-file pair analysis: multi-window offsets and drift detection."""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from audiosync.analyze import analyze_pair, plan_windows  # noqa: E402
from audiosync.media import CancellationToken  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST = os.path.join(HERE, "fixtures", "manifest.json")


def load_manifest():
    if not os.path.exists(MANIFEST):
        raise SystemExit("Fixtures missing. Run: python tests/make_fixtures.py")
    with open(MANIFEST, encoding="utf-8") as handle:
        return json.load(handle)


def _case(name):
    for case in load_manifest()["cases"]:
        if case["name"] == name:
            return case
    raise KeyError(name)


def test_window_planning_spreads_across_file():
    positions = plan_windows(duration_s=3600.0, window_s=45.0, count=6)
    assert len(positions) == 6
    assert positions == sorted(positions), "positions must be ordered"
    assert positions[0] > 0, "first window should be inset from the start"
    assert positions[-1] + 45.0 <= 3600.0, "last window must fit inside the file"


def test_window_planning_handles_short_files():
    positions = plan_windows(duration_s=10.0, window_s=45.0, count=6)
    assert len(positions) >= 1
    assert all(p >= 0 for p in positions)


def test_constant_offset_recovered_end_to_end():
    """Full pipeline must recover known offsets with the correct sign."""
    failures = []
    for case in load_manifest()["cases"]:
        if case["kind"] not in ("constant", "level_mismatch"):
            continue
        result = analyze_pair(
            case["primary"], case["secondary"], window_s=8.0, window_count=4
        )
        truth = case["true_offset_ms"]
        if result.error:
            failures.append(f"{case['name']}: {result.error}")
            continue
        error = result.delay_ms - truth
        if abs(error) > 5.0:
            failures.append(
                f"{case['name']}: want {truth:+.1f}ms got {result.delay_ms:+.1f}ms"
            )
    assert not failures, "End-to-end offset failures:\n  " + "\n  ".join(failures)


def test_unrelated_pair_reports_error_not_number():
    case = _case("unrelated")
    result = analyze_pair(case["primary"], case["secondary"], window_s=8.0, window_count=4)
    assert result.delay_ms is None, (
        f"unrelated audio produced {result.delay_ms:+.1f}ms instead of an error"
    )
    assert result.error, "unrelated audio must carry an explanatory error"


def test_drift_is_detected():
    """A speed mismatch must surface as drift, not as a plain offset."""
    case = _case("drift")
    result = analyze_pair(case["primary"], case["secondary"], window_s=6.0, window_count=6)
    assert result.error is None, f"drift pair failed: {result.error}"
    assert result.drift_ms_per_s is not None, "drift was not measured"
    assert result.has_significant_drift, (
        f"0.2% speed mismatch not flagged (drift={result.drift_ms_per_s:.4f} ms/s)"
    )


def test_matched_pair_reports_no_significant_drift():
    """A constant-offset pair must not be misreported as drifting."""
    case = _case("offset_500ms")
    result = analyze_pair(case["primary"], case["secondary"], window_s=8.0, window_count=5)
    assert result.error is None
    assert not result.has_significant_drift, (
        f"constant offset misreported as drift ({result.drift_ms_per_s:.4f} ms/s)"
    )


def test_drift_pair_reports_both_midpoint_and_start_offsets():
    """With drift, delayMs is the midpoint value but corrections start at t=0.

    Applying the midpoint offset from the beginning of the file over-shifts by
    half the total drift; a 120s pair drifting 2.9 ms/s left ~150ms of residual
    delay after an otherwise correct fix.
    """
    case = _case("drift")
    result = analyze_pair(case["primary"], case["secondary"], window_s=6.0, window_count=6)
    assert result.error is None, f"drift pair failed: {result.error}"
    assert result.delay_at_start_ms is not None, "no start-referenced offset"
    # The two must differ by roughly half the total drift.
    expected_gap = abs(result.drift_ms_per_s) * (result.primary_duration_s or 0) / 2
    actual_gap = abs(result.delay_ms - result.delay_at_start_ms)
    assert actual_gap > 0, "start and midpoint offsets are identical despite drift"
    assert abs(actual_gap - expected_gap) < max(20.0, expected_gap * 0.5), (
        f"gap {actual_gap:.1f}ms does not match half the drift ({expected_gap:.1f}ms)"
    )


def test_no_drift_means_start_agrees_with_midpoint():
    """Without drift the two offsets describe the same thing, so they must agree.

    Not to the bit: delay_ms is the median of the windows and delay_at_start_ms
    is now a fitted intercept, so on a constant-offset pair they are two
    estimators of one number and differ by measurement noise. Requiring them to
    be identical is what made the intercept conditional on the drift threshold
    in the first place, and that is the bug below.
    """
    case = _case("offset_500ms")
    result = analyze_pair(case["primary"], case["secondary"], window_s=8.0, window_count=5)
    assert result.error is None
    assert abs(result.delay_at_start_ms - result.delay_ms) < 5.0, (
        f"without drift the two offsets must agree: "
        f"{result.delay_at_start_ms:.2f} vs {result.delay_ms:.2f}"
    )


def test_start_offset_ignores_drift_too_small_to_report():
    """Sub-threshold drift must not leak into the offset used for corrections.

    DRIFT_SIGNIFICANT_MS_PER_S decides whether drift is worth reporting, not
    whether it exists. While delay_at_start_ms was gated on it, anything below
    the threshold was reported as the median across the file -- the value at its
    middle -- and the error was the drift times half the duration. On a
    40-minute episode drifting a tenth of the threshold that is 6ms, which is
    what this reconstructs: windows lying exactly on a known line, so the offset
    at t=0 is known to the millisecond.
    """
    from audiosync.analyze import (  # noqa: PLC0415
        DRIFT_SIGNIFICANT_MS_PER_S,
        PairResult,
        WindowResult,
        _reconcile,
    )
    from audiosync.correlate import OffsetEstimate  # noqa: PLC0415

    duration_s = 2400.0
    true_at_zero = 4785.0
    drift = DRIFT_SIGNIFICANT_MS_PER_S / 10.0

    positions = plan_windows(duration_s, 45.0, 6)
    result = PairResult("primary.mkv", "secondary.eac3")
    result.primary_duration_s = duration_s
    for position in positions:
        offset = true_at_zero + drift * position
        result.windows.append(WindowResult(position, OffsetEstimate(offset, 0.9, 500.0)))

    _reconcile(result)

    assert not result.has_significant_drift, "this drift is deliberately below the bar"
    assert abs(result.delay_at_start_ms - true_at_zero) < 0.5, (
        f"offset at t=0 is {result.delay_at_start_ms:.1f}ms, should be "
        f"{true_at_zero:.1f}ms -- the mid-file value has leaked into it"
    )


def _reported_cut(result):
    """The cut a result reports, as (position_s, magnitude_ms, uncertainty_s).

    The survey gives its own estimate of one. Where the whole timeline was
    laid -- which a pair this short used to be too short for -- the cut is
    the first place the dub departs from the video.
    """
    if result.cut is not None:
        return result.cut.position_s, result.cut.magnitude_ms, result.cut.uncertainty_s
    assert result.edits, "no cut is reported: neither an estimate of one nor an edit on the timeline"
    edit = result.edits[0]
    return edit["videoS"], abs(edit["jumpMs"]), edit["uncertaintyS"]


def test_a_cut_is_reported_as_a_cut():
    """The reported failure: a splice partway through an otherwise clean pair.

    Before this was reconciled in two segments, the four pre-cut windows agreed
    perfectly, that agreement made the tolerance collapse to its floor, and the
    two post-cut windows were discarded as outliers. What survived was a flat
    fit across half the file, reported as "No meaningful drift; a single delay
    aligns the whole file" at confidence 0.99 -- with the second half two
    seconds out.
    """
    case = _case("local_cut")
    # By the survey alone, and with the whole timeline laid as well.
    for timeline in (False, True):
        result = analyze_pair(case["primary"], case["secondary"], window_s=6.0, window_count=6, timeline=timeline)
        assert result.error is None, f"local_cut failed: {result.error}"
        assert result.is_likely_cut, (
            f"a {case['cut_magnitude_ms']:.0f}ms splice was not flagged "
            f"(delay={result.delay_ms:.1f}ms, confidence={result.confidence:.3f})"
        )
        _position, magnitude, _uncertainty = _reported_cut(result)
        assert abs(magnitude - case["cut_magnitude_ms"]) < 20.0, (
            f"jump measured {magnitude:.1f}ms, truth {case['cut_magnitude_ms']:.1f}ms (timeline={timeline})"
        )


def test_the_delay_reported_for_a_cut_file_is_the_one_before_the_cut():
    """A correction is applied from t=0, so it can only serve the first segment.

    The median across every window is the average of two different files: 1300ms
    where the truth is 300 before the cut and 2300 after, a number that is wrong
    by a second in both directions and belongs to neither half.
    """
    case = _case("local_cut")
    result = analyze_pair(case["primary"], case["secondary"], window_s=6.0, window_count=6)
    assert result.error is None
    truth = case["true_offset_ms"]
    assert abs(result.delay_ms - truth) < 20.0, (
        f"delay {result.delay_ms:.1f}ms is not the pre-cut offset {truth:.1f}ms"
    )
    assert abs(result.delay_at_start_ms - truth) < 20.0, (
        f"the t=0 offset a correction uses is {result.delay_at_start_ms:.1f}ms"
    )


def test_the_cut_is_located_and_not_merely_flagged():
    """"Somewhere in this file" is not something a user can act on."""
    case = _case("local_cut")
    truth = case["cut_position_s"]
    for timeline in (False, True):
        result = analyze_pair(case["primary"], case["secondary"], window_s=6.0, window_count=6, timeline=timeline)
        position, _magnitude, uncertainty = _reported_cut(result)
        assert abs(position - truth) <= uncertainty + 1.0, (
            f"cut placed at {position:.1f}s +-{uncertainty:.1f}s, truth {truth:.1f}s (timeline={timeline})"
        )
        assert uncertainty < 6.0, (
            f"probing narrowed the cut to +-{uncertainty:.1f}s, which is "
            "no better than the windows that straddled it"
        )
    # Laid along the whole timeline, it is placed where it is.
    assert result.method == "timeline" and abs(position - truth) < 0.05, f"{result.method}: {position:.3f}s"


def test_a_one_frame_cut_is_not_too_small_to_see():
    """The smallest splice that can exist in a video file."""
    case = _case("minor_cut")
    for timeline in (False, True):
        result = analyze_pair(case["primary"], case["secondary"], window_s=6.0, window_count=6, timeline=timeline)
        assert result.error is None, f"minor_cut failed: {result.error}"
        assert result.is_likely_cut, (
            f"a {case['cut_magnitude_ms']:.1f}ms cut was missed; delay reported as "
            f"{result.delay_ms:.1f}ms"
        )
        _position, magnitude, _uncertainty = _reported_cut(result)
        assert abs(magnitude - case["cut_magnitude_ms"]) < 5.0, f"{magnitude:.2f}ms (timeline={timeline})"


def test_a_cut_is_never_offered_a_resampling_fix():
    """A splice fitted with one line becomes a slope, and a slope of the right
    size is a frame-rate conversion with an exact correction ratio. Accepting
    that offer stretches the entire file to correct one local edit."""
    for name in ("local_cut", "minor_cut"):
        case = _case(name)
        result = analyze_pair(case["primary"], case["secondary"], window_s=6.0, window_count=6)
        assert not result.is_rate_mismatch, (
            f"{name}: offered a resample at ratio "
            f"{result.rate_diagnosis.correction_ratio!r}"
        )
        assert result.rate_diagnosis.correction_ratio is None


def test_files_without_a_cut_are_not_given_one():
    """The expensive false positive: a cut flag stops the pair being muxed."""
    for case in load_manifest()["cases"]:
        if case["kind"] not in ("constant", "drift", "level_mismatch"):
            continue
        result = analyze_pair(case["primary"], case["secondary"], window_s=6.0, window_count=6)
        assert not result.is_likely_cut, (
            f"{case['name']}: invented a "
            f"{result.cut.magnitude_ms:+.1f}ms cut in a file that has none"
        )


def test_drift_is_still_drift_once_cuts_can_be_detected():
    """The two diagnoses must not have traded places."""
    case = _case("drift")
    result = analyze_pair(case["primary"], case["secondary"], window_s=6.0, window_count=6)
    assert result.error is None
    assert not result.is_likely_cut
    assert result.has_significant_drift


def test_a_cut_resting_on_one_window_needs_corroboration():
    """With probing switched off there is nothing to tell a genuine post-cut
    window from a window that locked onto a repeated musical phrase, so a step
    resting on a single window is not claimed."""
    from audiosync.analyze import PairResult, WindowResult, _reconcile  # noqa: PLC0415
    from audiosync.correlate import OffsetEstimate  # noqa: PLC0415

    positions = plan_windows(2400.0, 45.0, 6)
    result = PairResult("primary.mkv", "secondary.eac3")
    result.window_s = 45.0
    for index, position in enumerate(positions):
        offset = 300.0 + (2000.0 if index == len(positions) - 1 else 0.0)
        result.windows.append(WindowResult(position, OffsetEstimate(offset, 0.9, 500.0)))

    step = _reconcile(result)
    assert step is not None and step.lone_group, "the proposal itself is fine"

    case = _case("offset_500ms")
    unprobed = analyze_pair(
        case["primary"], case["secondary"], window_s=8.0, window_count=5, cut_probes=0
    )
    assert not unprobed.is_likely_cut


def test_a_cut_is_not_looked_for_when_the_cut_check_is_off():
    """Off, the windows are fitted with one delay and no probe is spent
    locating a cut, so a pair with a splice costs no more than one without."""
    import audiosync.analyze as analyze  # noqa: PLC0415

    case = _case("local_cut")
    measured = []
    original = analyze._measure_window

    def counting(*args, **kwargs):
        measured.append(args[2])
        return original(*args, **kwargs)

    analyze._measure_window = counting
    try:
        checked = analyze_pair(case["primary"], case["secondary"], window_s=6.0, window_count=6, timeline=False)
        probed = len(measured)
        measured.clear()
        unchecked = analyze_pair(
            case["primary"], case["secondary"], window_s=6.0, window_count=6, timeline=False, find_cuts=False,
        )
    finally:
        analyze._measure_window = original

    assert checked.cut is not None and probed > 6, f"precondition: the cut check found and probed it ({probed})"
    assert unchecked.cut is None, unchecked.cut
    assert unchecked.to_dict()["cutPositionS"] is None
    assert len(measured) == 6, f"{len(measured)} windows measured, want the 6 survey windows alone"


def test_the_search_range_covers_the_offset_the_user_asked_for():
    """The secondary is decoded with a head start so a shifted match still fits,
    and that head start lands in the measurement. Bounding the search at the
    user's setting therefore ruled out the very offsets it was meant to allow:
    with the slider at 6s and a real offset of 5s, only the windows near the
    start of the file -- where the file's own beginning caps the head start --
    stayed in range, and the rest reported the tracks as unrelated."""
    case = _case("offset_5000ms")
    result = analyze_pair(
        case["primary"], case["secondary"], window_s=8.0, window_count=4, max_offset_ms=6000.0
    )
    used = sum(1 for w in result.windows if w.usable)
    assert used == len(result.windows), (
        f"only {used} of {len(result.windows)} windows survived a search range "
        "larger than the offset being searched for"
    )
    assert abs(result.delay_ms - case["true_offset_ms"]) < 20.0


def _speechlike(seconds: float, sr: int, seed: int) -> "np.ndarray":
    """Synthesize a broadband speech-like signal, as in make_fixtures.py."""
    import numpy as np  # noqa: PLC0415

    rng = np.random.default_rng(seed)
    n = int(seconds * sr)
    noise = rng.standard_normal(n)
    voiced = np.convolve(noise, np.ones(24) / 24.0, mode="same")
    envelope = np.zeros(n)
    pos = 0
    while pos < n:
        burst = int(rng.uniform(0.25, 0.9) * sr)
        gap = int(rng.uniform(0.1, 0.5) * sr)
        end = min(n, pos + burst)
        envelope[pos:end] = rng.uniform(0.4, 1.0)
        pos = end + gap
    envelope = np.convolve(envelope, np.ones(128) / 128.0, mode="same")
    signal = voiced * envelope
    peak = np.max(np.abs(signal))
    if peak > 0:
        signal = signal / peak * 0.7
    return signal.astype(np.float32)


def _write_intro_pair(tmp: str, intro_s: float, content_s: float):
    """A video with a recap the dub lacks: primary = intro + content, secondary = content."""
    import numpy as np  # noqa: PLC0415
    import soundfile as sf  # noqa: PLC0415

    sr = 16000
    content = _speechlike(content_s, sr, seed=1)
    primary = np.concatenate([_speechlike(intro_s, sr, seed=2), content])
    primary_path = os.path.join(tmp, "primary.wav")
    secondary_path = os.path.join(tmp, "secondary.wav")
    sf.write(primary_path, primary, sr)
    sf.write(secondary_path, content, sr)
    return primary_path, secondary_path, sr


def test_a_dub_missing_the_videos_recap_is_measured_not_stretched():
    """The reported failure: a video with a recap the dub does not carry.

    The dub is 92.4s shorter than the video, which puts its duration ratio
    inside the tolerance of a 25/24 conversion -- the signature a duration
    guess used to treat as a PAL speedup and "correct" by stretching the dub
    4.17% before correlating. That produced a confident wrong delay. Two bugs
    had to come out together: the pre-emptive stretch (the measurement must
    run at the files' own speed, with a conversion taken off only on evidence),
    and the 30s cap on the search margin, which made an offset this large
    physically invisible no matter what the slider said.
    """
    import tempfile  # noqa: PLC0415

    intro_s = 92.4
    with tempfile.TemporaryDirectory() as tmp:
        primary_path, secondary_path, _ = _write_intro_pair(tmp, intro_s, 300.0)
        result = analyze_pair(
            primary_path, secondary_path,
            window_s=30.0, window_count=6, max_offset_ms=120000.0,
        )

    assert result.error is None, f"intro pair failed to measure: {result.error}"
    assert result.speed_compensation == 1.0, (
        f"the dub was stretched by {result.speed_compensation:.4f} -- its "
        "shorter duration was mistaken for a PAL conversion"
    )
    # Negative: the dub's content sits earlier in its own file than in the
    # video, which starts with the recap.
    assert result.delay_ms is not None
    assert abs(result.delay_ms - (-intro_s * 1000.0)) < 200.0, (
        f"delay {result.delay_ms:.1f}ms, want {-intro_s * 1000.0:.1f}ms"
    )
    assert not result.is_rate_mismatch and not result.is_likely_cut, (
        f"misdiagnosed a plain length difference: "
        f"{result.rate_diagnosis.explanation if result.rate_diagnosis else None}"
    )


def test_the_fast_pass_measures_a_large_offset_with_two_windows():
    """The same geometry through the fast route.

    The fast route exists because decoding the whole offset range around every
    survey window re-reads the file over and over: six windows at a five-minute
    offset decode an hour of audio. One long window plus an end check finds the
    same offset in two decodes, which is what makes a large search range usable
    in a batch.
    """
    import tempfile  # noqa: PLC0415

    intro_s = 92.4
    with tempfile.TemporaryDirectory() as tmp:
        primary_path, secondary_path, _ = _write_intro_pair(tmp, intro_s, 300.0)
        result = analyze_pair(
            primary_path, secondary_path,
            window_s=45.0, window_count=6, max_offset_ms=300000.0, prefer_fast=True,
        )

    assert result.error is None, f"fast pair failed to measure: {result.error}"
    assert len(result.windows) == 2, (
        f"the fast pass should measure two windows, got {len(result.windows)}"
    )
    assert result.speed_compensation == 1.0, (
        f"the dub was stretched by {result.speed_compensation:.4f}"
    )
    assert result.delay_ms is not None
    assert abs(result.delay_ms - (-intro_s * 1000.0)) < 200.0, (
        f"delay {result.delay_ms:.1f}ms, want {-intro_s * 1000.0:.1f}ms"
    )
    assert not result.is_rate_mismatch and not result.is_likely_cut


def test_the_fast_pass_withholds_an_answer_when_the_end_check_disagrees():
    """A drifting or cut pair must not quietly report one offset: the end check
    disagrees with the long window and hands over to the full survey."""
    import audiosync.analyze as analyze_module  # noqa: PLC0415

    from audiosync.correlate import OffsetEstimate  # noqa: PLC0415

    def fake_measure(primary_path, secondary_path, position_s, window_s, *args):
        # The long window matches one thing, the end check another.
        if window_s > 100.0:
            return OffsetEstimate(-92400.0, 0.9, 500.0)
        return OffsetEstimate(-1000.0, 0.9, 500.0)

    original = analyze_module._measure_window
    analyze_module._measure_window = fake_measure
    try:
        fast = analyze_module._fast_pair(
            "primary.mkv", "secondary.m4a", 2400.0, 2300.0,
            300000.0, None, 0, 0, 45.0,
        )
    finally:
        analyze_module._measure_window = original
    assert fast is None, "disagreeing windows must not yield a fast answer"


def test_confidence_is_high_for_true_match():
    case = _case("offset_50ms")
    result = analyze_pair(case["primary"], case["secondary"], window_s=8.0, window_count=4)
    assert result.confidence > 0.8, f"confidence too low: {result.confidence:.2f}"


def test_cancellation_stops_analysis():
    case = _case("offset_500ms")
    token = CancellationToken()
    token.cancel()
    try:
        analyze_pair(
            case["primary"], case["secondary"], window_s=8.0, window_count=4, token=token
        )
    except Exception as exc:  # Cancelled propagates out
        assert "cancel" in str(exc).lower(), f"unexpected exception: {exc}"
    else:
        raise AssertionError("cancellation token was ignored")


def test_progress_reaches_completion():
    case = _case("offset_0ms")
    seen = []
    analyze_pair(
        case["primary"], case["secondary"],
        window_s=8.0, window_count=3, progress=seen.append,
    )
    assert seen, "no progress reported"
    assert seen == sorted(seen), f"progress went backwards: {seen}"
    assert seen[-1] == 100, f"progress ended at {seen[-1]}, not 100"
    assert len(set(seen)) > 2, f"progress was not granular: {sorted(set(seen))}"


def _speed_survey(offsets_off_the_line, pitch_kept=False, speed=1000.0 / 1001.0):
    """A survey of six windows of a dub at 23.976 against a video at 24, each
    this many milliseconds off the conversion's own line."""
    from audiosync.analyze import PairResult, WindowResult
    from audiosync.correlate import OffsetEstimate
    from audiosync.framerate import RateDiagnosis

    drift = (1.0 / speed - 1.0) * 1000.0
    result = PairResult("video.mkv", "dub.eac3")
    result.window_s = 45.0
    for index, off in enumerate(offsets_off_the_line):
        position = 5.0 + 1500.0 * index
        result.windows.append(WindowResult(
            position, OffsetEstimate(100.0 + drift * position + off, 0.9, 500.0, confirmed=True)))
    result.delay_at_start_ms = result.delay_ms = 100.0
    result.drift_ms_per_s = drift
    result.confidence = 0.99
    result.pitch_kept = pitch_kept
    result.speed_compensation = 1.0 if pitch_kept else speed
    result.rate_diagnosis = RateDiagnosis(drift, speed, 23.976, 24.0, is_rate_mismatch=True)
    return result


def test_one_steady_speed_is_the_surveys_to_answer_and_a_cut_in_it_is_not():
    """A film at 24 against 23.976 went to the whole timeline for being "not
    one delay": a minute and a half to say what six windows on one line had
    said in two seconds."""
    from audiosync.analyze import _survey_is_clean

    assert _survey_is_clean(_speed_survey([0.0, 2.0, -3.0, 1.0, 4.0, -2.0]))
    # A second lost after the third window: everything past it is off the line.
    assert not _survey_is_clean(_speed_survey([0.0, 2.0, -3.0, -1000.0, -998.0, -1001.0]))
    # With the speed taken off the windows sit as close as one delay's do...
    assert not _survey_is_clean(_speed_survey([0.0, 30.0, -25.0, 10.0, 28.0, -30.0]))
    # ...and a dub whose pitch was kept scatters a frame without being cut.
    assert _survey_is_clean(_speed_survey([0.0, 30.0, -25.0, 10.0, 28.0, -30.0], pitch_kept=True))
    assert not _survey_is_clean(_speed_survey([0.0, 30.0, -25.0, -1000.0, -990.0, -1010.0], pitch_kept=True))
    # Three windows cannot tell a line from a line with a step in it.
    few = _speed_survey([0.0, 2.0, -3.0])
    assert not _survey_is_clean(few)


def test_a_pitch_kept_dubs_start_is_read_from_short_windows():
    """Its long windows each read the dub somewhere in their own 45 ms of
    drift, and the delay they added up to was 13 ms out on a real film."""
    from audiosync.analyze import PITCH_KEPT_WINDOW_S, _drift_for, _settle_pitch_kept
    from audiosync.correlate import OffsetEstimate
    from audiosync.media import MediaError

    speed = 1000.0 / 1001.0
    drift = _drift_for(speed)
    asked = []

    def short(position_s, expect_ms):
        asked.append((position_s, expect_ms))
        # The dub truly starts 92 ms late; a short window reads its middle.
        return OffsetEstimate(92.0 + drift * (position_s + PITCH_KEPT_WINDOW_S / 2.0), 0.9, 500.0, confirmed=True)

    result = _speed_survey([8.0, 30.0, -5.0, 20.0, 25.0, 12.0], pitch_kept=True)
    result.delay_at_start_ms = result.delay_ms = 105.0
    _settle_pitch_kept(result, short)
    assert abs(result.delay_at_start_ms - 92.0) < 0.01, result.delay_at_start_ms
    assert abs(result.delay_ms - 92.0) < 0.01, "the delay did not move with its start"
    assert len(asked) == 6 and abs(asked[0][0] - (5.0 + (45.0 - PITCH_KEPT_WINDOW_S) / 2.0)) < 1e-9, asked[:1]
    assert abs(asked[0][1] - (105.0 + drift * asked[0][0])) < 0.01, "a short window was not asked where the line is"

    # Short windows that disagree, or cannot be read, leave the survey's figure.
    for reader in (
        lambda position_s, expect_ms: OffsetEstimate(drift * position_s + 40.0 * (position_s % 7), 0.9, 500.0, confirmed=True),
        lambda position_s, expect_ms: OffsetEstimate(92.0 + drift * position_s, 0.9, 500.0),
        lambda position_s, expect_ms: (_ for _ in ()).throw(MediaError("unreadable")),
    ):
        result = _speed_survey([8.0, 30.0, -5.0, 20.0, 25.0, 12.0], pitch_kept=True)
        result.delay_at_start_ms = result.delay_ms = 105.0
        _settle_pitch_kept(result, reader)
        assert result.delay_at_start_ms == 105.0, result.delay_at_start_ms


def test_two_windows_that_point_to_a_speed_are_tried_at_it_before_the_rest_are_read():
    from audiosync.analyze import ANALYSIS_SR, WindowResult, _hinted_rate, _settled_at
    from audiosync.correlate import OffsetEstimate

    def windows(offsets, confirmed=False, step_s=1500.0):
        return [
            WindowResult(5.0 + step_s * i, OffsetEstimate(offset, 0.9, 500.0, confirmed=confirmed))
            for i, offset in enumerate(offsets)
        ]

    # 24 against 23.976 walks 1.001 ms a second: a second and a half by the next window.
    hinted = _hinted_rate(windows([105.0, 105.0 + 1501.5]))
    assert hinted is not None and hinted != ANALYSIS_SR, hinted
    # One delay, a walk no conversion makes, and windows already sharp as
    # they are (a pitch-kept dub, which a speed taken off would only smear).
    assert _hinted_rate(windows([105.0, 106.0])) is None
    assert _hinted_rate(windows([105.0, 105.0 + 400.0])) is None
    assert _hinted_rate(windows([105.0, 105.0 + 1501.5], confirmed=True)) is None
    speed = 1000.0 / 1001.0
    assert _settled_at(windows([100.0, 101.0, 99.5], confirmed=True, step_s=0.0), speed)
    assert not _settled_at(windows([100.0, 101.0, 99.5]), speed), "unconfirmed windows settled a speed"
    assert not _settled_at(windows([100.0, 180.0, 99.5], confirmed=True, step_s=0.0), speed)


def _run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for test in tests:
        try:
            test()
            print(f"  PASS  {test.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"  FAIL  {test.__name__}\n        {exc}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"  ERROR {test.__name__}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return failed


if __name__ == "__main__":
    sys.exit(1 if _run_all() else 0)


def test_a_file_measured_against_itself_is_zero_when_its_audio_starts_late():
    """The video and the dub as the same remux, whose audio starts 2 s after
    its picture. Windows near the start read the dub from zero and the video
    by seeking; before reads shared one clock that came out as a 2 s delay
    (and, in a longer film, as a 2 s "cut" after the first minute)."""
    import shutil
    import subprocess
    import tempfile

    import numpy as np

    from audiosync.media import ffmpeg_path

    root = tempfile.mkdtemp(prefix="audiosync-late-")
    try:
        path = os.path.join(root, "remux.mkv")
        subprocess.run(
            [
                ffmpeg_path(), "-v", "error", "-y",
                "-f", "lavfi", "-i", "testsrc2=s=160x90:r=25:d=43",
                "-itsoffset", "2", "-f", "lavfi", "-i", "anoisesrc=d=40:r=16000:a=0.3:seed=5,volume='if(lt(mod(t,3),1),1,0.1)':eval=frame",
                "-map", "0:v", "-map", "1:a", "-c:v", "mpeg4", "-c:a", "flac", path,
            ],
            check=True,
        )
        result = analyze_pair(path, path, window_s=10.0, window_count=4, max_offset_ms=60000.0, timeline=False)
        assert result.error is None, result.error
        assert result.cut is None, f"a cut was found in a file measured against itself: {result.cut}"
        assert result.delay_ms is not None and abs(result.delay_ms) < 5.0, f"measured {result.delay_ms} ms against itself"
        assert np.isfinite(result.confidence) and result.confidence > 0.9
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _bed_and_dialogue(seconds: float, sr: int, seed: int):
    """A music-and-effects bed spread across the stereo field, and a loud,
    continuous, broadband centre "dialogue" of the given seed.

    The dialogue never pauses and covers the whole band, so the full mix of
    two such tracks shares nothing a correlation can use; only the bed under
    it, which left minus right keeps and the dialogue cancels out of, can
    place one against the other.
    """
    import numpy as np  # noqa: PLC0415

    bed_rng = np.random.default_rng(1234)
    n = int(seconds * sr)
    left = np.zeros(n)
    right = np.zeros(n)
    for _ in range(int(seconds * 3)):
        at = int(bed_rng.uniform(0, seconds - 1) * sr)
        length = int(bed_rng.uniform(0.05, 0.4) * sr)
        burst = bed_rng.standard_normal(length) * np.exp(-np.linspace(0, 6, length)) * 0.05
        pan = bed_rng.uniform(0.0, 1.0)
        left[at:at + length] += burst * np.cos(pan * np.pi / 2)
        right[at:at + length] += burst * np.sin(pan * np.pi / 2)
    dialogue = np.random.default_rng(seed).standard_normal(n) * 0.3
    return np.stack([left + dialogue, right + dialogue], axis=1).astype(np.float32)


def test_a_dub_in_another_language_is_placed_by_the_music_and_effects_it_shares():
    """English and Hindi dialogue share nothing; the M&E under them does.

    The full mix of these two tracks is dominated by two different
    performances, so it cannot place them; the dialogue-free mix (left minus
    right) can, to a fraction of a millisecond, and every window after the
    first is searched only around the offset the first one found.
    """
    import shutil  # noqa: PLC0415
    import tempfile  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415
    import soundfile as sf  # noqa: PLC0415

    from audiosync.analyze import NARROW_SEARCH_MS  # noqa: PLC0415

    sr = 16000
    shift = 1974  # samples: 123.375 ms
    original = _bed_and_dialogue(90.0, sr, seed=1)
    dub = _bed_and_dialogue(90.0, sr, seed=2)
    dub = np.concatenate([np.zeros((shift, 2), dtype=np.float32), dub])[: len(original)]
    root = tempfile.mkdtemp(prefix="audiosync-me-")
    try:
        primary, secondary = os.path.join(root, "english.wav"), os.path.join(root, "hindi.wav")
        sf.write(primary, original, sr)
        sf.write(secondary, dub, sr)
        result = analyze_pair(primary, secondary, window_s=15.0, window_count=4, max_offset_ms=10000.0, timeline=False)
        assert result.error is None, result.error
        assert abs(result.delay_ms - 123.375) < 0.5, f"measured {result.delay_ms:+.3f} ms, want +123.375"
        assert all(w.estimate.mix == "me" for w in result.windows), [w.estimate.mix for w in result.windows]
        assert all(w.estimate.confirmed for w in result.windows), "the shared M&E should confirm every window"
        assert result.search_ms == NARROW_SEARCH_MS, "windows after the first should search around its offset"
        assert result.confidence > 0.95, result.confidence
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_a_dual_mono_dub_is_measured_on_the_full_mix():
    """Left minus right of a dual-mono track is silence, so the M&E has
    nothing to offer and the full mix answers, as it always did."""
    import shutil  # noqa: PLC0415
    import tempfile  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415
    import soundfile as sf  # noqa: PLC0415

    sr = 16000
    shift = 800  # samples: 50 ms
    mono = _speechlike(60.0, sr, seed=4)
    original = np.stack([mono, mono * 0.5], axis=1)
    dub = np.concatenate([np.zeros(shift, dtype=np.float32), mono])[: len(mono)]
    root = tempfile.mkdtemp(prefix="audiosync-dualmono-")
    try:
        primary, secondary = os.path.join(root, "video.wav"), os.path.join(root, "dub.wav")
        sf.write(primary, original, sr)
        sf.write(secondary, np.stack([dub, dub], axis=1), sr)
        result = analyze_pair(primary, secondary, window_s=10.0, window_count=4, max_offset_ms=10000.0, timeline=False)
        assert result.error is None, result.error
        assert abs(result.delay_ms - 50.0) < 0.5, f"measured {result.delay_ms:+.3f} ms, want +50"
        assert all(w.estimate.mix == "full" for w in result.windows if w.usable)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_the_mix_the_waveforms_confirm_speaks_for_a_window():
    from audiosync.analyze import DECISIVE_PEAK_RATIO, _choose_mix  # noqa: PLC0415
    from audiosync.correlate import OffsetEstimate  # noqa: PLC0415

    def est(delay, ratio, confirmed=False, waveform=0.0, mix="full"):
        return OffsetEstimate(delay, 0.8, ratio, confirmed=confirmed, waveform_ratio=waveform, mix=mix)

    unmatched = OffsetEstimate(None, 0.2, 5.0, "no distinct correlation peak; tracks appear unrelated")
    # A sharper envelope peak in the M&E is not enough on its own: that is
    # what a lock onto a repeated cue looks like, and the waveforms decide.
    assert _choose_mix(est(37.0, 33.0), est(-71.0, 72.0, mix="me")).delay_ms == 37.0
    assert _choose_mix(est(37.0, 33.0), est(37.4, 72.0, True, 900.0, "me")).mix == "me"
    assert _choose_mix(est(37.0, 33.0, True, 1000.0), est(-71.0, 72.0, mix="me")).delay_ms == 37.0
    # Agreeing with the full mix, the sharper M&E reading is the same answer.
    assert _choose_mix(est(37.0, 20.0), est(37.003, 40.0, mix="me")).mix == "me"
    # Where the full mix found nothing, the M&E alone must be decisive.
    assert _choose_mix(unmatched, est(12.0, DECISIVE_PEAK_RATIO - 1, mix="me")).delay_ms is None
    assert _choose_mix(unmatched, est(12.0, DECISIVE_PEAK_RATIO + 1, mix="me")).delay_ms == 12.0


def test_windows_that_agree_are_reported_as_sure():
    """Six windows on one offset are not a coincidence, however soft each
    peak was; two are not enough to say so."""
    from audiosync.analyze import AGREEMENT_CONFIDENCE_CAP, NARROW_SEARCH_MS, _agreement_confidence  # noqa: PLC0415

    assert _agreement_confidence(6, 6, NARROW_SEARCH_MS) == AGREEMENT_CONFIDENCE_CAP
    assert 0.9 < _agreement_confidence(3, 6, NARROW_SEARCH_MS) < AGREEMENT_CONFIDENCE_CAP
    assert _agreement_confidence(3, 6, 60000.0) == AGREEMENT_CONFIDENCE_CAP
    assert _agreement_confidence(2, 6, 60000.0) == 0.0


def test_a_step_of_about_a_frame_is_a_slip_and_a_bigger_one_a_cut():
    from audiosync.analyze import PairResult  # noqa: PLC0415
    from audiosync.segments import Step  # noqa: PLC0415

    def pair(fps=23.976, cut=None, edits=(), gaps=()):
        result = PairResult("video.mkv", "dub.ac3", primary_fps=fps, edits=list(edits), gaps=list(gaps))
        if cut is not None:
            result.cut = Step(before_ms=10.0, after_ms=10.0 + cut, split_position_s=600.0, earliest_s=590.0, latest_s=610.0)
        return result

    def edit(before, after, kind="missing", missing_s=0.0, extra_s=0.0):
        return {"kind": kind, "jumpMs": after - before, "offsetBeforeMs": before, "offsetAfterMs": after,
                "missingS": missing_s, "extraS": extra_s}

    assert pair(cut=41.7).is_minor_slip, "one frame at 23.976 is a slip"
    assert not pair(cut=100.0).is_minor_slip
    assert not pair(fps=None, cut=50.0).is_minor_slip, "without a frame rate the limit is 45 ms"
    assert pair(fps=60.0, cut=30.0).is_minor_slip, "at 60 fps the limit is still 45 ms, not 18"
    assert pair(edits=[edit(10, 40, missing_s=0.03), edit(40, 10, kind="extra", extra_s=0.03)]).is_minor_slip, \
        "slips that cancel stay slips"
    assert not pair(edits=[edit(10, 40, missing_s=0.03), edit(40, 70, missing_s=0.03)]).is_minor_slip, \
        "slips that add up are a cut"
    assert not pair(edits=[edit(10, 35, kind="replaced", missing_s=30.0)]).is_minor_slip, \
        "a scene the dub replaces is a cut however small the jump"
    assert pair(edits=[edit(10, 40, missing_s=0.03)], gaps=[{"reason": "tail"}]).is_minor_slip, \
        "a dub that ends early still only slips"
    assert not pair(edits=[edit(10, 40, missing_s=0.03)], gaps=[{"reason": "unmatched"}]).is_minor_slip
    assert not pair().is_minor_slip, "no step is no slip"


def test_each_window_is_reported_on_the_results_terms():
    """The window list carries the codec correction the result applied, so a
    window and the delay it fed read the same."""
    from audiosync.analyze import PairResult, WindowResult  # noqa: PLC0415
    from audiosync.correlate import OffsetEstimate  # noqa: PLC0415

    result = PairResult("video.mkv", "dub.ac3", codec_delay_ms=5.333)
    result.windows = [
        WindowResult(10.0, OffsetEstimate(42.0, 0.97, 80.0, confirmed=True, waveform_ratio=900.0, mix="me"), agrees=True),
        WindowResult(50.0, OffsetEstimate(None, 0.1, 3.0, "no distinct correlation peak; tracks appear unrelated")),
    ]
    details = result.to_dict()["windowDetails"]
    assert abs(details[0]["delayMs"] - 36.667) < 1e-9
    assert details[0]["mix"] == "me" and details[0]["confirmed"] and details[0]["agrees"]
    assert details[1]["delayMs"] is None and details[1]["reason"] and details[1]["agrees"] is None


def test_overlapping_windows_are_one_witness_not_several():
    """On a short file the windows overlap, and one lock read again by the
    next window over is the same evidence twice: six of those agreeing must
    not be reported as six independent windows agreeing."""
    from audiosync.analyze import PairResult, WindowResult, _reconcile  # noqa: PLC0415
    from audiosync.correlate import OffsetEstimate  # noqa: PLC0415

    def surveyed(step_s):
        result = PairResult("video.mkv", "dub.ac3", window_s=45.0, search_ms=2000.0)
        result.windows = [WindowResult(i * step_s, OffsetEstimate(120.0 + i * 0.1, 0.55, 14.0)) for i in range(6)]
        _reconcile(result, allow_step=False)
        return result

    overlapping = surveyed(step_s=5.0)
    assert overlapping.agreeing_windows == 6
    assert overlapping.confidence < 0.6, f"one stretch of audio read six times scored {overlapping.confidence:.2f}"
    apart = surveyed(step_s=100.0)
    assert apart.confidence > 0.95, f"six separate stretches agreeing scored {apart.confidence:.2f}"


def test_a_speed_is_settled_by_the_full_mix_or_by_the_waveforms():
    """The decisive bar was set on the full mix's envelope peak. An M&E
    reading -- a second chance per trial -- settles a speed only when the
    waveforms confirm it."""
    from fractions import Fraction  # noqa: PLC0415

    import audiosync.analyze as analyze  # noqa: PLC0415
    from audiosync.correlate import OffsetEstimate  # noqa: PLC0415

    def trial(estimate):
        original = analyze._measure_window
        analyze._measure_window = lambda *args, **kwargs: estimate
        try:
            return analyze._search_speed("v.mkv", "d.ac3", 45.0, 60000.0, None, 0, 0, [Fraction(25, 24)], 16000, 3600.0)
        finally:
            analyze._measure_window = original

    rate = int(round(16000 * 25 / 24))
    assert trial(OffsetEstimate(80.0, 0.9, 35.0, mix="full")) == rate
    assert trial(OffsetEstimate(80.0, 0.9, 35.0, mix="me")) is None, "an unconfirmed M&E peak is a second coincidence"
    assert trial(OffsetEstimate(80.0, 0.9, 20.0, confirmed=True, waveform_ratio=900.0, mix="me")) == rate


def test_a_narrowed_window_stays_inside_the_range_the_user_asked_for():
    """An anchor near the edge of the search range must not carry the next
    window past it: the dub is really 4.5 s late, the user searched 3 s."""
    import shutil  # noqa: PLC0415
    import tempfile  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415
    import soundfile as sf  # noqa: PLC0415

    from audiosync.analyze import _measure_window  # noqa: PLC0415

    sr = 16000
    signal = _speechlike(60.0, sr, seed=12)
    late = np.concatenate([np.zeros(int(4.5 * sr), dtype=np.float32), signal])[: len(signal)]
    root = tempfile.mkdtemp(prefix="audiosync-narrow-")
    try:
        primary, secondary = os.path.join(root, "video.wav"), os.path.join(root, "dub.wav")
        sf.write(primary, signal, sr)
        sf.write(secondary, late, sr)
        estimate = _measure_window(primary, secondary, 20.0, 15.0, 3000.0, None, expect_ms=2900.0)
        assert not estimate.matched or estimate.delay_ms <= 3000.0 + 15.0, estimate
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_a_cut_bigger_than_the_narrowed_search_is_still_found():
    """Narrowed windows search 2 s around the last offset; a 3 s cut lies
    outside that, so the window after it must be measured in full."""
    import shutil  # noqa: PLC0415
    import tempfile  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415
    import soundfile as sf  # noqa: PLC0415

    sr = 16000
    original = _bed_and_dialogue(120.0, sr, seed=1)
    dub = _bed_and_dialogue(120.0, sr, seed=2)
    cut_at, cut_s = int(60.0 * sr), int(3.0 * sr)
    dub = np.concatenate([dub[:cut_at], dub[cut_at + cut_s:]])
    root = tempfile.mkdtemp(prefix="audiosync-bigcut-")
    try:
        primary, secondary = os.path.join(root, "video.wav"), os.path.join(root, "dub.wav")
        sf.write(primary, original, sr)
        sf.write(secondary, dub, sr)
        result = analyze_pair(primary, secondary, window_s=15.0, window_count=6, max_offset_ms=10000.0, timeline=False)
        assert result.error is None, result.error
        assert result.cut is not None, [w.estimate.delay_ms for w in result.windows]
        assert abs(result.cut.magnitude_ms + 3000.0) < 5.0, result.cut.magnitude_ms
        assert not result.is_minor_slip
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _recording_windows():
    """Wrap ``_measure_window`` to record each call's ``expect_ms`` (None for
    the full range); returns the record and a function that restores it."""
    import audiosync.analyze as analyze  # noqa: PLC0415

    calls = []
    original = analyze._measure_window

    def recording(*args, **kwargs):
        calls.append(kwargs.get("expect_ms"))
        return original(*args, **kwargs)

    analyze._measure_window = recording

    def restore():
        analyze._measure_window = original

    return calls, restore


def test_a_pair_in_step_is_found_without_reading_the_full_range():
    """Most pairs sit within a couple of seconds of zero. The first window is
    searched there first, so a pair like that never reads the dub across the
    whole range the user allowed -- two minutes of a 4K remux per pair."""
    import shutil  # noqa: PLC0415
    import tempfile  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415
    import soundfile as sf  # noqa: PLC0415

    sr = 16000
    signal = _speechlike(90.0, sr, seed=21)
    late = np.concatenate([np.zeros(int(0.120 * sr), dtype=np.float32), signal])[: len(signal)]
    root = tempfile.mkdtemp(prefix="audiosync-nearzero-")
    calls, restore = _recording_windows()
    try:
        primary, secondary = os.path.join(root, "video.wav"), os.path.join(root, "dub.wav")
        sf.write(primary, signal, sr)
        sf.write(secondary, late, sr)
        result = analyze_pair(primary, secondary, window_s=15.0, window_count=4, max_offset_ms=10000.0, timeline=False)
    finally:
        restore()
        shutil.rmtree(root, ignore_errors=True)
    assert result.error is None, result.error
    assert abs(result.delay_ms - 120.0) < 0.5, result.delay_ms
    assert calls[0] == 0.0, calls
    assert None not in calls, f"a window read the full range: {calls}"


def test_an_offset_beyond_the_search_around_zero_is_given_the_full_range():
    """A dub 5 s late is outside the search around zero; nothing there is
    confirmed, so the first window is searched across the whole range, and
    the rest around what it found."""
    import shutil  # noqa: PLC0415
    import tempfile  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415
    import soundfile as sf  # noqa: PLC0415

    sr = 16000
    signal = _speechlike(90.0, sr, seed=22)
    late = np.concatenate([np.zeros(int(5.0 * sr), dtype=np.float32), signal])[: len(signal)]
    root = tempfile.mkdtemp(prefix="audiosync-farzero-")
    calls, restore = _recording_windows()
    try:
        primary, secondary = os.path.join(root, "video.wav"), os.path.join(root, "dub.wav")
        sf.write(primary, signal, sr)
        sf.write(secondary, late, sr)
        result = analyze_pair(primary, secondary, window_s=15.0, window_count=4, max_offset_ms=10000.0, timeline=False)
    finally:
        restore()
        shutil.rmtree(root, ignore_errors=True)
    assert result.error is None, result.error
    assert abs(result.delay_ms - 5000.0) < 0.5, result.delay_ms
    assert calls[:2] == [0.0, None], calls
    assert calls.count(0.0) == 1, f"searched around zero again after it failed: {calls}"


def test_a_first_window_the_others_disagree_with_is_measured_again_in_full():
    """A loop in the music can confirm near zero when the dub is really 3 s
    late; the windows after it find it there, and the first is measured
    again across the full range rather than standing as a cut."""
    import shutil  # noqa: PLC0415
    import tempfile  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415
    import soundfile as sf  # noqa: PLC0415

    import audiosync.analyze as analyze  # noqa: PLC0415
    from audiosync.correlate import OffsetEstimate  # noqa: PLC0415

    calls = []
    original = analyze._measure_window

    def scripted(*args, expect_ms=None, **kwargs):
        calls.append(expect_ms)
        if expect_ms == 0.0:
            return OffsetEstimate(310.0, 0.99, 900.0, confirmed=True, waveform_ratio=400.0)
        return OffsetEstimate(3000.0, 0.99, 900.0, confirmed=True, waveform_ratio=400.0)

    root = tempfile.mkdtemp(prefix="audiosync-loop-")
    analyze._measure_window = scripted
    try:
        path = os.path.join(root, "a.wav")
        sf.write(path, np.zeros(90 * 16000, dtype=np.float32), 16000)
        result = analyze_pair(path, os.path.join(root, "a.wav"), window_s=15.0, window_count=4,
                              max_offset_ms=10000.0, timeline=False)
    finally:
        analyze._measure_window = original
        shutil.rmtree(root, ignore_errors=True)
    assert [w.estimate.delay_ms for w in result.windows] == [3000.0] * 4, [w.estimate.delay_ms for w in result.windows]
    assert calls[-1] is None, calls
    assert result.cut is None


# What the windows of a dub mixed apart from the video read: an offset that
# wanders by tens of milliseconds, no two windows within 5 ms of each other,
# and the last three of twenty 130 ms away.
WANDER = (2, 14, 22, 30, 21, 13, -8, -19, -27, -33, -24, -14, 9, 17, 26, 16, -11, 125, 140, 151)


def _scripted_pair(read, window_count, find_cuts=True):
    """analyze_pair over windows that read whatever ``read(position, survey)``
    says, ``survey`` being the window's number in the survey, or None for one
    measured after it. Returns the result and how many windows came after."""
    import shutil  # noqa: PLC0415
    import tempfile  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415
    import soundfile as sf  # noqa: PLC0415

    import audiosync.analyze as analyze  # noqa: PLC0415
    from audiosync.correlate import OffsetEstimate  # noqa: PLC0415

    seconds, window_s = 1600.0, 30.0
    spots = plan_windows(seconds, window_s, window_count)
    extra = []

    def scripted(primary, secondary, position, *args, **kwargs):
        survey = min(range(len(spots)), key=lambda i: abs(spots[i] - position))
        if abs(spots[survey] - position) > 0.5:
            survey = None
            extra.append(position)
        offset = read(position, survey)
        return OffsetEstimate(offset, 0.74, 20.0) if offset is not None else OffsetEstimate(None, 0.2, 5.0, "nothing")

    original = analyze._measure_window
    root = tempfile.mkdtemp(prefix="audiosync-scripted-")
    analyze._measure_window = scripted
    try:
        paths = [os.path.join(root, name) for name in ("video.wav", "dub.wav")]
        for path in paths:
            sf.write(path, np.zeros(int(seconds * 2000), dtype=np.float32), 2000)
        result = analyze_pair(*paths, window_s=window_s, window_count=window_count, timeline=False, find_cuts=find_cuts)
    finally:
        analyze._measure_window = original
        shutil.rmtree(root, ignore_errors=True)
    return result, extra


def test_scatter_split_in_two_is_not_a_cut():
    """The last windows of a scattered pair sit 130 ms from the rest, and it
    was reported as a cut there and its delay withheld, beside another app
    that measured the same two files and filled it in. Audio the split was not
    drawn through reads the one offset on both sides, so there is one."""
    import numpy as np  # noqa: PLC0415

    def read(position, survey):
        return 19200.0 + (WANDER[survey] if survey is not None else 11.0)

    on, extra = _scripted_pair(read, 20)
    assert on.cut is None and not on.is_likely_cut, on.cut
    assert 0 < len(extra) <= 4, f"{len(extra)} windows spent asking"
    # The delay is the middle of what the windows read, said once.
    assert abs(on.delay_ms - float(np.median([19200.0 + d for d in WANDER[:17]]))) < 6.0, on.delay_ms
    assert on.delay_at_start_ms == on.delay_ms
    # Where the windows sat apart is said, since one look there settles it.
    assert any("to the end" in w and "0.1" in w for w in on.warnings), on.warnings

    off, _ = _scripted_pair(read, 20, find_cuts=False)
    assert off.delay_ms == on.delay_ms and off.delay_at_start_ms == on.delay_at_start_ms


def test_a_cut_through_scatter_is_kept_when_new_audio_reads_both_levels():
    """The same windows, and audio between them that does read 130 ms more on
    the far side: that is a cut, however much its windows scatter."""
    split = plan_windows(1600.0, 30.0, 20)[17] - 10.0

    def read(position, survey):
        if survey is not None:
            return 19200.0 + WANDER[survey]
        return 19200.0 + (138.0 if position > split else 8.0)

    result, _ = _scripted_pair(read, 20)
    assert result.cut is not None and abs(result.cut.magnitude_ms - 130.0) < 20.0, result.cut
    assert abs(result.delay_ms - 19200.0) < 25.0, result.delay_ms

    # Audio there that reads neither level supports neither.
    silent, _ = _scripted_pair(lambda position, survey: 19200.0 + WANDER[survey] if survey is not None else None, 20)
    assert silent.cut is None


def test_the_cut_check_never_changes_the_delay():
    """Off, a cut was not looked for at all, so a spliced pair's delay was an
    average of its two halves, true of neither. It is the one before the cut
    either way; the check decides whether a cut is reported, or noted."""
    case = _case("local_cut")
    options = dict(window_s=6.0, window_count=6, timeline=False)
    on = analyze_pair(case["primary"], case["secondary"], **options)
    off = analyze_pair(case["primary"], case["secondary"], find_cuts=False, **options)
    assert on.cut is not None and off.cut is None and not off.is_likely_cut
    assert off.delay_ms == on.delay_ms and off.delay_at_start_ms == on.delay_at_start_ms, (off.delay_ms, on.delay_ms)
    assert off.confidence == on.confidence
    assert any("aligns only the part before it" in w for w in off.warnings), off.warnings


def test_a_cut_resting_on_one_window_settles_the_delay_either_way():
    """One window past a cut is the last of the film; probing has to reproduce
    it before it counts, and with the cut check off it still has to, or the
    delay would be a line drawn through both sides of the cut."""
    last = plan_windows(1600.0, 30.0, 6)[-1]

    def read(position, survey):
        return 3000.0 if position < last - 60.0 else 1000.0

    on, _ = _scripted_pair(read, 6)
    off, _ = _scripted_pair(read, 6, find_cuts=False)
    assert on.cut is not None and off.cut is None
    assert off.delay_ms == on.delay_ms == 3000.0 and off.delay_at_start_ms == 3000.0, (off.delay_ms, on.delay_ms)


def _confirmed_pair(offset_at, **options):
    """``analyze_pair`` over a two-hour film whose windows the waveforms
    confirm wherever ``offset_at(start, end)`` gives an offset, and which
    find nothing where it gives None or one outside their search. Returns the
    result and the windows asked for."""
    import shutil  # noqa: PLC0415
    import tempfile  # noqa: PLC0415
    from types import SimpleNamespace  # noqa: PLC0415

    import audiosync.analyze as analyze  # noqa: PLC0415
    from audiosync.correlate import NO_PEAK, OffsetEstimate  # noqa: PLC0415

    asked = []

    def scripted(primary, secondary, position, length, reach, token, one=0, other=0, rate=16000, expect_ms=None, **_):
        asked.append((position, length))
        speed = rate / 16000.0
        offset = offset_at(position, position + length)
        near = offset is not None and (
            abs(offset) <= reach if expect_ms is None
            else abs(analyze._compensated_ms(position, offset, speed) - expect_ms) <= analyze.NARROW_SEARCH_MS)
        return OffsetEstimate(offset, 1.0, 500.0, confirmed=True) if near else OffsetEstimate(None, 0.0, 1.0, NO_PEAK)

    stream = SimpleNamespace(codec="flac", sample_rate=48000)
    info = SimpleNamespace(
        duration=7600.0, fps=24.0, has_audio=True, audio_tracks=[stream], audio_codec="flac", sample_rate=48000,
        container_format="matroska")
    kept = analyze._measure_window, analyze.probe, analyze._Reads.ahead, analyze._Reads.warm
    root = tempfile.mkdtemp(prefix="audiosync-confirmed-")
    analyze._measure_window, analyze.probe = scripted, lambda path, token=None: info
    analyze._Reads.ahead, analyze._Reads.warm = lambda *a, **k: None, lambda self: lambda: None
    try:
        paths = [os.path.join(root, name) for name in ("video.mkv", "dub.mka")]
        for path in paths:
            open(path, "wb").close()
        result = analyze_pair(*paths, timeline=False, **options)
    finally:
        analyze._measure_window, analyze.probe, analyze._Reads.ahead, analyze._Reads.warm = kept
        shutil.rmtree(root, ignore_errors=True)
    return result, asked


def test_a_film_cut_in_three_places_is_not_one_delay_at_a_hundred_percent():
    """Six windows, every one confirmed, that read 350, -150, -150, -1150,
    -150 and -150 ms: the majority was reported as the delay, 500 ms from the
    truth, at 100% and with nothing said, because the rest were trimmed as
    strays."""
    def offset_at(start, end):
        return 350.0 - 500.0 * (start >= 1450.0) - 1000.0 * (start >= 3900.0) + 1000.0 * (start >= 5900.0)

    on, asked = _confirmed_pair(offset_at)
    assert on.error is None and abs(on.delay_ms - 350.0) < 0.01 and abs(on.delay_at_start_ms - 350.0) < 0.01, on.delay_ms
    assert [round(e["jumpMs"]) for e in on.edits] == [-500, -1000, 1000], on.edits
    for edit, truth in zip(on.edits, (1450.0, 3900.0, 5900.0)):
        assert abs(edit["videoS"] - truth) <= edit["uncertaintyS"] + 1.0 and edit["uncertaintyS"] < 16.0, edit
    told = on.to_dict()
    assert told["isLikelyCut"] and told["cutCount"] == 3 and told["isMinorCuts"] and not told["isRateMismatch"]
    # From the samples, and said so: no plan of the whole film comes with it.
    assert told["method"] == "survey" and told["timeline"] is None
    assert sum(length for _, length in asked) < 900.0, "more was read than a few minutes of the film"

    off, _ = _confirmed_pair(offset_at, find_cuts=False)
    assert off.delay_ms == on.delay_ms and off.delay_at_start_ms == on.delay_at_start_ms
    assert not off.is_likely_cut and any("2 more times" in w for w in off.warnings), off.warnings


def test_a_cut_in_a_film_at_another_speed_keeps_both_apart():
    speed = 1000.0 / 1001.0

    def offset_at(start, end):
        return ((start + (0.1 if start < 3000.0 else -0.9)) / speed - start) * 1000.0

    result, _ = _confirmed_pair(offset_at)
    assert result.is_rate_mismatch and abs(result.drift_ms_per_s - 1.0) < 1e-6, result.drift_ms_per_s
    assert abs(result.delay_at_start_ms - 100.1) < 0.1, result.delay_at_start_ms
    assert len(result.edits) == 1 and abs(result.edits[0]["jumpMs"] + 1000.0) < 1.0, result.edits
    assert result.rate_guide["named"] and not result.is_minor_cuts


def test_a_scene_longer_than_the_search_does_not_pass_unsaid():
    """Four minutes missing near the end put the last window outside the
    search, which found nothing there: one delay, 100%, no word of it."""
    def offset_at(start, end):
        return 350.0 if end <= 6800.0 else -239650.0 if start >= 7040.0 else None

    result, _ = _confirmed_pair(offset_at, wide_ms=300000.0)
    assert abs(result.delay_ms - 350.0) < 1e-6 and result.is_likely_cut and not result.is_minor_cuts
    assert abs(result.edits[0]["jumpMs"] + 240000.0) < 1.0 and abs(result.edits[0]["videoS"] - 6800.0) < 30.0, result.edits

    # Nothing there at all is other credits: no cut, and said with where from.
    credits, _ = _confirmed_pair(lambda start, end: 350.0 if end <= 7000.0 else None, wide_ms=300000.0)
    assert abs(credits.delay_ms - 350.0) < 1e-6 and not credits.is_likely_cut
    assert any("After about 1:5" in w for w in credits.warnings), credits.warnings
    # The last seconds are not worth a word.
    whole, _ = _confirmed_pair(lambda start, end: 350.0 if end <= 7570.0 else None, wide_ms=300000.0)
    assert abs(whole.delay_ms - 350.0) < 1e-6 and not whole.warnings, whole.warnings


def test_one_offset_is_one_number():
    """Where nothing drifts, the delay an app shows and the delay an app
    applies are the same number: read off a line fitted through scatter, the
    second sat 1.6 ms from the first. A drift too small to report that the
    windows do measure is still followed back to the start."""
    scattered, _ = _scripted_pair(lambda position, survey: 5000.0 + WANDER[survey], 12)
    assert scattered.delay_at_start_ms == scattered.delay_ms
    assert abs(scattered.delay_ms - 4997.0) < 0.01, scattered.delay_ms  # the median of what they read

    drifting, _ = _scripted_pair(lambda position, survey: 5000.0 + 0.01 * position, 12)
    assert drifting.delay_at_start_ms == drifting.delay_ms
    assert abs(drifting.delay_ms - 5000.0) < 0.01, drifting.delay_ms


def test_a_slope_through_scatter_is_not_a_drift():
    """Six weak windows spread over 250 ms fit a line of 0.15 ms/s, and its
    t=0, which an app fills in, was 364 ms from a delay their middle had right
    to 3 ms. A drift has to stand clear of what the windows scatter by; a real
    one does, by hundreds of times."""
    offsets = {10: 15.0, 11: -112.0, 12: -172.0, 15: -6.0, 16: 50.0, 18: 78.0}
    weak, _ = _scripted_pair(lambda position, survey: 5000.0 + offsets[survey] if survey in offsets else None, 20)
    assert not weak.has_significant_drift and weak.drift_ms_per_s is None, weak.drift_ms_per_s
    assert weak.delay_at_start_ms == weak.delay_ms and abs(weak.delay_ms - 5000.0) < 45.0, weak.delay_ms
    assert weak.confidence < 0.5, "six windows over 250 ms are not a measurement"

    # 0.2 ms/s through windows that scatter by 10 ms: 320 ms across the file.
    noise = (4, -9, 7, -3, 10, -8, 2, -6, 9, -4, 5, -10)
    real, _ = _scripted_pair(lambda position, survey: 5000.0 + 0.2 * position + noise[survey] if survey is not None else None, 12)
    assert real.has_significant_drift, real.drift_ms_per_s
    assert abs(real.delay_at_start_ms - 5000.0) < 15.0, real.delay_at_start_ms

    # One window that found something else entirely hides no drift from the rest.
    stray, _ = _scripted_pair(
        lambda position, survey: 9000.0 if survey == 4 else 5000.0 + position + noise[survey or 0], 8)
    assert stray.has_significant_drift and abs(stray.drift_ms_per_s - 1.0) < 0.05, stray.drift_ms_per_s


def test_windows_that_scatter_are_not_passed_as_a_measurement():
    """Six windows that each found the dub, but by +-150 ms around anything a
    line or a level could make of them, agree on nothing: their delay is held
    under the 0.5 a caller fills a field at, and the scatter is said."""
    import numpy as np  # noqa: PLC0415

    from audiosync.analyze import PairResult, WindowResult, _guard_scattered_survey  # noqa: PLC0415
    from audiosync.correlate import OffsetEstimate  # noqa: PLC0415

    def survey(offsets):
        result = PairResult("v.mkv", "d.eac3")
        result.windows = [WindowResult(160.0 * i, OffsetEstimate(o, 0.85, 20.0)) for i, o in enumerate(offsets)]
        result.delay_ms = result.delay_at_start_ms = float(np.median(offsets))
        result.confidence = 0.85
        return result

    scattered = survey([2240.0, 2010.0, 2190.0, 1880.0, 2160.0, 1940.0])
    _guard_scattered_survey(scattered)
    assert scattered.confidence < 0.5 and any("disagree" in w for w in scattered.warnings), scattered.warnings

    # As scattered as one window to the next, but enough of them to know the
    # middle: a dub that wanders by 30 ms has one best delay, and it is said
    # how far parts of the film may sit from it.
    wandering = survey([2030.0, 2034.0, 1970.0, 1966.0, 2032.0, 1968.0, 2031.0, 1969.0, 2035.0, 1965.0, 2033.0, 1967.0])
    _guard_scattered_survey(wandering)
    assert wandering.confidence == 0.85, wandering.warnings
    assert any("disagree" in w for w in wandering.warnings), wandering.warnings

    # Three windows of six that agree to the millisecond on the waveforms are
    # the answer, whatever the others found.
    minority = survey([2000.0, 2000.4, 1999.8, 2400.0, 1500.0, 2900.0])
    for w in minority.windows[:3]:
        w.agrees, w.estimate.confirmed = True, True
    _guard_scattered_survey(minority)
    assert minority.confidence == 0.85 and not minority.warnings, minority.warnings

    steady = survey([2000.0, 2003.0, 1998.0, 2001.0, 1999.0, 2002.0])
    steady.agreeing_windows = 6
    _guard_scattered_survey(steady)
    assert steady.confidence == 0.85 and not steady.warnings


def test_cuts_of_a_second_or_two_are_minor_and_a_scene_is_not():
    """Black between scenes that one master holds and the other does not is a
    minor cut: more than a slip, since the delay no longer holds after it,
    and small enough that cutting or padding the dub there mends the file."""
    from types import SimpleNamespace  # noqa: PLC0415

    from audiosync.analyze import MINOR_CUT_MAX_S, PairResult  # noqa: PLC0415
    from audiosync.segments import Step  # noqa: PLC0415

    def pair(cut=None, levels=2, edits=(), gaps=()):
        result = PairResult("video.mkv", "dub.ac3", primary_fps=23.976, edits=list(edits), gaps=list(gaps))
        if cut is not None:
            result.cut = Step(before_ms=10.0, after_ms=10.0 + cut, split_position_s=600.0, earliest_s=590.0,
                              latest_s=610.0, levels=levels)
        return result

    def edit(size_s, kind="missing"):
        sign = -1.0 if kind == "missing" else 1.0
        return {"kind": kind, "jumpMs": sign * size_s * 1000.0, "offsetBeforeMs": 0.0,
                "offsetAfterMs": sign * size_s * 1000.0, "videoS": 600.0, "uncertaintyS": 0.0,
                "missingS": size_s if kind != "extra" else 0.0, "extraS": size_s if kind == "extra" else 0.0}

    half, one = pair(edits=[edit(0.5)]), pair(edits=[edit(0.5), edit(1.0, "extra"), edit(1.0)])
    assert half.is_minor_cuts and one.is_minor_cuts
    assert one.to_dict()["cutCount"] == 3 and abs(one.to_dict()["largestCutMs"] - 1000.0) < 1e-6
    assert one.to_dict()["isMinorCuts"] and one.to_dict()["minorCutLimitMs"] == MINOR_CUT_MAX_S * 1000.0
    assert pair(cut=-500.0).is_minor_cuts, "the survey's one step is sized too"
    assert pair(edits=[edit(48 * 1001 / 24000)]).is_minor_cuts, "two seconds of black at 23.976 fps is 2.002 s"

    assert not pair(edits=[edit(0.5), edit(MINOR_CUT_MAX_S + 0.5)]).is_minor_cuts, "one scene among them is a different cut"
    assert not pair(edits=[edit(0.03)]).is_minor_cuts, "a slip needs nothing done, so it is not a cut to mend"
    assert not pair(edits=[edit(0.5, "replaced")]).is_minor_cuts, "a replaced scene is other material, however short"
    assert not pair(edits=[edit(0.5)], gaps=[{"reason": "unmatched"}]).is_minor_cuts
    assert pair(edits=[edit(0.5)], gaps=[{"reason": "tail"}]).is_minor_cuts, "ending early is not a cut"
    assert not pair(cut=-500.0, levels=4).is_minor_cuts, "the survey cannot size changes it only counted"
    assert not pair().is_minor_cuts and pair().to_dict()["largestCutMs"] is None

    converted = pair(edits=[edit(0.5)])
    converted.rate_diagnosis = SimpleNamespace(is_rate_mismatch=True, is_likely_cut=False)
    assert converted.is_rate_mismatch and not converted.is_minor_cuts, "another speed is never a minor cut"


def test_reading_ahead_changes_how_long_a_pair_takes_and_nothing_else():
    """The survey's reads are started together and waited for; measured with
    every read made on the spot instead, a pair comes out the same to the
    last digit, cut and all."""
    import audiosync.analyze as analyze  # noqa: PLC0415

    case = _case("local_cut")
    options = dict(window_s=6.0, window_count=6, timeline=False)
    ahead = analyze_pair(case["primary"], case["secondary"], **options)

    original = analyze._Reads.ahead
    analyze._Reads.ahead = lambda self, *read: None
    try:
        on_the_spot = analyze_pair(case["primary"], case["secondary"], **options)
    finally:
        analyze._Reads.ahead = original

    assert ahead.cut is not None, "precondition: the case holds a cut"
    assert [w.estimate.delay_ms for w in ahead.windows] == [w.estimate.delay_ms for w in on_the_spot.windows]
    assert (ahead.delay_ms, ahead.delay_at_start_ms, ahead.confidence) == (
        on_the_spot.delay_ms, on_the_spot.delay_at_start_ms, on_the_spot.confidence)
    assert (ahead.cut.position_s, ahead.cut.magnitude_ms) == (on_the_spot.cut.position_s, on_the_spot.cut.magnitude_ms)


def test_a_read_that_was_started_is_the_read_made_on_the_spot():
    import shutil  # noqa: PLC0415
    import tempfile  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415
    import soundfile as sf  # noqa: PLC0415

    from audiosync.analyze import _Reads  # noqa: PLC0415
    from audiosync.media import load_audio  # noqa: PLC0415

    sr = 16000
    root = tempfile.mkdtemp(prefix="audiosync-reads-")
    try:
        video, dub = os.path.join(root, "video.wav"), os.path.join(root, "dub.wav")
        sf.write(video, _speechlike(30.0, sr, seed=31), sr)
        sf.write(dub, _speechlike(30.0, sr, seed=32), sr)
        reads = _Reads(video, dub, 0, 0, None)
        reads.ahead("primary", sr, 4.0, 6.0)
        reads.ahead("secondary", sr, 2.0, 10.0)
        for which, path, offset, duration in (("primary", video, 4.0, 6.0), ("secondary", dub, 2.0, 10.0)):
            direct = load_audio(path, sr, duration=duration, offset=offset, channels=2)
            assert np.array_equal(reads.take(which, sr, offset, duration), direct), which
        # The video's window is kept for the next measurement of it; one never
        # started is read when asked for.
        assert np.array_equal(reads.take("primary", sr, 4.0, 6.0), load_audio(video, sr, duration=6.0, offset=4.0, channels=2))
        assert np.array_equal(reads.take("secondary", sr, 12.0, 5.0), load_audio(dub, sr, duration=5.0, offset=12.0, channels=2))
        reads.close()
        reads.ahead("primary", sr, 9.0, 6.0)
        assert not reads._started, "nothing is started once the survey is done"
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_a_pair_nothing_was_found_for_is_searched_wider_by_the_engine_itself():
    """A dub 20 s late is outside a 5 s search. Asked to, the engine searches
    it again further out and finds it, so every app that asks the same way
    gets the delay; not asked, or asked for no more than it searched, it
    reports what the first search did."""
    import shutil  # noqa: PLC0415
    import tempfile  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415
    import soundfile as sf  # noqa: PLC0415

    sr = 16000
    signal = _speechlike(240.0, sr, seed=41)
    late = np.concatenate([np.zeros(int(20.0 * sr), dtype=np.float32), signal])[: len(signal)]
    root = tempfile.mkdtemp(prefix="audiosync-wide-")
    try:
        primary, secondary = os.path.join(root, "video.wav"), os.path.join(root, "dub.wav")
        sf.write(primary, signal, sr)
        sf.write(secondary, late, sr)
        options = dict(window_s=15.0, window_count=4, max_offset_ms=5000.0, timeline=False)
        narrow = analyze_pair(primary, secondary, **options)
        assert not narrow.placed and not narrow.searched_wide

        marks = []
        wide = analyze_pair(primary, secondary, wide_ms=60000.0, progress=marks.append, **options)
        assert wide.placed and wide.searched_wide and wide.to_dict()["searchedWide"]
        assert abs(wide.delay_ms - 20000.0) < 1.0, wide.delay_ms
        assert any("searched over 60 s" in w for w in wide.warnings), wide.warnings
        assert marks[-1] == 100 and marks.count(100) == 1, "the bar reaches the end once"

        same = analyze_pair(primary, secondary, wide_ms=5000.0, **options)
        assert not same.placed and not same.searched_wide

        # A pair the first search placed is never searched again.
        near = analyze_pair(primary, primary, wide_ms=60000.0, **options)
        assert near.placed and not near.searched_wide and abs(near.delay_ms) < 0.5
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_a_dub_far_off_is_found_before_the_whole_timeline_is_read():
    """A dub 20 s late is outside a 5 s search, so no window of the survey
    finds it. One long window says where it is and the pair is measured there
    like any other: the answer in seconds, and the same one the whole timeline
    gave. A far-off dub that is also cut is not settled by a long window, and
    is still laid along its timeline."""
    import shutil  # noqa: PLC0415
    import tempfile  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415
    import soundfile as sf  # noqa: PLC0415

    import audiosync.analyze as engine  # noqa: PLC0415

    sr = 16000
    signal = _speechlike(240.0, sr, seed=43)
    # A dub with twenty seconds of its own before the film starts.
    late = np.concatenate([0.01 * _speechlike(20.0, sr, seed=44), signal]).astype(np.float32)
    # The same dub with eight seconds taken out half way.
    cut_at = int(120.0 * sr)
    late_and_cut = np.concatenate([late[:cut_at], late[cut_at + int(8.0 * sr):]])
    root = tempfile.mkdtemp(prefix="audiosync-far-")
    read_whole = []
    measure_timeline = engine._measure_timeline

    def spy(*args, **kwargs):
        read_whole.append(args[2])
        return measure_timeline(*args, **kwargs)

    engine._measure_timeline = spy
    try:
        primary, far, far_cut = (os.path.join(root, name) for name in ("video.wav", "far.wav", "far_cut.wav"))
        sf.write(primary, signal, sr)
        sf.write(far, late, sr)
        sf.write(far_cut, late_and_cut, sr)
        options = dict(window_s=15.0, window_count=4, max_offset_ms=5000.0, timeline=True)

        marks = []
        found = analyze_pair(primary, far, wide_ms=60000.0, progress=marks.append, **options)
        assert found.placed and found.searched_wide, found.error
        assert abs(found.delay_ms - 20000.0) < 1.0, found.delay_ms
        assert found.method == "survey" and not found.is_likely_cut, found.method
        assert len(found.windows) == 4, "measured by the survey's own windows, not the long one"
        assert read_whole == [], "the whole timeline was not read for it"
        assert any("searched over 60 s" in w for w in found.warnings), found.warnings
        assert marks == sorted(marks) and marks[-1] == 100 and marks.count(100) == 1, marks

        # Without the wider search the timeline is what finds it, at the same place.
        slow = analyze_pair(primary, far, **options)
        assert read_whole == [far] and slow.placed and not slow.searched_wide
        assert abs(slow.delay_at_start_ms - found.delay_ms) < 2.0, (slow.delay_at_start_ms, found.delay_ms)

        del read_whole[:]
        cut = analyze_pair(primary, far_cut, wide_ms=60000.0, **options)
        assert read_whole == [far_cut], "a cut is the timeline's to lay out"
        assert cut.is_likely_cut and abs(cut.delay_at_start_ms - 20000.0) < 5.0, (cut.is_likely_cut, cut.delay_at_start_ms)
    finally:
        engine._measure_timeline = measure_timeline
        shutil.rmtree(root, ignore_errors=True)


def test_windows_put_where_the_dub_has_no_audio_are_measured_again_where_it_has():
    """A dub that starts 50 s into the video leaves the survey's first window
    with nothing to find. The windows that found it agree, so the pair is
    measured again with every window inside the dub and is one clean delay,
    without the whole timeline being read. A window that found nothing where
    the dub does have audio is still the timeline's to explain."""
    import shutil  # noqa: PLC0415
    import tempfile  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415
    import soundfile as sf  # noqa: PLC0415

    import audiosync.analyze as engine  # noqa: PLC0415
    from audiosync.analyze import _agreed_past_absent_windows  # noqa: PLC0415

    sr = 16000
    signal = _speechlike(300.0, sr, seed=47)
    recap_s = 50.0
    without_recap = signal[int(recap_s * sr):]
    # The same dub with a stretch of other audio where a scene was replaced.
    replaced = without_recap.copy()
    replaced[int(80.0 * sr):int(115.0 * sr)] = _speechlike(35.0, sr, seed=48)
    root = tempfile.mkdtemp(prefix="audiosync-absent-")
    read_whole = []
    measure_timeline = engine._measure_timeline

    def spy(*args, **kwargs):
        read_whole.append(args[2])
        return measure_timeline(*args, **kwargs)

    engine._measure_timeline = spy
    try:
        primary, dub, other = (os.path.join(root, name) for name in ("video.wav", "dub.wav", "replaced.wav"))
        sf.write(primary, signal, sr)
        sf.write(dub, without_recap, sr)
        sf.write(other, replaced, sr)
        options = dict(window_s=20.0, window_count=6, max_offset_ms=60000.0, timeline=True)

        survey = engine._analyze(primary, dub, **dict(options, timeline=False))
        assert not survey.windows[0].usable and all(w.usable for w in survey.windows[1:]), [
            w.usable for w in survey.windows
        ]
        assert abs(_agreed_past_absent_windows(survey) + recap_s * 1000.0) < 1.0

        marks = []
        found = analyze_pair(primary, dub, progress=marks.append, **options)
        assert read_whole == [], "the whole timeline was not read for it"
        assert found.method == "survey" and found.placed and not found.is_likely_cut
        assert abs(found.delay_ms + recap_s * 1000.0) < 1.0, found.delay_ms
        assert len(found.windows) == 6 and all(w.usable for w in found.windows)
        assert all(w.position_s >= recap_s for w in found.windows), [w.position_s for w in found.windows]
        assert any("no audio for the first 50 s" in w for w in found.warnings), found.warnings
        assert marks == sorted(marks) and marks[-1] == 100 and marks.count(100) == 1, marks

        # A window inside the dub that found nothing excuses nothing.
        partly = engine._analyze(primary, other, **dict(options, timeline=False))
        assert _agreed_past_absent_windows(partly) is None, [w.usable for w in partly.windows]
        analyze_pair(primary, other, **options)
        assert read_whole == [other]
    finally:
        engine._measure_timeline = measure_timeline
        shutil.rmtree(root, ignore_errors=True)

