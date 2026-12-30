"""From the map to the plan the rest of the app writes a track from.

``mapper`` says which part of the dub is the video's at every moment and
why the rest is not. This turns that into a ``DubSyncPlan`` -- the pieces
``dubrender`` writes, the edits and gaps the app lists, the delay the Delay
page quotes -- so everything downstream of the planner is untouched by how
the map was found.
"""

from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, List, Optional

import numpy as np

from ..dubplan.plan import DRAFT_NOTE, DubSyncPlan, Segment, UNMATCHED_NOTE, _clock, _duration
from ..framerate import _format_fps, exact_rate
from ..media import CancellationToken, MediaError, probe
from .mapper import Mapping, Stretch, map_tracks
from .pcm import SR, Pcm, decode

MIN_PLAN_S = 10.0
"""A track shorter than this cannot be laid on anything."""

SILENT_RMS = 3.0
"""RMS of a whole track, in 16-bit steps, below which it is silence: about
-80 dBFS, under any real mix's noise floor."""

PITCH_KEPT_MARK = "speed was changed with its pitch kept"
"""In the warning of a plan laid by its grains (``Mapping.evidence``): how a
measurement taken from the plan knows to say so too."""

JOIN_LAG_S = 0.0005
"""Two neighbouring pieces whose lags are this close are one piece: the
same lag measured twice -- a scene that shares only its bass with the video
reads a third of a millisecond either way. No wider, or a slow drift, which
is a staircase of such pieces, would be flattened into its first step."""

EDGE_KEEP_MAX_S = 30.0
"""Dub audible before the first stretch or after the last, at that
stretch's lag, is kept only this far, and never further than the stretch
is long. Inside the file a kept span has the same lag on both sides for
evidence; at the ends there is one side, and a seven-second stretch cannot
vouch for four minutes -- in a dub made of episodes it vouched for another
episode's ending."""

GUESS_WARN_S = 0.5
"""A guessed step that may misplace this much dub is a warning, not a note."""

MIN_FILL_S = 0.02
"""A sliver of the original shorter than this is a click, not a fill."""

MAX_FILL_GAIN_DB = 12.0
"""How far the original is allowed to be re-levelled to sit among the dub."""

FILL_GAIN_PIECE_S = 60.0
"""The level difference is read in pieces this long across every stretch."""

KEPT_NOTES_MAX = 6
"""More spans kept than this are told as one note."""

RATE_NAME_REACH = 5e-6
"""A speed within this of a standard conversion is named as that rate."""

WEAK_SHARE = 0.5
"""A pair in which less than this share of the frames near a match agree
shares little: the plan says so."""

NOTES = {
    "head": "dub starts late",
    "tail": "past dub end",
    "cut": "dub is cut here",
    "silent": "dub is silent here",
    "unmatched": UNMATCHED_NOTE,
    "other": UNMATCHED_NOTE,
    "lead": UNMATCHED_NOTE,
    "trail": UNMATCHED_NOTE,
    "near": UNMATCHED_NOTE,
    "step": "dub is cut here",
}

ProgressFn = Callable[[int, str], None]
LogFn = Callable[[str], None]


def plan_tracks(
    video_path: str,
    dub_path: str,
    video_track: int = 0,
    dub_track: int = 0,
    speed: Optional[float] = None,
    fill_gain_db: Optional[float] = None,
    keep_unmatched_dub: bool = True,
    token: Optional[CancellationToken] = None,
    progress: Optional[ProgressFn] = None,
    log: Optional[LogFn] = None,
    dub_rate: Optional[float] = None,
    draft: Optional[Callable[[DubSyncPlan], None]] = None,
) -> DubSyncPlan:
    """Work out which stretch of the dub belongs at every moment of the
    video. The arguments are ``dubsync.plan_dubsync``'s."""
    plan = DubSyncPlan(video_path, dub_path, video_track, dub_track)
    say = log or (lambda _m: None)

    def report(percent: float, stage: str) -> None:
        if progress:
            progress(int(max(0, min(100, percent))), stage)

    video: Optional[Pcm] = None
    dub: Optional[Pcm] = None
    try:
        report(0, "probing")
        video_info = probe(video_path, token)
        dub_info = probe(dub_path, token)
        if not video_info.has_audio:
            plan.error = f"{os.path.basename(video_path)} has no audio to compare against"
            return plan
        if not dub_info.has_audio:
            plan.error = f"{os.path.basename(dub_path)} has no audio"
            return plan
        plan.video_duration_s = float(video_info.duration or 0.0)
        plan.dub_duration_s = float(dub_info.duration or 0.0)

        # Both files at once: each is one FFmpeg reading from the top.
        report(1, "reading both tracks")
        done = [0.0, 0.0]

        def reading(index: int) -> Callable[[float], None]:
            def tell(fraction: float) -> None:
                done[index] = fraction
                report(1 + 34 * min(done), "reading both tracks")
            return tell

        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [
                pool.submit(decode, video_path, video_track, token, reading(0)),
                pool.submit(decode, dub_path, dub_track, token, reading(1)),
            ]
            failure: Optional[BaseException] = None
            tracks: List[Optional[Pcm]] = []
            for job in jobs:
                try:
                    tracks.append(job.result())
                except BaseException as exc:  # noqa: BLE001 - raised again once both are closed
                    tracks.append(None)
                    failure = failure or exc
        video, dub = tracks
        if failure is not None:
            raise failure

        for track in (video, dub):
            if track.issues:
                plan.warnings.append(
                    f"{os.path.basename(track.path)} is damaged: FFmpeg hit {len(track.issues)} decoding error"
                    f"{'s' if len(track.issues) != 1 else ''} reading it and decoded past them (first: "
                    f"{track.issues[0]}). Anything measured across the damage may be off; a clean copy of the "
                    "file is the fix."
                )
        # The decoded length is the truth; the probe was only a progress hint.
        plan.video_duration_s = video.duration_s
        plan.dub_duration_s = dub.duration_s
        for track, role in ((video, "video"), (dub, "dub")):
            name = os.path.basename(track.path)
            if track.duration_s < MIN_PLAN_S:
                plan.error = (
                    f"{name} is only {track.duration_s:.1f} s long; laying a dub on a video needs at least "
                    f"{MIN_PLAN_S:.0f} s of audio."
                )
                return plan
            if track.mid_rms < SILENT_RMS and track.side_rms < SILENT_RMS:
                plan.error = (
                    f"The {role}'s audio ({name}) is silent from start to end. It may be an empty or muted "
                    "track, or the wrong track of the file."
                )
                return plan
        say(
            f"original {_clock(video.duration_s)}, dub {_clock(dub.duration_s)}: "
            f"dub is {_duration(abs(video.duration_s - dub.duration_s))} "
            f"{'shorter' if dub.duration_s < video.duration_s else 'longer'}"
        )

        video_rate = exact_rate(float(video_info.fps)) if video_info.fps else None
        if video_rate is not None:
            plan.video_fps = float(video_rate)
        asked = speed is not None
        if speed is None and dub_rate is not None:
            mastering = exact_rate(float(dub_rate))
            if video_rate is None:
                say(f"the dub was said to be mastered at {_format_fps(float(dub_rate))} fps, but the video "
                    "carries no frame rate; the audio decides")
            elif mastering is None:
                say(f"{dub_rate} is not a standard frame rate; the audio decides")
            else:
                speed = float(mastering / video_rate)
                asked = True
                say(
                    f"video is {_format_fps(plan.video_fps)} fps, dub said to be mastered at "
                    f"{_format_fps(float(mastering))} fps: played at {speed:.6f}x"
                )

        def show(stretches: List[Stretch]) -> None:
            if draft is None or not stretches:
                return
            sketch = DubSyncPlan(
                video_path, dub_path, video_track, dub_track, speed=plan.speed,
                video_duration_s=plan.video_duration_s, dub_duration_s=plan.dub_duration_s,
                video_fps=plan.video_fps, segments=_draft_segments(stretches, plan.video_duration_s),
            )
            draft(sketch)

        mapping = map_tracks(
            video, dub, speed=speed, log=say, token=token, draft=show,
            progress=lambda fraction, stage: report(35 + 55 * fraction, stage),
        )
        plan.speed = float(mapping.speed)
        if plan.video_fps is not None:
            # The rate the dub was mastered at, implied by the speed: the dub
            # runs at ``speed`` times the video's clock. A speed is measured
            # to a few parts in ten million, which is the standard rate it
            # is and not a rate of its own.
            implied = plan.speed * plan.video_fps
            standard = exact_rate(implied)
            named = standard is not None and abs(float(standard) / implied - 1.0) <= RATE_NAME_REACH
            plan.dub_rate = float(standard) if named else round(implied, 6)
            if not asked:
                plan.rate_confirmed = bool(mapping.speed_confirmed)
                if not plan.rate_confirmed:
                    plan.warnings.append(
                        f"the video is {_format_fps(plan.video_fps)} fps and the dub's frame rate could not be "
                        f"confirmed from the audio, so it was taken to be the same; if the dub was mastered at "
                        f"another rate (23.976 against 24 is the common case), set the dub's rate and sync again"
                    )
        if mapping.error:
            plan.error = mapping.error
            return plan

        report(92, "assembling the plan")
        plan.notes.append(_evidence_note(mapping))
        say(plan.notes[-1])
        plan.notes.extend(mapping.notes)
        if mapping.evidence == "grains":
            plan.warnings.append(
                f"the dub's {PITCH_KEPT_MARK}, which leaves it wandering about "
                f"{max(1, round(mapping.wander_s * 1000.0))} ms either side of the video's time all the way along: "
                "it is laid to within that, and a cut in it is placed to a tenth of a second or so, not to the "
                "sample; check the cuts"
            )
        elif mapping.evidence == "bands":
            plan.warnings.append(
                "the dub shares no waveform with the video -- another master, or a speed change that kept the "
                "pitch -- so it was laid by when sound arrives in each band, which places a cut to about a "
                "tenth of a second, not to the sample; check the cuts"
            )
        elif mapping.share < WEAK_SHARE:
            plan.warnings.append(
                f"the dub's music and effects can be heard under only {100 * mapping.share:.0f}% of what was "
                "matched, so parts of it rest on the dub's voices keeping the video's time; listen to the cuts"
            )
        kept: List[str] = []
        plan.segments = _segments(
            mapping.stretches, video.duration_s, keep_unmatched_dub, kept, plan.notes, plan.warnings)
        if len(kept) > KEPT_NOTES_MAX:
            # A dub whose bed drops out under every other line: one note
            # for the lot, not a page of them.
            plan.notes.append(
                f"kept the dub across {len(kept)} spans where it did not correlate: the offset is the "
                f"same either side of each and the dub is not silent (the first: "
                f"{kept[0][len('kept the dub across '):].split(': it did', 1)[0]})"
            )
        else:
            plan.notes.extend(kept)
        if not plan.dub_segments:
            plan.error = "No part of the dub could be placed on the video"
            return plan
        if fill_gain_db is None:
            fill_gain_db = _fill_gain_db(video, dub, plan.segments, plan.speed)
        plan.fill_gain_db = float(fill_gain_db)
        report(100, "done")
        return plan
    except MediaError as exc:
        plan.error = str(exc)
        return plan
    finally:
        for track in (video, dub):
            if track is not None:
                track.close()


def _evidence_note(mapping: Mapping) -> str:
    """What the sync rests on."""
    if mapping.evidence == "grains":
        return (
            f"the tracks share their music and effects a few hundredths of a second at a time, as a speed "
            f"change that kept the pitch leaves them: {100 * mapping.share:.0f}% of the dub's windows were found"
        )
    if mapping.evidence == "bands":
        return (
            f"the tracks share when their music and effects arrive, not the waveform itself: "
            f"{100 * mapping.share:.0f}% of the frames near a match agree"
        )
    return (
        f"the tracks share their music and effects sample for sample: {100 * mapping.share:.0f}% of the frames "
        f"near a match agree, typically {mapping.strength:.0f} noise units strong"
    )


def _segments(
    stretches: List[Stretch], video_s: float, keep_unmatched: bool,
    kept: List[str], notes: List[str], warnings: List[str],
) -> List[Segment]:
    """The map's stretches as the plan's pieces, end to end over the video.

    Where the map has nothing placed it says why (``Stretch.reason``), and
    that decides what plays: the original where the dub lacks the scene, is
    silent, or has something else; the dub where it is only that nothing
    vouches for it -- at the one lag both sides sit at, or a little way
    before the first stretch or after the last -- unless the caller asked
    for those to be replaced. ``kept`` is told each span kept on those
    grounds, ``notes`` and ``warnings`` the rest.
    """
    ordered = sorted(stretches, key=lambda s: s.start_s)
    pieces: List[Segment] = []

    def dub_piece(stretch: Stretch, start: float, end: float) -> Segment:
        lag = float(stretch.lag_s)
        return Segment(
            "dub", start, end, start + lag, offset_s=lag, match=round(float(stretch.covered), 3),
            uncertainty_s=float(max(stretch.start_doubt_s, stretch.end_doubt_s)),
        )

    def fill(start: float, end: float, reason: str) -> None:
        if end - start > 0.0:
            pieces.append(Segment("fill", start, end, start, note=NOTES.get(reason, NOTES["cut"])))

    for index, stretch in enumerate(ordered):
        start = pieces[-1].end_s if pieces else 0.0
        end = video_s if index == len(ordered) - 1 else float(stretch.end_s)
        if end - start <= 0.0:
            continue
        if stretch.lag_s is not None:
            pieces.append(dub_piece(stretch, start, end))
            continue
        before = pieces[-1] if pieces and pieces[-1].kind == "dub" else None
        after = ordered[index + 1] if index + 1 < len(ordered) and ordered[index + 1].lag_s is not None else None
        reason, span = stretch.reason, f"{_clock(start)} - {_clock(end)}"
        if reason == "silent":
            warnings.append(f"the dub is silent across {span}; filled from the original")
        elif reason == "other":
            notes.append(
                f"the original plays across {span}: the dub has something else there -- its music and effects "
                f"are not the video's, and its voices do not follow the video's"
            )
        elif reason == "unmatched" and keep_unmatched and before is not None and after is not None:
            kept.append(
                f"kept the dub across {span}: it did not correlate there, but the offset is the same either "
                f"side and the dub is not silent"
            )
            before.end_s = end
            continue
        elif reason == "lead" and keep_unmatched and after is not None and end - start <= min(EDGE_KEEP_MAX_S, after.length_s):
            notes.append(
                f"kept the dub across {span}: it did not correlate there, but the offset carries on from the "
                f"stretch after it and the dub is not silent"
            )
            # The stretch after it begins here instead.
            pieces.append(dub_piece(after, start, end))
            continue
        elif reason == "trail" and keep_unmatched and before is not None and end - start <= min(EDGE_KEEP_MAX_S, before.length_s):
            notes.append(
                f"kept the dub across {span}: it did not correlate there, but the offset carries on from the "
                f"stretch before it and the dub is not silent"
            )
            before.end_s = end
            continue
        elif reason in ("near", "step") and before is not None and after is not None:
            step = before.offset_s - float(after.lag_s)   # > 0: the video has this much the dub lacks
            hole = max(step, 0.0)
            room = max(0.0, (end - start) - hole)
            exposure = room / 2.0
            if keep_unmatched or (reason == "near" and room <= NEAR_ROOM_S):
                # The dub is there on both sides, this far apart. One gives
                # way to the other at the edge of the better placed of the
                # two, where the map says one is; else in the middle, which
                # misplaces at most half of what lies between.
                guessed = stretch.step_s is None
                cut = start + exposure if guessed else min(max(float(stretch.step_s), start), start + room)
                before.end_s = cut
                if reason == "step":
                    fill(cut, cut + hole, "cut" if hole >= MIN_FILL_S else "")
                    if hole < MIN_FILL_S:
                        before.end_s = cut + hole
                    if room < 0.05:
                        how = "exact: the gap is the missing length"
                    elif guessed:
                        how = f"guessed; up to {exposure:.1f}s of dub may sit {abs(step):.1f}s off"
                    else:
                        how = "put at the edge of the side that is clearly placed"
                    said = (
                        f"kept the dub across {span}: it did not correlate there, and the offset steps by "
                        f"{_step_words(step)} inside it; the step was {how}"
                    )
                    if guessed and exposure >= GUESS_WARN_S:
                        warnings.append(said + f" ({_clock(cut)}) -- check the lips there")
                    elif room >= 0.05:
                        notes.append(said)
                else:
                    # A frame or two is followed, not filled: nothing is
                    # replaced for it. The one side gives way to the other
                    # halfway through what the dub lacks, so neither plays
                    # more than half of it out of place.
                    before.end_s = cut + hole / 2.0
                    if guessed and room >= GUESS_WARN_S:
                        warnings.append(
                            f"kept the dub across {span}, where it did not correlate; its two sides sit "
                            f"{abs(step) * 1000.0:.0f} ms apart and where one gives way to the other "
                            f"({_clock(before.end_s)}) is a guess -- check the lips there"
                        )
                continue
        fill(start, end, reason)
    if pieces and pieces[-1].end_s < video_s:
        pieces[-1].end_s = video_s
    return _joined([p for p in pieces if p.end_s > p.start_s])


NEAR_ROOM_S = 0.1
"""Two sides a frame or two apart with no more than this between them are
a trim and nothing else: there is nothing there to replace."""


def _step_words(step_s: float) -> str:
    """A step in the offset, in the unit it reads best in."""
    return f"{step_s:+.3f} s" if abs(step_s) >= 1.0 else f"{step_s * 1000.0:+.0f} ms"


def _joined(pieces: List[Segment]) -> List[Segment]:
    """Neighbouring dub pieces at one lag as one piece, at the lag of the
    longer: it was measured from more."""
    out: List[Segment] = []
    for piece in pieces:
        last = out[-1] if out else None
        if (
            last is not None and last.kind == "dub" and piece.kind == "dub"
            and abs(last.offset_s - piece.offset_s) <= JOIN_LAG_S
        ):
            total = last.length_s + piece.length_s
            last.match = round((last.match * last.length_s + piece.match * piece.length_s) / max(total, 1e-9), 3)
            last.uncertainty_s = max(last.uncertainty_s, piece.uncertainty_s)
            if piece.length_s > last.length_s:
                last.offset_s = piece.offset_s
                last.source_start_s = last.start_s + piece.offset_s
            last.end_s = piece.end_s
            continue
        out.append(piece)
    return out


def _draft_segments(stretches: List[Stretch], video_s: float) -> List[Segment]:
    """The stretches as they stand, as a whole plan's worth of pieces: the
    rest of the video as fills marked not placed yet."""
    pieces: List[Segment] = []
    cursor = 0.0
    for stretch in sorted((s for s in stretches if s.lag_s is not None), key=lambda s: s.start_s):
        start, end = max(float(stretch.start_s), cursor), min(float(stretch.end_s), video_s)
        if end - start < 0.01:
            continue
        if start > cursor:
            pieces.append(Segment("fill", cursor, start, cursor, note=DRAFT_NOTE))
        lag = float(stretch.lag_s)
        pieces.append(Segment(
            "dub", start, end, start + lag, offset_s=lag, match=round(float(stretch.covered), 3),
            uncertainty_s=float(max(stretch.start_doubt_s, 0.0)),
        ))
        cursor = end
    if cursor < video_s:
        pieces.append(Segment("fill", cursor, video_s, cursor, note=DRAFT_NOTE))
    return pieces


def _rms(track: Pcm, start_s: float, length_s: float) -> float:
    samples = track.span("mid", int(round(start_s * SR)), int(round(length_s * SR)))
    return float(np.sqrt(np.mean(samples.astype(np.float64) ** 2))) if len(samples) else 0.0


def _fill_gain_db(video: Pcm, dub: Pcm, segments: List[Segment], speed: float) -> float:
    """How much louder the dub is than the original, where both exist.

    One number for the whole file: the two mixes differ by a mastering
    level, not scene by scene, and a per-fill gain would pump. Read piece
    by piece, so it depends on the material and not on where the stretches
    happen to be cut.
    """
    ratios, weights = [], []
    for segment in segments:
        if segment.kind != "dub":
            continue
        start = segment.start_s
        while start < segment.end_s - 1.0:
            length = min(FILL_GAIN_PIECE_S, segment.end_s - start)
            # The dub's own clock runs ``speed`` times slower than the plan's.
            ours = _rms(video, start, length)
            theirs = _rms(dub, (start + segment.offset_s) / speed, length / speed)
            if ours > 1e-5 and theirs > 1e-5:
                ratios.append(20.0 * math.log10(theirs / ours))
                weights.append(length)
            start += length
    if not ratios:
        return 0.0
    order = np.argsort(ratios)
    cumulative = np.cumsum(np.array(weights, dtype=np.float64)[order])
    median = float(np.array(ratios)[order][int(np.searchsorted(cumulative, cumulative[-1] / 2.0))])
    return float(max(-MAX_FILL_GAIN_DB, min(MAX_FILL_GAIN_DB, median)))
