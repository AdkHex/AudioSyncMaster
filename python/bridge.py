"""stdin/stdout bridge between the Tauri host and the analysis engine.

Protocol
--------
The host writes one JSON request per line on stdin and reads newline-delimited
JSON events from stdout. Reading commands line-by-line (rather than slurping
stdin to EOF as the original did) means the host can send ``cancel`` while a
run is in flight, and removes the deadlock risk of writing a large request into
a pipe whose reader is not yet draining stdout.

All field names crossing this boundary are camelCase, matching the Rust structs
exactly. The original mixed conventions -- Python emitted ``elapsed_ms`` while
Rust deserialized ``elapsedMs`` with no rename -- so timing data silently
became null on the completion path.
"""

from __future__ import annotations

import json
import os
import queue
import sys
import tempfile
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if hasattr(sys, "_MEIPASS"):
    BASE_DIR = sys._MEIPASS  # type: ignore[attr-defined]
else:
    BASE_DIR = ROOT_DIR
for candidate in (BASE_DIR, ROOT_DIR):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

try:
    from audiosync.analyze import WIDE_SEARCH_MS
    from audiosync.batch import BatchEvents, BatchOptions, run_batch, summarize
    from audiosync.matching import (
        MAX_COMPARE_INPUTS,
        MatchPair,
        list_media,
        match_auto,
        match_folders,
        match_lists,
        match_movies,
        pair_every_combination,
        pair_movie_mode,
        validate_pattern,
    )
    from audiosync.dubrender import EXCERPT_KINDS, RenderOptions, default_output_path, excerpt, resolve_codec
    from audiosync.dubrender import mux as mux_dub
    from audiosync.dubrender import render as render_dub
    from audiosync.dubsync import DubSyncPlan, build_envelope, plan_dubsync, verify_output
    from audiosync.linecheck import line_check
    from audiosync import voicetools
    from audiosync.voicefix import check_voices
    from audiosync.waveform import is_loaded as waveform_loaded
    from audiosync.waveform import load as waveform_load
    from audiosync.waveform import peaks as waveform_peaks
    from audiosync.media import Cancelled, CancellationToken, MediaError, has_ffmpeg, probe
    from audiosync.shots import PictureCuts
    from audiosync.mux import (
        apply_correction,
        choose_preview_position,
        command_string,
        extract_preview,
        plan_correction,
    )
    from audiosync.subs import service as subs_service
    from audiosync.encode import WindowsOnly, require_windows
    from audiosync.encode import atmos as encode_atmos
    from audiosync.encode import cli as encode_cli
    from audiosync.encode import formats as encode_formats
    from audiosync.encode import fps as encode_fps
    from audiosync.encode import fpsconv_import as encode_fpsconv_import
    from audiosync.encode import probe as encode_probe
    from audiosync.encode import service as audio_service
    from audiosync.encode import settings as encode_settings
    from audiosync.encode import tools as encode_tools
except Exception as exc:  # noqa: BLE001
    sys.stderr.write(f"Failed to import audiosync package: {exc}\n")
    traceback.print_exc(file=sys.stderr)
    sys.exit(1)

_write_lock = threading.Lock()
_active_token: CancellationToken | None = None
_token_lock = threading.Lock()


def emit(payload: dict) -> None:
    """Write one event. Serialized so concurrent workers cannot interleave."""
    with _write_lock:
        try:
            sys.stdout.write(json.dumps(payload) + "\n")
            sys.stdout.flush()
        except (BrokenPipeError, ValueError):
            # Host went away; nothing useful left to do.
            pass


def emit_log(message: str) -> None:
    emit({"type": "log", "message": message})


def emit_error(message: str, fatal: bool = False) -> None:
    emit({"type": "error", "message": message, "fatal": fatal})


def _events() -> BatchEvents:
    return BatchEvents(
        on_log=emit_log,
        on_pair_start=lambda name: emit({"type": "fileStart", "file": name}),
        on_pair_progress=lambda name, percent: emit(
            {"type": "fileProgress", "file": name, "percent": percent}
        ),
        on_pair_done=lambda result: emit({"type": "result", **result.to_dict()}),
        on_progress=lambda done, total, current: emit(
            {"type": "progress", "processed": done, "total": total, "current": current}
        ),
    )


def _set_token(token: CancellationToken | None) -> None:
    global _active_token
    with _token_lock:
        _active_token = token


def handle_analyze(request: dict) -> None:
    """Run a full analysis batch described by the request."""
    if not has_ffmpeg():
        emit_error(
            "FFmpeg was not found. Install it and ensure it is on PATH, or bundle "
            "it in src-tauri/resources/ffmpeg.",
            fatal=True,
        )
        emit({"type": "done", "results": [], "summary": summarize([])})
        return

    mode = request.get("mode")
    options = BatchOptions(
        window_s=float(request.get("windowSeconds", 45.0)),
        window_count=int(request.get("windowCount", 6)),
        max_offset_ms=float(request.get("maxOffsetMs", 60000.0)),
        max_workers=int(request.get("maxWorkers", 3)),
        fast=bool(request.get("fast", False)),
        timeline=bool(request.get("timeline", True)),
        find_cuts=bool(request.get("findCuts", True)),
        find_speed=bool(request.get("findSpeed", True)),
        # On unless the app says otherwise, so every app that measures a pair
        # searches it as far: zero or false turns it off.
        wide_ms=float(request.get("wideSearchMs", WIDE_SEARCH_MS) or 0.0) or None,
    )

    # A pairing the user corrected by hand wins outright. Re-matching here
    # would silently undo their edit, which is worse than not offering the edit.
    explicit = request.get("pairs")
    if explicit:
        pairs = []
        for entry in explicit:
            video = entry.get("primaryPath")
            audio = entry.get("secondaryPath")
            if not video or not audio:
                continue
            # A pair whose file is missing is measured anyway: it comes back
            # with an error saying which file and why, on its own row, where
            # dropping it here left the app a pair with no result at all.
            pairs.append(
                MatchPair(
                    video,
                    audio,
                    entry.get("key") or os.path.basename(video),
                    entry.get("method") or "chosen by hand",
                    float(entry.get("score", 1.0) or 1.0),
                    primary_track=int(entry.get("primaryTrack", request.get("videoTrack", 0)) or 0),
                    secondary_track=int(entry.get("secondaryTrack", request.get("audioTrack", 0)) or 0),
                )
            )

        if not pairs:
            emit_error("None of the chosen pairs could be used.", fatal=True)
            emit({"type": "done", "results": [], "summary": summarize([])})
            return

        emit_log(f"Using {len(pairs)} pair(s) supplied by the app.")
        emit({
            "type": "pairs",
            "pairs": [pair.to_dict() for pair in pairs],
            "method": "supplied",
            "unmatchedPrimary": [],
            "unmatchedSecondary": [],
            "warning": None,
        })

    elif mode == "movie":
        audio_file = request.get("audioFile")
        if not audio_file or not os.path.isfile(audio_file):
            emit_error("Select an audio file for movie mode.", fatal=True)
            emit({"type": "done", "results": [], "summary": summarize([])})
            return

        video_files = request.get("videoFiles") or []
        if not video_files:
            folder = request.get("videoFolder")
            video_files = list_media(folder, "video") if folder else []
        video_files = [p for p in video_files if os.path.isfile(p)]

        if not video_files:
            emit_error("No video files found to analyse.", fatal=True)
            emit({"type": "done", "results": [], "summary": summarize([])})
            return

        pairs = pair_movie_mode(
            video_files,
            audio_file,
            primary_track=int(request.get("videoTrack", 0) or 0),
            secondary_track=int(request.get("audioTrack", 0) or 0),
        )
        emit(
            {
                "type": "pairs",
                "pairs": [pair.to_dict() for pair in pairs],
                "method": "movie mode",
                "unmatchedPrimary": [],
                "unmatchedSecondary": [],
                "warning": None,
            }
        )

    elif mode == "compare":
        # Every video against every audio: answers "which release was this dub
        # timed for?" rather than assuming the pairing is already known.
        video_files = [p for p in (request.get("videoFiles") or []) if os.path.isfile(p)]
        audio_files = [p for p in (request.get("audioFiles") or []) if os.path.isfile(p)]

        if not video_files or not audio_files:
            emit_error(
                "Compare mode needs at least one video and one audio file.", fatal=True
            )
            emit({"type": "done", "results": [], "summary": summarize([])})
            return

        if len(video_files) > MAX_COMPARE_INPUTS or len(audio_files) > MAX_COMPARE_INPUTS:
            emit_error(
                f"Compare mode allows up to {MAX_COMPARE_INPUTS} files per side; "
                f"got {len(video_files)} video and {len(audio_files)} audio. "
                "The work grows as the product of both sides.",
                fatal=True,
            )
            emit({"type": "done", "results": [], "summary": summarize([])})
            return

        pairs = pair_every_combination(
            video_files,
            audio_files,
            primary_track=int(request.get("videoTrack", 0) or 0),
            secondary_track=int(request.get("audioTrack", 0) or 0),
        )
        emit_log(
            f"Comparing {len(video_files)} video file(s) against "
            f"{len(audio_files)} audio file(s): {len(pairs)} combinations."
        )
        emit(
            {
                "type": "pairs",
                "pairs": [pair.to_dict() for pair in pairs],
                "method": "every combination",
                "unmatchedPrimary": [],
                "unmatchedSecondary": [],
                "warning": None,
            }
        )

    elif mode == "series":
        video_folder = request.get("videoFolder")
        audio_folder = request.get("audioFolder")
        if not video_folder or not audio_folder:
            emit_error("Select both a video folder and an audio folder.", fatal=True)
            emit({"type": "done", "results": [], "summary": summarize([])})
            return

        pattern = request.get("matchPattern") or None
        if pattern:
            valid, problem = validate_pattern(pattern)
            if not valid:
                emit_error(f"Match pattern rejected: {problem}", fatal=True)
                emit({"type": "done", "results": [], "summary": summarize([])})
                return

        report = match_folders(video_folder, audio_folder, pattern)
        video_track = int(request.get("videoTrack", 0) or 0)
        audio_track = int(request.get("audioTrack", 0) or 0)
        if video_track or audio_track:
            for pair in report.pairs:
                pair.primary_track = video_track
                pair.secondary_track = audio_track
        emit({"type": "pairs", **report.to_dict()})
        if report.warning:
            emit_log(report.warning)
        pairs = report.pairs
        if not pairs:
            emit_error(report.warning or "No file pairs could be matched.", fatal=True)
            emit({"type": "done", "results": [], "summary": summarize([])})
            return
    else:
        emit_error(f"Unknown mode: {mode}", fatal=True)
        emit({"type": "done", "results": [], "summary": summarize([])})
        return

    token = CancellationToken()
    _set_token(token)
    try:
        results = run_batch(pairs, options, token, _events())
    finally:
        _set_token(None)

    payload = [result.to_dict() for result in results]
    emit(
        {
            "type": "done",
            "results": payload,
            "summary": summarize(results),
            "cancelled": token.cancelled,
        }
    )


def handle_preview_pairs(request: dict) -> None:
    """Show what would be paired, without analysing anything."""
    mode = request.get("mode")
    if mode == "series":
        pattern = request.get("matchPattern") or None
        if pattern:
            valid, problem = validate_pattern(pattern)
            if not valid:
                emit({"type": "pairs", "pairs": [], "warning": problem, "method": "none"})
                return
        report = match_folders(
            request.get("videoFolder") or "",
            request.get("audioFolder") or "",
            pattern,
        )
        emit({"type": "pairs", **report.to_dict()})
        return

    if mode == "compare":
        videos = [p for p in (request.get("videoFiles") or []) if os.path.isfile(p)]
        audios = [p for p in (request.get("audioFiles") or []) if os.path.isfile(p)]
        pairs = pair_every_combination(videos, audios)
        over = len(videos) > MAX_COMPARE_INPUTS or len(audios) > MAX_COMPARE_INPUTS
        emit(
            {
                "type": "pairs",
                "pairs": [pair.to_dict() for pair in pairs],
                "method": "every combination",
                "unmatchedPrimary": [],
                "unmatchedSecondary": [],
                "warning": (
                    f"Up to {MAX_COMPARE_INPUTS} files per side are allowed."
                    if over
                    else None
                ),
            }
        )
        return

    if mode == "dubsync":
        # Each episode or movie against its own dub: episode numbers where the
        # names carry them, filename similarity otherwise. The movies scope
        # skips episode matching entirely, since a movie title never carries
        # one -- its pairing is similarity alone.
        videos = [p for p in (request.get("videoFiles") or []) if os.path.isfile(p)]
        dubs = [p for p in (request.get("audioFiles") or []) if os.path.isfile(p)]
        if not videos and request.get("videoFolder"):
            videos = list_media(request["videoFolder"], "video")
        if not dubs and request.get("audioFolder"):
            dubs = list_media(request["audioFolder"])
        # "auto" tries the episode matcher and keeps it only if it paired
        # every video by episode; otherwise the movie matcher decides. A
        # missing dubKind stays "series", as before.
        kind = request.get("dubKind")
        if kind == "movies":
            report = match_movies(videos, dubs)
        elif kind == "auto":
            report = match_auto(videos, dubs)
        else:
            report = match_lists(videos, dubs)
        emit({"type": "pairs", **report.to_dict()})
        return

    audio_file = request.get("audioFile") or ""
    video_files = request.get("videoFiles") or list_media(
        request.get("videoFolder") or "", "video"
    )
    pairs = pair_movie_mode(video_files, audio_file) if audio_file else []
    emit(
        {
            "type": "pairs",
            "pairs": [pair.to_dict() for pair in pairs],
            "method": "movie mode",
            "unmatchedPrimary": [] if audio_file else video_files,
            "unmatchedSecondary": [],
            "warning": None if audio_file else "No audio file selected.",
        }
    )


def handle_probe(request: dict) -> None:
    path = request.get("path")
    if not path:
        emit_error("No path supplied to probe.")
        return
    try:
        info = probe(path)
        emit(
            {
                "type": "probe",
                "path": path,
                "hasAudio": info.has_audio,
                "hasVideo": info.has_video,
                "duration": info.duration,
                "audioCodec": info.audio_codec,
                "sampleRate": info.sample_rate,
                "channels": info.channels,
                "fps": info.fps,
                "audioTracks": [t.to_dict() for t in info.audio_tracks],
            }
        )
    except MediaError as exc:
        emit({"type": "probe", "path": path, "error": str(exc)})


def handle_list_tracks(request: dict) -> None:
    """List the selectable audio streams of each requested file.

    A container often carries an original language, a dub and a commentary.
    Without this the UI cannot offer a choice and every comparison silently
    uses the first stream.
    """
    results = []
    for path in request.get("paths") or []:
        entry = {"path": path, "name": os.path.basename(path)}
        try:
            info = probe(path)
            entry["tracks"] = [t.to_dict() for t in info.audio_tracks]
            entry["fps"] = info.fps
            entry["duration"] = info.duration
        except MediaError as exc:
            entry["tracks"] = []
            entry["error"] = str(exc)
        results.append(entry)
    emit({"type": "tracks", "files": results})


def handle_preview(request: dict) -> None:
    """Render a short aligned excerpt so the user can check a result by ear.

    Written to a temp directory rather than beside the source: a preview is a
    throwaway, and cluttering the user's media folder with them is not.
    """
    video = request.get("videoPath")
    audio = request.get("audioPath")
    delay = request.get("delayMs")

    if not video or not audio or delay is None:
        emit_error("A preview needs a video, an audio track and a measured delay.")
        emit({"type": "previewDone", "path": None})
        return

    duration = float(request.get("durationSeconds", 12.0))
    position = request.get("positionSeconds")
    if position is None:
        try:
            position = choose_preview_position(probe(video).duration, duration)
        except MediaError:
            position = 0.0

    output = os.path.join(
        tempfile.gettempdir(),
        f"audiosync-preview-{abs(hash((video, audio, round(float(delay), 3))))}.mp4",
    )

    token = CancellationToken()
    _set_token(token)
    try:
        extract_preview(
            video,
            audio,
            float(delay),
            float(position),
            duration,
            output,
            token=token,
            audio_track=int(request.get("audioTrack", 0) or 0),
            drift_ms_per_s=request.get("driftMsPerS"),
        )
        emit({
            "type": "previewDone",
            "path": output,
            "positionSeconds": float(position),
            "durationSeconds": duration,
        })
    except (MediaError, OSError) as exc:
        emit_error(f"Could not render the preview: {exc}")
        emit({"type": "previewDone", "path": None})
    finally:
        _set_token(None)


def handle_apply(request: dict) -> None:
    """Write corrected files for the supplied set of measured results."""
    items = request.get("items") or []
    if not items:
        emit({"type": "applyDone", "written": [], "failed": []})
        return

    token = CancellationToken()
    _set_token(token)
    written, failed = [], []
    try:
        for index, item in enumerate(items):
            if token.cancelled:
                break
            video = item.get("videoPath")
            audio = item.get("audioPath")
            # Corrections apply from t=0, so use the start-referenced offset.
            # With drift, delayMs is the midpoint value and would over-shift.
            delay = item.get("delayAtStartMs")
            if delay is None:
                delay = item.get("delayMs")
            if not video or not audio or delay is None:
                failed.append({"video": video, "error": "Incomplete correction request"})
                continue

            plan = plan_correction(
                video, audio, float(delay),
                drift_ms_per_s=item.get("driftMsPerS"),
                output_dir=request.get("outputDir"),
                suffix=request.get("suffix", ".synced"),
            )
            emit(
                {
                    "type": "applyStart",
                    "file": os.path.basename(video),
                    "output": plan.output_path,
                    "description": plan.describe(),
                    "command": command_string(plan),
                }
            )
            try:
                output = apply_correction(
                    plan, token, overwrite=bool(request.get("overwrite")), log=emit_log
                )
                written.append(output)
                emit({"type": "applyProgress", "done": index + 1, "total": len(items),
                      "file": os.path.basename(video), "output": output})
            except (MediaError, OSError) as exc:
                failed.append({"video": os.path.basename(video), "error": str(exc)})
                emit_log(f"Failed to write {os.path.basename(video)}: {exc}")
    finally:
        _set_token(None)

    emit({"type": "applyDone", "written": written, "failed": failed,
          "cancelled": token.cancelled})


def _check_lines(verification, plan, output: str, token, progress, log) -> None:
    """The line check on the written track (see ``audiosync.linecheck``),
    added to the verification; a failure is said, never fatal."""
    stage = "checking the dub's lines against the original's"
    progress(0, stage)
    try:
        lines = line_check(plan, output, token=token, progress=lambda f: progress(int(100 * f), stage))
    except MediaError as exc:
        log(f"the line check could not run: {exc}")
        return
    verification.lines, verification.lines_text = lines.to_dict(), lines.describe()
    progress(100, stage)


def handle_dubsync(request: dict) -> None:
    """Lay a cut dub onto its video and write the result.

    Plans, renders, verifies and optionally muxes in one command, reporting
    each stage. A ``plan`` in the request skips the analysis and renders
    that plan, which is how an edited plan comes back from the app.
    """
    if not has_ffmpeg():
        emit_error("FFmpeg was not found.", fatal=True)
        emit({"type": "dubsyncDone", "error": "FFmpeg was not found"})
        return

    token = CancellationToken()
    _set_token(token)
    started = {"plan": None}

    def progress(percent: int, stage: str) -> None:
        emit({"type": "dubsyncProgress", "percent": percent, "stage": stage})

    try:
        envelopes: dict = {}
        if request.get("plan"):
            plan = DubSyncPlan.from_dict(request["plan"])
        else:
            video = request.get("videoPath")
            dub = request.get("dubPath")
            if not video or not dub or not os.path.isfile(video) or not os.path.isfile(dub):
                emit_error("A video and a dub are needed.", fatal=True)
                emit({"type": "dubsyncDone", "error": "A video and a dub are needed"})
                return
            plan = plan_dubsync(
                video, dub,
                video_track=int(request.get("videoTrack", 0) or 0),
                dub_track=int(request.get("dubTrack", 0) or 0),
                search_s=float(request.get("searchSeconds", 120.0) or 120.0),
                speed=request.get("speed"),
                dub_rate=request.get("dubRate"),
                fill_gain_db=request.get("fillGainDb"),
                keep_unmatched_dub=not bool(request.get("fillUnmatched")),
                token=token, progress=progress, log=emit_log, envelopes=envelopes,
                draft=lambda sketch: emit({"type": "dubsyncDraft", "plan": sketch.to_dict()}),
            )
            if not plan.error and request.get("fixVoices", True):
                plan.voice_pieces = check_voices(plan, token=token, progress=progress, log=emit_log)
        started["plan"] = plan
        emit({"type": "dubsyncPlan", "plan": plan.to_dict(), "description": plan.describe()})
        if plan.error:
            emit({"type": "dubsyncDone", "plan": plan.to_dict(), "error": plan.error})
            return
        if request.get("planOnly"):
            emit({"type": "dubsyncDone", "plan": plan.to_dict(), "output": None})
            return

        codec = resolve_codec(request.get("codec") or "same", plan, token)
        output = request.get("outputPath") or default_output_path(plan, codec, request.get("outputDir"))
        if os.path.exists(output) and not request.get("overwrite"):
            raise MediaError(f"Output already exists: {os.path.basename(output)}")
        options = RenderOptions(
            codec=codec,
            bitrate=request.get("bitrate"),
            sample_rate=request.get("sampleRate"),
            channels=request.get("channels"),
            xfade_s=float(request.get("xfadeMs", 10.0) or 10.0) / 1000.0,
            stretch=request.get("stretch") or "resample",
            fix_voices=bool(request.get("fixVoices", True)),
        )
        result = render_dub(plan, output, options, token=token, progress=progress, log=emit_log)
        for warning in result.warnings:
            emit_log(warning)

        verification = None
        if request.get("verify", True):
            stage = "checking the finished track"
            progress(0, stage)
            primary = envelopes.get("primary") or build_envelope(
                plan.video_path, plan.video_track, token,
                lambda f: progress(int(50 * f), stage), plan.video_duration_s,
            )
            finished = build_envelope(
                output, token=token,
                progress=lambda f: progress(50 + int(45 * f), stage),
                expected_duration_s=plan.video_duration_s,
            )
            verification = verify_output(primary, finished, plan, token)
            progress(100, stage)
            _check_lines(verification, plan, output, token, progress, emit_log)
            emit_log(verification.describe())

        muxed = None
        if request.get("mux"):
            progress(0, "muxing")
            muxed = mux_dub(
                plan, output, request.get("muxPath"),
                language=request.get("language"), title=request.get("title"),
                token=token, overwrite=bool(request.get("overwrite")), log=emit_log,
            )
        emit({
            "type": "dubsyncDone",
            "plan": plan.to_dict(),
            "output": result.to_dict(),
            "verification": verification.to_dict() if verification else None,
            "verificationText": verification.describe() if verification else None,
            "muxedPath": muxed,
            "cancelled": token.cancelled,
        })
    except Cancelled:
        emit({"type": "dubsyncDone", "plan": started["plan"].to_dict() if started["plan"] else None,
              "cancelled": True})
    except (MediaError, OSError) as exc:
        emit_error(str(exc))
        emit({"type": "dubsyncDone", "plan": started["plan"].to_dict() if started["plan"] else None,
              "error": str(exc)})
    finally:
        _set_token(None)


def _run_dub_job(index: int, job: dict, options: dict, token: CancellationToken) -> dict:
    """One pair of the batch: plan, render, verify, optionally mux.

    Runs on its own pool thread; every event carries the job index so the
    app can route it to the right queue row.
    """
    video = job.get("videoPath")
    dub = job.get("dubPath")

    def progress(percent: int, stage: str) -> None:
        emit({"type": "dubsyncJobProgress", "job": index, "percent": percent, "stage": stage})

    def log(message: str) -> None:
        emit({"type": "dubsyncJobLog", "job": index, "message": message})

    def outcome(**extra) -> dict:
        payload = {"job": index}
        payload.update(extra)
        return payload

    emit({
        "type": "dubsyncJobStart", "job": index,
        "name": os.path.basename(video), "dub": os.path.basename(dub),
    })
    if token.cancelled:
        return outcome(cancelled=True)

    envelopes: dict = {}
    try:
        plan = plan_dubsync(
            video, dub,
            video_track=int(job.get("videoTrack", 0) or 0),
            dub_track=int(job.get("dubTrack", 0) or 0),
            search_s=float(options.get("searchSeconds", 120.0) or 120.0),
            speed=options.get("speed"),
            dub_rate=options.get("dubRate"),
            fill_gain_db=options.get("fillGainDb"),
            keep_unmatched_dub=not bool(options.get("fillUnmatched")),
            token=token, progress=progress, log=log, envelopes=envelopes,
            draft=lambda sketch: emit({"type": "dubsyncJobDraft", "job": index, "plan": sketch.to_dict()}),
        )
        if not plan.error and options.get("fixVoices", True):
            # one job at a time holds the voice tools (see VoiceWorker); the
            # others wait here with their plans made
            plan.voice_pieces = check_voices(plan, token=token, progress=progress, log=log)
    except Cancelled:
        return outcome(cancelled=True)
    except (MediaError, OSError) as exc:
        return outcome(error=str(exc))

    emit({"type": "dubsyncJobPlan", "job": index, "plan": plan.to_dict(),
          "description": plan.describe()})
    if plan.error:
        return outcome(plan=plan.to_dict(), error=plan.error)
    if options.get("planOnly"):
        return outcome(plan=plan.to_dict())

    try:
        codec = resolve_codec(options.get("codec") or "same", plan, token)
        output = job.get("outputPath") or default_output_path(
            plan, codec, options.get("outputDir"))
        if os.path.exists(output) and not options.get("overwrite"):
            raise MediaError(f"Output already exists: {os.path.basename(output)}")
        render_options = RenderOptions(
            codec=codec,
            bitrate=options.get("bitrate"),
            sample_rate=options.get("sampleRate"),
            channels=options.get("channels"),
            xfade_s=float(options.get("xfadeMs", 10.0) or 10.0) / 1000.0,
            stretch=options.get("stretch") or "resample",
            fix_voices=bool(options.get("fixVoices", True)),
        )
        result = render_dub(plan, output, render_options, token=token,
                            progress=progress, log=log)
        for warning in result.warnings:
            log(warning)

        verification = None
        if options.get("verify", True):
            stage = "checking the finished track"
            progress(0, stage)
            primary = envelopes.get("primary") or build_envelope(
                plan.video_path, plan.video_track, token,
                lambda f: progress(int(50 * f), stage), plan.video_duration_s,
            )
            finished = build_envelope(
                output, token=token,
                progress=lambda f: progress(50 + int(45 * f), stage),
                expected_duration_s=plan.video_duration_s,
            )
            verification = verify_output(primary, finished, plan, token)
            progress(100, stage)
            _check_lines(verification, plan, output, token, progress, log)
            log(verification.describe())

        muxed = None
        if options.get("mux"):
            progress(0, "muxing")
            muxed = mux_dub(
                plan, output, job.get("muxPath"),
                language=options.get("language"), title=options.get("title"),
                token=token, overwrite=bool(options.get("overwrite")), log=log,
            )
        return outcome(
            plan=plan.to_dict(),
            output=result.to_dict(),
            verification=verification.to_dict() if verification else None,
            verificationText=verification.describe() if verification else None,
            muxedPath=muxed,
        )
    except Cancelled:
        return outcome(plan=plan.to_dict(), cancelled=True)
    except (MediaError, OSError) as exc:
        return outcome(plan=plan.to_dict(), error=str(exc))


def handle_dubsync_batch(request: dict) -> None:
    """Sync a queue of pairs in parallel: a season of episodes, or several
    movies at once. Each pair runs the full dub sync (plan, write, check,
    optional mux) on its own thread; the app routes events by job index."""
    if not has_ffmpeg():
        emit_error("FFmpeg was not found.", fatal=True)
        emit({"type": "dubsyncBatchDone", "outcomes": [], "error": "FFmpeg was not found"})
        return

    jobs = [j for j in (request.get("jobs") or []) if j.get("videoPath") and j.get("dubPath")]
    if not jobs:
        emit_error("No pairs to sync.", fatal=True)
        emit({"type": "dubsyncBatchDone", "outcomes": [], "error": "No pairs to sync"})
        return

    token = CancellationToken()
    _set_token(token)
    max_workers = int(request.get("maxWorkers", 3) or 3)
    max_workers = max(1, min(max_workers, 8, len(jobs)))
    outcomes: dict = {}
    try:
        with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="dubsync") as pool:
            futures = {
                pool.submit(_run_dub_job, index, job, request, token): index
                for index, job in enumerate(jobs)
            }
            for future in as_completed(futures):
                index = futures[future]
                try:
                    outcomes[index] = future.result()
                except Exception as exc:  # noqa: BLE001 - one job must not sink the batch
                    outcomes[index] = {"job": index, "error": f"{type(exc).__name__}: {exc}"}
                    emit_log(f"Job {index + 1} failed: {exc}")
                emit({"type": "dubsyncJobDone", **outcomes[index]})
    finally:
        _set_token(None)

    ordered = [outcomes.get(i) or {"job": i, "error": "No outcome was produced"} for i in range(len(jobs))]
    emit({"type": "dubsyncBatchDone", "outcomes": ordered, "cancelled": token.cancelled})


def _waveform_progress(path: str, track: int, request_id) -> Callable[[float], None]:
    """Progress of a first read of a file, once per whole percent."""
    last = [-1]

    def report(fraction: float) -> None:
        percent = int(100 * max(0.0, min(1.0, fraction)))
        if percent != last[0]:
            last[0] = percent
            emit({"type": "waveformProgress", "path": path, "track": track,
                  "requestId": request_id, "percent": percent})

    return report


def handle_waveform_build(request: dict) -> None:
    """Read a track's waveform into the cache, so the views that follow are
    immediate. Reports progress; the app asks for this as soon as a pair
    is on screen."""
    path = request.get("path")
    track = int(request.get("track", 0) or 0)
    request_id = request.get("requestId")
    if not path or not os.path.isfile(path):
        emit_error("The file to draw was not found.")
        emit({"type": "waveformReady", "path": path, "track": track, "requestId": request_id,
              "error": "file not found"})
        return
    token = CancellationToken()
    _set_token(token)
    try:
        wave = waveform_load(path, track, token, _waveform_progress(path, track, request_id))
        emit({"type": "waveformReady", "path": path, "track": track, "requestId": request_id,
              "durationS": wave.duration_s, "channels": wave.channels, "sampleRate": wave.sample_rate})
    except Cancelled:
        emit({"type": "waveformReady", "path": path, "track": track, "requestId": request_id, "cancelled": True})
    except (MediaError, OSError) as exc:
        emit_error(f"Could not read the waveform: {exc}")
        emit({"type": "waveformReady", "path": path, "track": track, "requestId": request_id, "error": str(exc)})
    finally:
        _set_token(None)


def handle_waveform_peaks(request: dict) -> None:
    """Waveform peaks of one track over a span, for the dub sync view: per
    channel, the lowest and highest sample and the RMS in each bucket.

    ``startS``/``endS`` are on the timeline the plan uses for the file: the
    video's own clock, on which a dub played at ``speed`` is stretched. A
    file not read yet is read first, with progress.
    """
    path = request.get("path")
    track = int(request.get("track", 0) or 0)
    request_id = request.get("requestId")
    if not path or not os.path.isfile(path):
        emit_error("The file to draw was not found.")
        emit({"type": "waveformPeaks", "path": path, "requestId": request_id, "error": "file not found"})
        return
    token = CancellationToken()
    _set_token(token)
    try:
        progress = None if waveform_loaded(path, track) else _waveform_progress(path, track, request_id)
        result = waveform_peaks(
            path, track,
            float(request.get("startS", 0.0) or 0.0), float(request.get("endS", 0.0) or 0.0),
            int(request.get("buckets", 1000) or 1000), float(request.get("speed", 1.0) or 1.0),
            token, progress,
        )
        result.update({"type": "waveformPeaks", "path": path, "track": track, "requestId": request_id})
        emit(result)
    except Cancelled:
        emit({"type": "waveformPeaks", "path": path, "requestId": request_id, "cancelled": True})
    except (MediaError, OSError) as exc:
        emit_error(f"Could not read the waveform: {exc}")
        emit({"type": "waveformPeaks", "path": path, "requestId": request_id, "error": str(exc)})
    finally:
        _set_token(None)


# The picture cuts of the videos the editor has shown, newest last: each
# keeps the spans it has decoded, so panning back is free. Keyed by path
# and mtime, so a file written over is read again.
_SHOT_CUTS: "dict[tuple[str, float], PictureCuts]" = {}
_SHOT_CUTS_KEEP = 4
# The most picture one request decodes: about 30 s to a minute of work.
SHOT_CUTS_MAX_SPAN_S = 600.0


def _picture_cuts(path: str) -> PictureCuts:
    key = (path, os.path.getmtime(path))
    cuts = _SHOT_CUTS.pop(key, None)
    if cuts is None:
        # No budget of its own: the editor asks for bounded spans, one at
        # a time, and only for what is on screen.
        cuts = PictureCuts(path, log=emit_log, budget_s=float("inf"))
    _SHOT_CUTS[key] = cuts
    while len(_SHOT_CUTS) > _SHOT_CUTS_KEEP:
        _SHOT_CUTS.pop(next(iter(_SHOT_CUTS)))
    return cuts


def handle_shot_cuts(request: dict) -> None:
    """The video's shot changes across a span, for the cut editor's ruler.

    ``startS``/``endS`` are on the video file's clock, the plan's. The
    span is clamped to SHOT_CUTS_MAX_SPAN_S from its start and the reply
    carries the span actually read; ``cuts`` is null when the picture
    cannot be read (no video stream, a decode that failed).
    """
    path = request.get("path")
    request_id = request.get("requestId")
    if not path or not os.path.isfile(path):
        emit({"type": "shotCuts", "path": path, "requestId": request_id, "error": "file not found"})
        return
    reply = {"type": "shotCuts", "path": path, "requestId": request_id}
    try:
        lo = max(0.0, float(request.get("startS", 0.0) or 0.0))
        hi = min(float(request.get("endS", 0.0) or 0.0), lo + SHOT_CUTS_MAX_SPAN_S)
        reply.update({"startS": lo, "endS": max(lo, hi)})
        cuts = _picture_cuts(path)
        found = cuts.within(lo, hi) if hi > lo else []
        emit({**reply, "cuts": found, "frameS": cuts.frame_s})
    except Exception as exc:  # noqa: BLE001 - the host waits for this reply
        emit({**reply, "error": f"{type(exc).__name__}: {exc}"})


def handle_dubsync_preview(request: dict) -> None:
    """Render a span of a plan -- as edited in the app -- to play back.

    ``what`` chooses the piece (see ``dubrender.excerpt``): ``both`` (the
    default; also ``video: false`` for ``audio``) for an outside player,
    ``picture`` / ``audio`` / ``original`` for the app's own player, which
    draws the picture from one file and plays the sound from another. The
    reply carries the span actually cut: a cut with a picture starts on a
    frame, and the sound for the same window must be asked for from that
    start.
    """
    if not request.get("plan"):
        emit_error("A preview needs a plan.")
        emit({"type": "dubsyncPreviewDone", "path": None})
        return
    token = CancellationToken()
    _set_token(token)
    try:
        plan = DubSyncPlan.from_dict(request["plan"])
        lo = float(request.get("startS", 0.0) or 0.0)
        hi = float(request.get("endS", lo + 12.0) or (lo + 12.0))
        what = request.get("what") or ("both" if request.get("video", True) else "audio")
        if what not in EXCERPT_KINDS:
            raise MediaError(f"Unknown excerpt {what!r}")
        key = abs(hash((plan.video_path, plan.dub_path, round(lo, 3), round(hi, 3), what, json.dumps(request["plan"], sort_keys=True))))
        ext = "mp4" if what in ("both", "picture") else "wav"
        output = os.path.join(tempfile.gettempdir(), f"audiosync-dub-preview-{key}.{ext}")
        path, start, end = excerpt(plan, lo, hi, output, what, token=token, log=emit_log)
        emit({"type": "dubsyncPreviewDone", "path": path, "what": what, "startS": start, "endS": end})
    except Cancelled:
        emit({"type": "dubsyncPreviewDone", "path": None, "cancelled": True})
    except (MediaError, OSError) as exc:
        emit_error(f"Could not render the preview: {exc}")
        emit({"type": "dubsyncPreviewDone", "path": None, "error": str(exc)})
    finally:
        _set_token(None)


def handle_voice_tools(request: dict) -> None:
    """Status, install or removal of the voice tools (see ``voicetools``).

    ``action``: ``status`` (default), ``install`` or ``remove``. Install
    reports ``voiceToolsProgress`` and can be stopped with ``cancel``; every
    action ends with one ``voiceTools`` event carrying the status."""
    action = request.get("action") or "status"
    token = CancellationToken()
    error = None
    if action == "install":
        _set_token(token)
    try:
        if action == "install":
            voicetools.install(
                progress=lambda percent, stage: emit(
                    {"type": "voiceToolsProgress", "percent": percent, "stage": stage}),
                log=emit_log, token=token,
            )
        elif action == "remove":
            voicetools.remove()
    except Cancelled:
        error = "cancelled"
    except (MediaError, OSError) as exc:
        error = str(exc)
        emit_error(f"Voice tools: {exc}")
    finally:
        if action == "install":
            _set_token(None)
    state = voicetools.status()
    state["sizeBytes"] = voicetools.size_bytes() if state.get("installed") else 0
    emit({"type": "voiceTools", "action": action, "status": state, "error": error})


# ------------------------------------------------------------------ subsync
#
# Every Subsync command answers with exactly one terminal event, even when
# something unexpected breaks: the host waits for that event, and a handler
# that died silently would leave the app spinning until its timeout.


def _terminal_on_error(terminal: str, **extra):
    def wrap(handler):
        def run(request: dict) -> None:
            try:
                handler(request)
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc(file=sys.stderr)
                emit({"type": terminal, **extra, "error": f"{type(exc).__name__}: {exc}"})
        return run
    return wrap


@_terminal_on_error("subsBatchDone", outcomes=[])
def handle_subs_batch(request: dict) -> None:
    if not has_ffmpeg():
        emit_error("FFmpeg was not found.", fatal=True)
        emit({"type": "subsBatchDone", "outcomes": [], "error": "FFmpeg was not found"})
        return
    token = CancellationToken()
    _set_token(token)
    try:
        subs_service.run_batch(request, emit, token)
    finally:
        _set_token(None)


@_terminal_on_error("subsProbeResult", files=[])
def handle_subs_probe(request: dict) -> None:
    emit({"type": "subsProbeResult", "files": subs_service.probe(list(request.get("paths") or []))})


@_terminal_on_error("subsCapsResult", caps=None)
def handle_subs_caps(request: dict) -> None:
    emit({"type": "subsCapsResult", "caps": subs_service.capabilities(request.get("secrets") or {})})


@_terminal_on_error("subsLoadResult", preview=None)
def handle_subs_load(request: dict) -> None:
    result = subs_service.load(request.get("ref") or {}, int(request.get("limit") or 5000))
    emit({"type": "subsLoadResult", **result})


@_terminal_on_error("subsSaveResult", path=None)
def handle_subs_save(request: dict) -> None:
    path = subs_service.save(
        request["path"], request.get("format"), list(request.get("cues") or []), request.get("language")
    )
    emit({"type": "subsSaveResult", "path": path})


@_terminal_on_error("packDone", ok=False, pack=None)
def handle_pack_install(request: dict) -> None:
    token = CancellationToken()
    _set_token(token)
    try:
        subs_service.pack_install(str(request.get("pack") or ""), request.get("model"), emit, token)
    finally:
        _set_token(None)


@_terminal_on_error("packDone", ok=False, pack=None)
def handle_pack_remove(request: dict) -> None:
    subs_service.pack_remove(str(request.get("pack") or ""), emit, model=request.get("model"))


# ------------------------------------------------------------------ encode
# The Encode and FPSConv pages (Windows only, see ENCODE.md). Quick lookups
# run here like any command; the audio queue runs in a second engine process
# (the EncodeBridge) whose audioQueue session stays open while the app runs,
# so a 40-minute encode never holds up the other pages.

AUDIO_HEARTBEAT_S = 60.0
_audio_queue: "audio_service.AudioQueue | None" = None
_audio_lock = threading.Lock()
_audio_closing = threading.Event()


def _encode_handler(terminal: str, **extra):
    """Refuse off Windows, and always answer with ``terminal`` (see _terminal_on_error)."""
    def wrap(handler):
        def run(request: dict) -> None:
            try:
                require_windows()
                handler(request)
            except WindowsOnly as exc:
                emit({"type": terminal, **extra, "error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc(file=sys.stderr)
                emit({"type": terminal, **extra, "error": f"{type(exc).__name__}: {exc}"})
        return run
    return wrap


@_encode_handler("audioProbeResult", rows=[])
def handle_audio_probe(request: dict) -> None:
    paths = [str(p) for p in request.get("paths") or []]
    t = encode_tools.Tools.resolve(request.get("tools"))
    atmos_for = encode_atmos.batch_reader(paths, t.mediainfo, t.pack_python)
    emit({"type": "audioProbeResult", "rows": [encode_probe.probe_row(t.ffprobe, p, atmos_for) for p in paths]})


@_encode_handler("audioReferenceResult", reference=None)
def handle_audio_reference(request: dict) -> None:
    path = str(request.get("path") or "")
    if not os.path.isfile(path):
        emit({"type": "audioReferenceResult", "reference": None, "error": "file not found"})
        return
    t = encode_tools.Tools.resolve(request.get("tools"))
    try:
        reference = encode_probe.probe_video(t.ffprobe, path)
    except Exception as exc:  # noqa: BLE001 - FPSConv's wording for an unreadable video
        emit({"type": "audioReferenceResult", "reference": None,
              "error": f"cannot read {os.path.basename(path)}: {exc}"})
        return
    emit({"type": "audioReferenceResult", "reference": reference})


@_encode_handler("audioSuggestResult", suggestions=[])
def handle_audio_suggest(request: dict) -> None:
    ref = request.get("reference") or {}
    suggestions = [
        encode_fps.suggest_conversion(item.get("fps"), float(item.get("duration_s") or 0),
                                      ref.get("fps"), float(ref.get("duration_s") or 0))
        for item in request.get("items") or []
    ]
    emit({"type": "audioSuggestResult", "suggestions": suggestions})


@_encode_handler("encodeResolveResult", plans=[])
def handle_encode_resolve(request: dict) -> None:
    encode = request.get("encode") or {}
    error = audio_service.check_spec({"path": __file__, "out_dir": "-", "task": "encode", "encode": encode})
    if error:
        emit({"type": "encodeResolveResult", "plans": [], "error": error})
        return
    plans = []
    for st in request.get("streams") or []:
        enc = encode_formats.resolve_encode(
            encode.get("target") or "ddp", int(encode.get("channels") or 0), bool(encode.get("atmos", True)),
            int(encode.get("bitrate") or 0), int(st.get("channels") or 2), st.get("atmos"), st.get("codec") or "",
            encode.get("atmos71") or "flat")
        plans.append(enc.to_dict())
    emit({"type": "encodeResolveResult", "plans": plans})


@_encode_handler("encodeDoctorResult", doctor=None)
def handle_encode_doctor(request: dict) -> None:
    emit({"type": "encodeDoctorResult", "doctor": encode_tools.doctor(request.get("tools"))})


@_encode_handler("encodeSetDeeResult", config=None, doctor=None)
def handle_encode_set_dee(request: dict) -> None:
    dee = str(request.get("dee_path") or "").strip()
    if not dee:
        emit({"type": "encodeSetDeeResult", "config": None, "doctor": None, "error": "give the path to dee.exe"})
        return
    if not encode_tools.resolved(dee):
        emit({"type": "encodeSetDeeResult", "config": None, "doctor": None, "error": f"not found: {dee}"})
        return
    t = encode_tools.Tools.resolve(request.get("tools"))
    config = encode_tools.write_deew_config(dee, t.ffmpeg, t.ffprobe)
    encode_settings.save_settings({"dee_path": dee})
    emit({"type": "encodeSetDeeResult", "config": str(config), "doctor": encode_tools.doctor(request.get("tools"))})


@_encode_handler("mediainfoReportResult", report="")
def handle_mediainfo_report(request: dict) -> None:
    path = str(request.get("path") or "")
    found, why = encode_atmos.find_output(path, str(request.get("folder") or ""), str(request.get("stem") or ""))
    if not found:
        emit({"type": "mediainfoReportResult", "path": path, "report": "", "resolved": False, "error": why})
        return
    t = encode_tools.Tools.resolve(request.get("tools"))
    report = encode_atmos.mediainfo_report(found, t.mediainfo)
    if not report:
        data = encode_atmos.worker_json([found], t.pack_python).get(found)
        report = encode_atmos.report_from_json(data) if data else ""
    emit({"type": "mediainfoReportResult", "path": found, "name": os.path.basename(found), "report": report,
          "resolved": found != path,
          "error": "" if report else f"mediainfo could not read {found} (install the Dolby tools pack or set "
                                     "the MediaInfo path in Preferences → Encode)"})


def _settings_result() -> None:
    emit({"type": "encodeSettingsResult", "settings": encode_settings.load_settings(),
          "defaults": encode_settings.DEFAULTS, "dirDefaults": encode_settings.dir_defaults()})


@_encode_handler("encodeSettingsResult", settings=None)
def handle_encode_settings_load(request: dict) -> None:
    _settings_result()


@_encode_handler("encodeSettingsResult", settings=None)
def handle_encode_settings_save(request: dict) -> None:
    partial = request.get("partial") or {}
    encode_settings.save_settings(partial)
    if "dirs" in partial:
        encode_tools.ensure_deew_config()      # deew's temp path follows the Temp folder
    _settings_result()


@_encode_handler("fpsconvImportResult", found=False, settings={})
def handle_fpsconv_import(request: dict) -> None:
    """``apply: false`` only looks (for the one-time offer); ``apply: true`` saves it."""
    if request.get("apply"):
        t = encode_tools.Tools.resolve()
        result = encode_fpsconv_import.apply(t.ffmpeg, t.ffprobe)
    else:
        result = encode_fpsconv_import.find()
    emit({"type": "fpsconvImportResult", **result, "applied": bool(request.get("apply"))})


@_encode_handler("audioHistoryResult", jobs=[])
def handle_audio_history_load(request: dict) -> None:
    emit({"type": "audioHistoryResult", "jobs": encode_settings.load_history()})


@_encode_handler("audioHistoryResult", jobs=[])
def handle_audio_history_remove(request: dict) -> None:
    emit({"type": "audioHistoryResult", "jobs": audio_service.history_remove(str(request.get("jobId") or ""))})


@_encode_handler("audioHistoryResult", jobs=[])
def handle_audio_history_clear(request: dict) -> None:
    emit({"type": "audioHistoryResult", "jobs": audio_service.history_clear()})


def _audio() -> "audio_service.AudioQueue":
    """The one queue of this engine process, created by whichever command arrives first."""
    global _audio_queue
    with _audio_lock:
        if _audio_queue is None:
            _audio_queue = audio_service.AudioQueue(emit)
        return _audio_queue


@_encode_handler("audioQueueDone")
def handle_audio_queue(request: dict) -> None:
    """The queue session: open from the first Start until the app exits.

    It never ends on its own, so jobs added later always join a live queue
    instead of racing a batch that is just finishing. The heartbeat keeps the
    host's 30-minute event timeout from firing through long idle stretches
    and silent DEE phases. Shutdown lets queued and running jobs finish.
    """
    q = _audio()
    q.set_tools(request.get("tools"))
    if request.get("workers") is not None:
        q.set_workers(request["workers"])
    if request.get("jobs"):
        emit({"type": "audioEnqueueAck", **q.add(list(request["jobs"]), start=False)})
    q.start()
    last = time.monotonic()
    while True:
        if _audio_closing.is_set():
            if q.wait_idle(1.0):
                break
        else:
            _audio_closing.wait(1.0)
        if time.monotonic() - last >= AUDIO_HEARTBEAT_S:
            emit({"type": "audioHeartbeat", "busy": q.busy()})
            last = time.monotonic()
    emit({"type": "audioQueueDone"})


def _audio_immediate(ack: str, run: Callable[[dict], dict]) -> Callable[[dict], None]:
    """A command for the running queue, answered at once from the reading thread."""
    def handle(request: dict) -> None:
        try:
            require_windows()
            emit({"type": ack, **run(request)})
            _audio().start()
        except WindowsOnly as exc:
            emit({"type": ack, "error": str(exc)})
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc(file=sys.stderr)
            emit({"type": ack, "error": f"{type(exc).__name__}: {exc}"})
    return handle


AUDIO_IMMEDIATE = {
    "audioEnqueue": _audio_immediate("audioEnqueueAck",
                                     lambda r: _audio().add(list(r.get("jobs") or []), start=False)),
    "audioCancelJob": _audio_immediate("audioCancelJobAck",
                                       lambda r: {"jobId": r.get("jobId"), "ok": _audio().cancel(str(r.get("jobId") or ""))}),
    "audioCancelAll": _audio_immediate("audioCancelAllAck", lambda r: {"cancelled": _audio().cancel_all()}),
    "audioSetWorkers": _audio_immediate("audioSetWorkersAck", lambda r: {"workers": _audio().set_workers(r.get("n"))}),
}


def handle_cancel(request: dict) -> None:
    with _token_lock:
        token = _active_token
    if token:
        token.cancel()
        emit_log("Cancellation requested.")
    if request.get("command") == "cancel":
        emit({"type": "cancelAck"})


HANDLERS = {
    "analyze": handle_analyze,
    "previewPairs": handle_preview_pairs,
    "probe": handle_probe,
    "listTracks": handle_list_tracks,
    "preview": handle_preview,
    "apply": handle_apply,
    "dubsync": handle_dubsync,
    "dubsyncBatch": handle_dubsync_batch,
    "waveformPeaks": handle_waveform_peaks,
    "waveformBuild": handle_waveform_build,
    "dubsyncPreview": handle_dubsync_preview,
    "shotCuts": handle_shot_cuts,
    "voiceTools": handle_voice_tools,
    "subsBatch": handle_subs_batch,
    "subsProbe": handle_subs_probe,
    "subsCaps": handle_subs_caps,
    "subsLoad": handle_subs_load,
    "subsSave": handle_subs_save,
    "packInstall": handle_pack_install,
    "packRemove": handle_pack_remove,
    "audioProbe": handle_audio_probe,
    "audioReference": handle_audio_reference,
    "audioSuggest": handle_audio_suggest,
    "encodeResolve": handle_encode_resolve,
    "encodeDoctor": handle_encode_doctor,
    "encodeSetDee": handle_encode_set_dee,
    "mediainfoReport": handle_mediainfo_report,
    "fpsconvImport": handle_fpsconv_import,
    "encodeSettingsLoad": handle_encode_settings_load,
    "encodeSettingsSave": handle_encode_settings_save,
    "audioHistoryLoad": handle_audio_history_load,
    "audioHistoryRemove": handle_audio_history_remove,
    "audioHistoryClear": handle_audio_history_clear,
    "audioQueue": handle_audio_queue,
    **AUDIO_IMMEDIATE,
    "cancel": handle_cancel,
    "ping": lambda _r: emit({"type": "pong"}),
}


def dispatch(request: dict) -> None:
    command = request.get("command") or ("analyze" if request.get("mode") else None)
    handler = HANDLERS.get(command or "")
    if handler is None:
        emit_error(f"Unknown command: {command}")
        return
    try:
        handler(request)
    except Exception as exc:  # noqa: BLE001 - never let one command kill the bridge
        emit_error(f"{type(exc).__name__}: {exc}", fatal=False)
        traceback.print_exc(file=sys.stderr)


def _serve(requests: "queue.Queue[dict | None]") -> None:
    """Run commands one at a time, in the order they arrived."""
    while True:
        request = requests.get()
        if request is None:
            return
        dispatch(request)


def main() -> int:
    # The same exe is the command line: `audiosync-cli convert ...` and the
    # rest of FPSConv's subcommands. The app always starts it with no
    # arguments, so it never takes this path.
    if encode_cli.is_cli(sys.argv[1:]):
        return encode_cli.main(sys.argv[1:])

    emit({"type": "ready", "ffmpeg": has_ffmpeg()})

    # Commands run on a worker thread so this loop is always reading. It
    # used to run them here, which meant a ``cancel`` written during a run
    # sat unread in the pipe until the run it was meant to stop had
    # finished on its own -- the Stop button did nothing, on every command,
    # for as long as the work took. Everything but cancel and shutdown is
    # queued, so commands still execute one at a time in order.
    requests: "queue.Queue[dict | None]" = queue.Queue()
    worker = threading.Thread(target=_serve, args=(requests,), daemon=True, name="commands")
    worker.start()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except json.JSONDecodeError as exc:
            emit_error(f"Invalid JSON request: {exc}")
            continue

        if request.get("command") == "shutdown":
            break

        # Handled here, on the reading thread, so it reaches the run in
        # flight rather than queueing behind it.
        if request.get("command") == "cancel":
            handle_cancel(request)
            continue

        # The same for commands aimed at the audio queue, whose session holds
        # the command thread for as long as the app runs.
        if request.get("command") in AUDIO_IMMEDIATE:
            dispatch(request)
            continue

        requests.put(request)

    # Shutdown means "no more commands", not "stop": whatever was sent
    # before it still runs to completion, as it did when commands ran on
    # this thread and the shutdown line was only read afterwards. A caller
    # that pipes a request and a shutdown together -- the CI smoke test, a
    # shell script -- relies on that. To abort instead, send cancel first;
    # the host kills the process outright when its window closes.
    _audio_closing.set()
    requests.put(None)
    worker.join()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
