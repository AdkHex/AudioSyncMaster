"""A whole track decoded once, kept as samples on the file's own clock.

Everything in ``audiosync.align`` works from this: each file decoded as a
count of samples from the top, so sample ``i`` is the file's time ``i / SR``
for every codec and container (see ``media.stream_audio``), and every later
measurement -- a wide search, a 50 ms look at a cut -- reads memory instead
of starting FFmpeg again.

A film is read in pieces, side by side: one FFmpeg decoding two hours of
5.1 is ten seconds on one core while the rest of the machine waits. The
first piece is the decode from the top; each later one starts at an exact
seek, runs on past its end, and is kept only if that overrun is, sample for
sample, what the next piece starts with (see ``_in_pieces``). So the pieces
are the one decode or they are not used: a file whose timestamps jump, or
whose codec a seek cannot place to the sample, is read from the top in one
go as it always was.

Two signals are kept per track, as 16-bit samples on disk and mapped into
memory, so a two-hour film costs the page cache and not the process:

``mid``   (L + R) / 2 of FFmpeg's stereo downmix: the whole mix.
``side``  (L - R) / 2: the mix with everything panned dead centre cancelled.
          A dub replaces the dialogue and keeps the music and effects, and
          the dialogue sits in the centre, so this is the part of a dub that
          is the same recording as the original. Absent for a mono or
          dual-mono track, where nothing is left of it.
"""

from __future__ import annotations

import atexit
import gc
import os
import tempfile
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np

import threading
from concurrent.futures import ThreadPoolExecutor

from ..media import CancellationToken, MediaError, audio_lead_s, can_stream_span, is_dts, probe, stream_audio

SR = 16000
"""Samples per second of everything this package measures on."""

SIDE_MIN_SHARE = 0.02
"""The stereo difference must carry at least this share of the mix's RMS to
count as a signal; below it the track is mono in all but name."""

_SCALE = 32767.0

PIECE_S = 600.0
"""How much of a film one FFmpeg decodes."""
PIECED_FROM_S = 1500.0
"""A track shorter than this is read in one go: an episode takes a second."""
RUN_IN_S = 0.5
"""A piece is decoded from this far before its start, and that much thrown
away: the resampler starts with nothing behind it."""
SEAM_S = 1.0
"""...and this far past its end, to be compared with the next piece."""
SEAM_REACH = 48
"""The join is looked for this many samples either way: it must be at none."""
SEAM_MIN_R = 0.9
"""...and the two must be this alike there. One decode read twice is alike
to the last bit; half a sample apart, which a track starting between two
samples leaves between the first piece and the rest, is still above this."""
SEAM_SILENT_RMS = 2.0
"""Under this, in 16-bit steps, there is nothing at a join to compare."""
END_SLACK_S = 60.0
"""Room left past the length the file reports, which is only a container's
word for it."""
PIECES_AT_ONCE = max(2, min(8, os.cpu_count() or 2))
"""FFmpegs decoding pieces at once, across every track being read."""

_pool: Optional[ThreadPoolExecutor] = None
_pool_lock = threading.Lock()


def _pieces_pool() -> ThreadPoolExecutor:
    global _pool
    with _pool_lock:
        if _pool is None:
            _pool = ThreadPoolExecutor(max_workers=PIECES_AT_ONCE, thread_name_prefix="audiosync-piece")
        return _pool


class _NotInPieces(Exception):
    """The pieces are not the one decode; read the track from the top."""

_LEFT: List[str] = []
"""Sample files that could not be deleted when their track was closed."""


def _remove_left() -> None:
    for path in _LEFT:
        try:
            os.remove(path)
        except OSError:
            pass


atexit.register(_remove_left)


@dataclass
class Pcm:
    """One decoded track."""

    path: str
    track: int
    mid: np.ndarray
    side: Optional[np.ndarray]
    issues: List[str] = field(default_factory=list)
    """Decode errors FFmpeg reported and read past."""
    mid_rms: float = 0.0
    side_rms: float = 0.0
    """RMS of each signal over the whole track, in 16-bit steps."""
    _files: List[str] = field(default_factory=list)

    @property
    def samples(self) -> int:
        return len(self.mid)

    @property
    def duration_s(self) -> float:
        return len(self.mid) / SR

    def span(self, which: str, start: int, length: int) -> np.ndarray:
        """``length`` samples from ``start`` as float32, zero where the track
        has nothing (before its start, after its end)."""
        source = self.side if which == "side" else self.mid
        out = np.zeros(max(0, length), dtype=np.float32)
        if source is None or length <= 0:
            return out
        lo, hi = max(0, start), min(len(source), start + length)
        if hi > lo:
            out[lo - start: hi - start] = source[lo:hi]
            out[lo - start: hi - start] *= np.float32(1.0 / _SCALE)
        return out

    def close(self) -> None:
        """Release the samples and delete what was written for them."""
        maps = [getattr(array, "_mmap", None) for array in (self.mid, self.side)]
        self.mid = np.zeros(0, dtype=np.int16)
        self.side = None
        # Windows will not delete a file that is still mapped, so the maps
        # are closed by hand and not left to the collector.
        gc.collect()
        for mapped in maps:
            if mapped is None:
                continue
            try:
                mapped.close()
            except (BufferError, ValueError):
                pass  # still read from somewhere: the file is removed at exit
        for path in self._files:
            try:
                os.remove(path)
            except OSError:
                _LEFT.append(path)
        self._files = []

    def __enter__(self) -> "Pcm":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


def decode(
    path: str,
    track: int = 0,
    token: Optional[CancellationToken] = None,
    progress: Optional[Callable[[float], None]] = None,
    in_memory: bool = False,
) -> Pcm:
    """Decode one audio track, as a count of samples from the top.

    Args:
        progress: called with 0.0-1.0 as the file is read.
        in_memory: keep the samples in arrays instead of mapped files. For
            short material and tests.
    """
    info = probe(path, token)
    if not info.has_audio:
        raise MediaError(f"{os.path.basename(path)} has no audio")
    # A DTS-HD track's core sits exactly where the full decode does and
    # decodes several times faster (see ``media.load_audio``, which reads
    # every survey window this way); a stream with no core decodes nothing
    # so, and is then decoded in full.
    ways = [True, False] if is_dts(path, track) else [False]
    for core_only in ways:
        try:
            if not in_memory:
                try:
                    return _in_pieces(path, track, token, progress, info, core_only)
                except _NotInPieces:
                    pass
            return _from_the_top(path, track, token, progress, in_memory, info, core_only)
        except MediaError:
            if not core_only or (token is not None and token.cancelled):
                raise
    raise MediaError(f"No audio decoded from {os.path.basename(path)}")


def _halves(block: np.ndarray):
    """A stereo block as its two signals in 16-bit steps, and their power."""
    left, right = block[:, 0], block[:, 1]
    mid = (left + right) * np.float32(0.5)
    side = (left - right) * np.float32(0.5)
    return (
        np.clip(np.rint(mid * _SCALE), -32768, 32767).astype(np.int16),
        np.clip(np.rint(side * _SCALE), -32768, 32767).astype(np.int16),
        float(np.dot(mid, mid)), float(np.dot(side, side)),
    )


def _mapped(files: List[str], count: int, mid_power: float, side_power: float, path: str, track: int, issues: List[str]) -> Pcm:
    """The track from its two sample files, the side dropped where it is
    not a signal."""
    has_side = side_power > (SIDE_MIN_SHARE ** 2) * max(mid_power, 1e-12)
    mid_samples = np.memmap(files[0], dtype=np.int16, mode="r", shape=(count,))
    if has_side:
        side_samples = np.memmap(files[1], dtype=np.int16, mode="r", shape=(count,))
    else:
        side_samples = None
        try:
            os.remove(files[1])
        except OSError:
            pass
        files = files[:1]
    return Pcm(
        path, track, mid_samples, side_samples, issues,
        mid_rms=float(np.sqrt(mid_power / count)) * _SCALE,
        side_rms=float(np.sqrt(side_power / count)) * _SCALE if has_side else 0.0,
        _files=files,
    )


def _seam_holds(tail: np.ndarray, head: np.ndarray) -> bool:
    """Whether what one piece decoded past its end is what the next starts
    with, at the same samples."""
    n = min(len(tail), len(head))
    if n < 4 * SEAM_REACH:
        return False
    a, b = tail[:n].astype(np.float64), head[:n].astype(np.float64)
    if np.sqrt(np.mean(a * a)) < SEAM_SILENT_RMS and np.sqrt(np.mean(b * b)) < SEAM_SILENT_RMS:
        return True

    def alike(lag: int) -> float:
        x = a[max(0, -lag): n - max(0, lag)]
        y = b[max(0, lag): n - max(0, -lag)]
        scale = float(np.sqrt(np.dot(x, x) * np.dot(y, y)))
        return float(np.dot(x, y)) / scale if scale > 0.0 else 0.0

    here = alike(0)
    return here >= SEAM_MIN_R and all(alike(lag) < here for lag in range(-SEAM_REACH, SEAM_REACH + 1) if lag)


def _in_pieces(
    path: str,
    track: int,
    token: Optional[CancellationToken],
    progress: Optional[Callable[[float], None]],
    info,
    core_only: bool,
) -> Pcm:
    """The track decoded in pieces side by side, or ``_NotInPieces``.

    The first piece is the decode from the top, stopped a little past its
    end. Every other starts at an exact seek to where a count from the top
    would be -- RUN_IN_S early, which is thrown away -- and runs SEAM_S past
    its own end. That overrun is one decode's word for where the next piece
    starts and the next piece is another's, so the two agreeing at every
    join, at the same samples, is the pieces being one count from the top:
    a seek that landed a sample out, a jump in the timestamps inside a
    piece, or a track that starts somewhere other than the file says each
    leave a join that does not hold, and the track is then read in one go.
    """
    expected = float(info.duration or 0.0)
    if expected < PIECED_FROM_S or not can_stream_span(path, track):
        raise _NotInPieces()
    lead_s = audio_lead_s(info, track)
    # Sample i of a decode from the top is the file's time i / SR plus this:
    # the silence put before a track that starts late is a whole number of
    # samples, and where it starts need not be.
    shift = lead_s - round(lead_s * SR) / SR
    starts = [index * PIECE_S for index in range(int(expected // PIECE_S) + 1)]
    if len(starts) > 1 and expected - starts[-1] < END_SLACK_S:
        starts.pop()
    if len(starts) < 2:
        raise _NotInPieces()
    room = int((expected + END_SLACK_S) * SR)

    files: List[str] = []
    for name in ("mid", "side"):
        handle = tempfile.NamedTemporaryFile(prefix=f"asm-{name}-", suffix=".s16", delete=False)
        files.append(handle.name)
        handle.truncate(room * 2)
        handle.close()

    stop = threading.Event()
    done = [0] * len(starts)
    report_lock = threading.Lock()

    def read(index: int):
        first = int(round(starts[index] * SR))
        final = index + 1 == len(starts)
        want = room - first if final else int(round(starts[index + 1] * SR)) - first
        seam = 0 if final else int(SEAM_S * SR)
        issues: List[str] = []
        if index == 0:
            blocks = stream_audio(path, SR, track=track, channels=2, token=token, block_s=20.0,
                                  lead_s=lead_s, issues=issues, core_only=core_only)
            skip = 0
        else:
            begin = starts[index] - RUN_IN_S
            length = (expected + END_SLACK_S if final else starts[index + 1] + SEAM_S) - begin
            blocks = stream_audio(path, SR, track=track, channels=2, token=token, block_s=20.0,
                                  issues=issues, core_only=core_only, span=(begin + shift, length))
            skip = int(round(RUN_IN_S * SR))
        kept = 0
        mid_power = side_power = 0.0
        tail: List[np.ndarray] = []
        tail_len = 0
        try:
            with open(files[0], "r+b") as mid_file, open(files[1], "r+b") as side_file:
                mid_file.seek(first * 2)
                side_file.seek(first * 2)
                for block in blocks:
                    if stop.is_set():
                        raise _NotInPieces()
                    if skip:
                        drop = min(skip, len(block))
                        block = block[drop:]
                        skip -= drop
                    take = min(len(block), want - kept)
                    if take:
                        mid, side, mid_part, side_part = _halves(block[:take])
                        mid_file.write(mid.tobytes())
                        side_file.write(side.tobytes())
                        mid_power += mid_part
                        side_power += side_part
                        kept += take
                    rest = block[take: take + seam - tail_len]
                    if len(rest):
                        tail.append(_halves(rest)[0])
                        tail_len += len(rest)
                    if kept >= want and tail_len >= seam:
                        break
                    if progress and expected > 0:
                        with report_lock:
                            done[index] = kept
                            progress(min(1.0, sum(done) / SR / expected))
        finally:
            blocks.close()
        return kept, want, (np.concatenate(tail) if tail else np.zeros(0, dtype=np.int16)), mid_power, side_power, issues

    jobs = [_pieces_pool().submit(read, index) for index in range(len(starts))]
    pieces = []
    failure: Optional[BaseException] = None
    for job in jobs:
        try:
            pieces.append(job.result())
        except BaseException as exc:  # noqa: BLE001 - raised again once every piece has stopped
            failure = failure or exc
            stop.set()
            for other in jobs:
                other.cancel()

    def give_up(error: BaseException):
        for name in files:
            try:
                os.remove(name)
            except OSError:
                _LEFT.append(name)
        raise error

    if failure is not None:
        # Cancelled is the caller's; anything else may be the seek's doing,
        # and the decode from the top says it in its own words if not.
        give_up(failure if not isinstance(failure, (MediaError, _NotInPieces)) else _NotInPieces())
    count = int(round(starts[-1] * SR)) + pieces[-1][0]
    whole = all(kept == want for kept, want, *_rest in pieces[:-1]) and 0 < pieces[-1][0] < pieces[-1][1]
    if whole:
        with open(files[0], "rb") as mid_file:
            for index in range(len(starts) - 1):
                tail = pieces[index][2]
                mid_file.seek(int(round(starts[index + 1] * SR)) * 2)
                head = np.frombuffer(mid_file.read(len(tail) * 2), dtype=np.int16)
                if not _seam_holds(tail, head):
                    whole = False
                    break
    if not whole:
        give_up(_NotInPieces())
    for name in files:
        os.truncate(name, count * 2)
    issues = [line for piece in pieces for line in piece[5]]
    if progress:
        progress(1.0)
    return _mapped(files, count, sum(p[3] for p in pieces), sum(p[4] for p in pieces), path, track, issues)


def _from_the_top(
    path: str,
    track: int,
    token: Optional[CancellationToken],
    progress: Optional[Callable[[float], None]],
    in_memory: bool,
    info,
    core_only: bool = False,
) -> Pcm:
    """The track decoded by one FFmpeg from its first sample to its last."""
    lead_s = audio_lead_s(info, track)
    expected = float(info.duration or 0.0)
    issues: List[str] = []

    files: List[str] = []
    handles = []
    kept: List[List[np.ndarray]] = [[], []]
    if not in_memory:
        for name in ("mid", "side"):
            handle = tempfile.NamedTemporaryFile(prefix=f"asm-{name}-", suffix=".s16", delete=False)
            files.append(handle.name)
            handles.append(handle)

    count = 0
    mid_power = 0.0
    side_power = 0.0
    try:
        for block in stream_audio(path, SR, track=track, channels=2, token=token, block_s=20.0,
                                  lead_s=lead_s, issues=issues, core_only=core_only):
            mid, side, mid_part, side_part = _halves(block)
            mid_power += mid_part
            side_power += side_part
            for index, part in enumerate((mid, side)):
                if in_memory:
                    kept[index].append(part)
                else:
                    handles[index].write(part.tobytes())
            count += len(mid)
            if progress and expected > 0:
                progress(min(1.0, count / SR / expected))
    except BaseException:
        for handle in handles:
            handle.close()
        for name in files:
            try:
                os.remove(name)
            except OSError:
                pass
        raise
    for handle in handles:
        handle.close()
    if count == 0:
        for name in files:
            try:
                os.remove(name)
            except OSError:
                pass
        raise MediaError(f"No audio decoded from {os.path.basename(path)}")

    if in_memory:
        has_side = side_power > (SIDE_MIN_SHARE ** 2) * max(mid_power, 1e-12)
        return Pcm(
            path, track, np.concatenate(kept[0]), np.concatenate(kept[1]) if has_side else None, issues,
            mid_rms=float(np.sqrt(mid_power / count)) * _SCALE,
            side_rms=float(np.sqrt(side_power / count)) * _SCALE if has_side else 0.0,
        )
    return _mapped(files, count, mid_power, side_power, path, track, issues)
