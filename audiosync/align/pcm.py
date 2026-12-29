"""A whole track decoded once, kept as samples on the file's own clock.

Everything in ``audiosync.align`` works from this: one decode of each file
from the top, no seeks, so sample ``i`` is the file's time ``i / SR`` for
every codec and container (see ``media.stream_audio``), and every later
measurement -- a wide search, a 50 ms look at a cut -- reads memory instead
of starting FFmpeg again.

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

from ..media import CancellationToken, MediaError, audio_lead_s, probe, stream_audio

SR = 16000
"""Samples per second of everything this package measures on."""

SIDE_MIN_SHARE = 0.02
"""The stereo difference must carry at least this share of the mix's RMS to
count as a signal; below it the track is mono in all but name."""

_SCALE = 32767.0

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
    """Decode one audio track from the top.

    Args:
        progress: called with 0.0-1.0 as the file is read.
        in_memory: keep the samples in arrays instead of mapped files. For
            short material and tests.
    """
    info = probe(path, token)
    if not info.has_audio:
        raise MediaError(f"{os.path.basename(path)} has no audio")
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
                                  lead_s=lead_s, issues=issues):
            left, right = block[:, 0], block[:, 1]
            mid = (left + right) * np.float32(0.5)
            side = (left - right) * np.float32(0.5)
            mid_power += float(np.dot(mid, mid))
            side_power += float(np.dot(side, side))
            parts = (
                np.clip(np.rint(mid * _SCALE), -32768, 32767).astype(np.int16),
                np.clip(np.rint(side * _SCALE), -32768, 32767).astype(np.int16),
            )
            for index, part in enumerate(parts):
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

    has_side = side_power > (SIDE_MIN_SHARE ** 2) * max(mid_power, 1e-12)
    if in_memory:
        mid_samples = np.concatenate(kept[0])
        side_samples = np.concatenate(kept[1]) if has_side else None
    else:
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
