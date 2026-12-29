"""What two mixes of one film share, as a curve per frequency band.

A dub is the original's music and effects with other voices on top, through
another codec, another downmix and often another master. Sample for sample
the two may agree (``wave`` measures that); what always survives is *when*
energy arrives in each part of the spectrum. A door slam is a rise in every
band at once, a cymbal in the top ones, a bass note at the bottom, and
speech only touches the middle. So each track is reduced to the rise in log
energy of a few dozen bands, a hundred times a second, and two tracks are
compared band by band: a band the dialogue has taken over adds noise to the
sum and nothing else, while the bands either side of it still line up.

The stereo difference (``Pcm.side``) is given bands of its own. Dialogue is
mixed to the centre and cancels there, so those bands hear the music and
effects through the lines.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import numpy as np

from .pcm import SR, Pcm

FRAME_RATE = 100
"""Feature frames per second of the video's clock."""
HOP = SR // FRAME_RATE
WINDOW = 512
"""STFT window in samples: 32 ms, 31 Hz a bin."""

MID_BANDS = 20
SIDE_BANDS = 10
BAND_LOW_HZ = 40.0
BAND_HIGH_HZ = 7600.0

LEVEL_SPAN_S = 3.0
"""Each band is levelled against its own loudness over about this long, so a
loud scene does not outvote a quiet one."""

_CHUNK_FRAMES = 6000


def band_edges(count: int, low: float = BAND_LOW_HZ, high: float = BAND_HIGH_HZ) -> np.ndarray:
    """Band edges in Hz, evenly spaced on the mel scale."""
    def mel(f):
        return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=np.float64) / 700.0)

    def inverse(m):
        return 700.0 * (10.0 ** (np.asarray(m, dtype=np.float64) / 2595.0) - 1.0)

    return inverse(np.linspace(mel(low), mel(high), count + 1))


def _band_matrix(count: int, pitch: float = 1.0) -> np.ndarray:
    """(bins, bands) weights that sum the power spectrum into bands.

    ``pitch`` scales the band edges: a dub that was sped up by resampling
    has every frequency raised by its speed, and reading it with the edges
    raised to match compares like with like.
    """
    freqs = np.fft.rfftfreq(WINDOW, 1.0 / SR)
    edges = band_edges(count) * pitch
    matrix = np.zeros((len(freqs), count), dtype=np.float32)
    for band in range(count):
        lo, hi = edges[band], edges[band + 1]
        inside = (freqs >= lo) & (freqs < hi)
        if not inside.any():
            inside = np.zeros(len(freqs), dtype=bool)
            inside[int(np.argmin(np.abs(freqs - (lo + hi) / 2.0)))] = True
        matrix[inside, band] = 1.0
    return matrix


def _band_energies(
    samples: np.ndarray,
    frames: int,
    hop: float,
    matrix: np.ndarray,
    progress: Optional[Callable[[float], None]] = None,
) -> np.ndarray:
    """(frames, bands) band power of ``samples``, frame ``k`` centred on
    sample ``k * hop``."""
    window = np.hanning(WINDOW).astype(np.float32)
    out = np.zeros((frames, matrix.shape[1]), dtype=np.float32)
    half = WINDOW // 2
    total = len(samples)
    for first in range(0, frames, _CHUNK_FRAMES):
        last = min(frames, first + _CHUNK_FRAMES)
        centres = np.rint(np.arange(first, last) * hop).astype(np.int64)
        lo = int(centres[0]) - half
        hi = int(centres[-1]) + half
        chunk = np.zeros(hi - lo, dtype=np.float32)
        a, b = max(lo, 0), min(hi, total)
        if b > a:
            chunk[a - lo: b - lo] = samples[a:b]
        index = (centres - half - lo)[:, None] + np.arange(WINDOW)[None, :]
        spectrum = np.fft.rfft(chunk[index] * window, axis=1)
        power = spectrum.real.astype(np.float32) ** 2 + spectrum.imag.astype(np.float32) ** 2
        out[first:last] = power @ matrix
        if progress:
            progress(last / frames)
    return out


def _rises(energy: np.ndarray) -> np.ndarray:
    """Band energies to levelled onsets, (frames, bands) float32.

    The rise in log energy, half-wave rectified: where sound arrives, not
    where it fades, since a fade depends on the room and the compressor and
    an attack does not. The floor under the logarithm is each band's own
    typical level, so a band that is nearly silent does not turn its
    rounding noise into onsets. Each band is then divided by its own
    loudness over LEVEL_SPAN_S.
    """
    floor = (
        0.05 * np.median(energy, axis=0, keepdims=True)
        + 1e-5 * np.mean(energy, axis=0, keepdims=True)
        + 1.0
    )
    level = np.log(energy + floor)
    rise = np.zeros_like(level)
    rise[1:] = np.maximum(0.0, level[1:] - level[:-1])
    span = int(LEVEL_SPAN_S * FRAME_RATE)
    power = rise * rise
    total = np.cumsum(power, axis=0, dtype=np.float64)
    padded = np.concatenate([np.zeros((1, power.shape[1])), total])
    lo = np.clip(np.arange(len(rise)) - span // 2, 0, len(rise))
    hi = np.clip(np.arange(len(rise)) + span // 2 + 1, 0, len(rise))
    local = (padded[hi] - padded[lo]) / np.maximum(hi - lo, 1)[:, None]
    typical = float(np.sqrt(np.mean(power))) + 1e-6
    scale = np.sqrt(local) + 0.5 * typical
    return (rise / scale).astype(np.float32)


@dataclass
class Features:
    """One track as band onsets on the video's clock."""

    bands: np.ndarray
    """(frames, bands) float32: MID_BANDS of the mix, then SIDE_BANDS of the
    stereo difference when the track has one (zeros otherwise)."""
    has_side: bool
    speed: float = 1.0
    """The playback speed the track was read at: frame ``k`` is its own time
    ``k / FRAME_RATE / speed``."""

    @property
    def frames(self) -> int:
        return len(self.bands)

    @property
    def duration_s(self) -> float:
        return len(self.bands) / FRAME_RATE


def extract(
    pcm: Pcm,
    speed: float = 1.0,
    pitch: float = 1.0,
    progress: Optional[Callable[[float], None]] = None,
) -> Features:
    """Read a track's features at a playback speed.

    Args:
        speed: frames are taken ``speed`` times further apart in the track's
            own time, which puts a track mastered at another frame rate on
            the video's clock without decoding it again.
        pitch: how far the track's frequencies were raised with it (``speed``
            for a resampled conversion, 1.0 for one that kept the pitch).
    """
    hop = HOP / speed
    frames = int(pcm.samples / hop)
    share = 0.65 if pcm.side is not None else 1.0
    mid = _rises(_band_energies(
        pcm.mid, frames, hop, _band_matrix(MID_BANDS, pitch),
        (lambda f: progress(f * share)) if progress else None,
    ))
    if pcm.side is not None:
        side = _rises(_band_energies(
            pcm.side, frames, hop, _band_matrix(SIDE_BANDS, pitch),
            (lambda f: progress(share + f * (1.0 - share))) if progress else None,
        ))
    else:
        side = np.zeros((frames, SIDE_BANDS), dtype=np.float32)
    return Features(np.concatenate([mid, side], axis=1), pcm.side is not None, speed)


def shared_columns(a: Features, b: Features) -> np.ndarray:
    """Which feature columns both tracks carry."""
    keep = np.ones(a.bands.shape[1], dtype=bool)
    if not (a.has_side and b.has_side):
        keep[MID_BANDS:] = False
    return keep
