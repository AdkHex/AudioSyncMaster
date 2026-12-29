"""The same questions ``wave`` answers, asked of the band onsets instead.

Two tracks that share no waveform can still be the same film: a speed-up
that kept the pitch rebuilt every sample, a remaster went through other
converters, a broadcast chain re-equalised and limited it. What is left is
when energy arrives in each band (see ``features``). That is blunter
evidence -- two seconds to say what the waveform says in half a second, a
lag to a couple of milliseconds instead of a sample -- so it is only asked
when the waveform has nothing to say, and it answers through the same
interface, so the mapper does not care which it is talking to.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np

from .features import FRAME_RATE, extract, shared_columns
from .pcm import Pcm
from .wave import Levels, Peak, Tuning, _parabola, _robust_sigma, fast_size, top_peaks

FRAME_S = 2.0
HOP_S = 0.5

RISE_TUNING = Tuning(
    chunk_s=20.0, step_s=10.0, probe_s=12.0, anchor_s=(12.0, 20.0, 20.0, 20.0, 20.0), anchor_step_s=20.0,
    z_search=7.0, z_frame=5.0, z_zero=3.0, lag_bin_s=0.015, line_margin_s=12.0, edge_reach_s=2.5,
    speed_done=3e-6, speed_snap=6e-5, overlap=3.0, edit_slack_s=5.0, continue_z=6.5,
)
"""Measured on a speed-up that kept its pitch: two-second frames of the same
film agree at ten deviations (three in the worst of a hundred), unrelated
ones stay under six.

A search, though, takes the tallest of tens of thousands of lags, and two
unrelated tracks of bursty sound -- speech against speech -- reach seven to
ten deviations at the best of them, with a third of the window's frames
agreeing. What they do not do is carry on: the next window at that lag read
under 5.5 in every case measured, where the same film read above 10 except
across a cut. Hence ``continue_z``."""


class Rises:
    """Two tracks' band onsets, with the interface of ``wave.Waves``."""

    def __init__(self, video: Pcm, dub: Pcm, levels: Levels, speed: float = 1.0) -> None:
        self.video = video
        self.dub = dub
        self.levels = levels
        self.tune = RISE_TUNING
        self.frame_s, self.hop_s, self.fine_step_s = FRAME_S, HOP_S, 1.0 / FRAME_RATE
        self.channels = ["bands"]
        video_features = extract(video)
        self._columns = np.ones(video_features.bands.shape[1], dtype=bool)
        if video.side is None or dub.side is None:
            self._columns[:] = False
            self._columns[: video_features.bands.shape[1] - 10] = True
        self._a = self._prepare(video_features.bands[:, self._columns])
        self._b = np.zeros((0, self._a.shape[1]), dtype=np.float32)
        self._weights = np.ones(self._a.shape[1], dtype=np.float32)
        self._frame_sd = 1.0
        self._step_sd = 1.0
        self.speed = 0.0
        self.set_speed(speed)

    @staticmethod
    def _prepare(bands: np.ndarray) -> np.ndarray:
        """Each band about its own mean, so a constant says nothing."""
        return (bands - bands.mean(axis=0, keepdims=True)).astype(np.float32)

    # -- speed -------------------------------------------------------------

    def set_speed(self, speed: float) -> None:
        if abs(speed - self.speed) < 1e-12:
            return
        self.speed = self.levels.speed = float(speed)
        self._b = self._prepare(extract(self.dub, speed=speed).bands[:, self._columns]) * self._weights
        self._calibrate()

    def focus(self, spans: Sequence[Tuple[float, float, float]]) -> None:
        """Weigh each band by how well it has been seen to agree.

        ``spans`` are (start, length, lag) of windows known to line up. A
        band the two tracks share agrees there; a band the dub's voices
        took over does not, and from here on adds less of its noise to
        every sum. In a dub dense with dialogue this is most of the middle
        of the spectrum, and without it the bands that still line up are
        outvoted."""
        bands = self._a.shape[1]
        top = np.zeros(bands)
        left = np.zeros(bands)
        right = np.zeros(bands)
        for start_s, length_s, lag_s in spans:
            start = int(round(start_s * FRAME_RATE))
            width = int(round(length_s * FRAME_RATE))
            a = self._rows("video", start, width)
            b = self._rows("dub", start + int(round(lag_s * FRAME_RATE)), width)
            top += (a * b).sum(axis=0)
            left += (a * a).sum(axis=0)
            right += (b * b).sum(axis=0)
        agree = np.clip(top / (np.sqrt(left * right) + 1e-9), 0.0, 0.95)
        if not np.any(agree > 0.05):
            return
        weight = agree / (1.0 - agree * agree)
        weight = np.sqrt(weight / weight.mean()).astype(np.float32)
        self._a = self._a * weight
        self._b = self._b * weight
        self._weights = self._weights * weight
        self._calibrate()

    def _calibrate(self) -> None:
        """What unrelated material scores, so agreement can be given in
        deviations of it: the two tracks against each other at lags where
        nothing lines up."""
        frame = int(FRAME_S * FRAME_RATE)
        frames, steps = [], []
        n = min(len(self._a), len(self._b))
        if n < 4 * frame:
            return
        for share in (0.21, 0.37, 0.52, 0.68, 0.83):
            shift = int(n * share)
            a = self._a[: n - shift]
            b = self._b[shift:n]
            product = (a * b).sum(axis=1)
            steps.append(product / self._scale(a, b))
            frames.append(self._windows(a, b, frame, frame // 2))
        self._frame_sd = float(np.std(np.concatenate(frames))) + 1e-9
        self._step_sd = float(np.std(np.concatenate(steps))) + 1e-9

    @staticmethod
    def _scale(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.sqrt(np.mean((a * a).sum(axis=1)) * np.mean((b * b).sum(axis=1)))) + 1e-9

    @staticmethod
    def _windows(a: np.ndarray, b: np.ndarray, frame: int, hop: int) -> np.ndarray:
        """Cosine of ``a`` and ``b`` over each window of ``frame`` rows."""
        def running(values: np.ndarray) -> np.ndarray:
            return np.concatenate([[0.0], np.cumsum(values, dtype=np.float64)])

        top = running((a * b).sum(axis=1))
        left = running((a * a).sum(axis=1))
        right = running((b * b).sum(axis=1))
        starts = np.arange(0, len(a) - frame + 1, hop)
        if len(starts) == 0:
            return np.zeros(0)
        size = np.sqrt((left[starts + frame] - left[starts]) * (right[starts + frame] - right[starts]))
        return (top[starts + frame] - top[starts]) / (size + 1e-9)

    # -- shape ---------------------------------------------------------------

    @property
    def video_s(self) -> float:
        return self.video.duration_s

    @property
    def dub_s(self) -> float:
        return self.dub.duration_s * self.speed

    @property
    def frame_count(self) -> int:
        frame, hop = int(FRAME_S * FRAME_RATE), int(HOP_S * FRAME_RATE)
        return max(0, (len(self._a) - frame) // hop + 1)

    def _rows(self, which: str, start: int, length: int) -> np.ndarray:
        source = self._a if which == "video" else self._b
        out = np.zeros((max(0, length), source.shape[1]), dtype=np.float32)
        lo, hi = max(0, start), min(len(source), start + length)
        if hi > lo:
            out[lo - start: hi - start] = source[lo:hi]
        return out

    # -- measuring -----------------------------------------------------------

    def _correlate(self, start: int, width: int, lo: int, hi: int) -> np.ndarray:
        """The video's rows ``start`` .. against the dub's at every lag from
        ``lo`` to ``hi`` rows, summed over the bands."""
        template = self._rows("video", start, width)
        template = template - template.mean(axis=0, keepdims=True)
        signal = self._rows("dub", start + lo, width + hi - lo)
        size = fast_size(len(signal))
        cross = np.fft.rfft(signal, size, axis=0) * np.conj(np.fft.rfft(template, size, axis=0))
        return np.fft.irfft(cross.sum(axis=1), size)[: hi - lo + 1]

    def search(
        self, start_s: float, length_s: float, lag_lo_s: float, lag_hi_s: float,
        channel: Optional[str] = None, count: int = 3,
    ) -> List[Peak]:
        rate = FRAME_RATE
        start = int(round(start_s * rate))
        width = int(round(length_s * rate))
        lo = max(int(np.floor(lag_lo_s * rate)), -start - width // 2)
        hi = min(int(np.ceil(lag_hi_s * rate)), len(self._b) - start - width // 2)
        if width < rate or hi <= lo:
            return []
        curve = self._correlate(start, width, lo, hi)
        sigma = _robust_sigma(curve)
        found = []
        for index, value in top_peaks(np.maximum(curve, 0.0), count, max(1, int(0.03 * rate))):
            exact = _parabola(curve, index)
            found.append(Peak((lo + exact) / rate, value / sigma, 1.0, "bands"))
        return found

    def refine(
        self, start_s: float, length_s: float, lag_s: float, reach_s: float = 0.03,
        channel: Optional[str] = None,
    ) -> Optional[Peak]:
        rate = FRAME_RATE
        start = int(round(start_s * rate))
        width = int(round(length_s * rate))
        reach = max(4, int(round(max(reach_s, 0.03) * rate)))
        centre = int(round(lag_s * rate))
        if width < rate // 2:
            return None
        curve = self._correlate(start, width, centre - reach, centre + reach)
        index = int(np.argmax(curve))
        if index == 0 or index == len(curve) - 1:
            return None
        a = self._rows("video", start, width)
        b = self._rows("dub", start + centre - reach + index, width)
        cosine = float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-9))
        # A window this long against the two-second frames the deviation
        # was measured on.
        z = cosine / self._frame_sd * np.sqrt(max(1.0, length_s / FRAME_S))
        return Peak((centre - reach + _parabola(curve, index)) / rate, z, 1.0, "bands")

    def frames(self, lag_s: float, first: int, count: int, spread: float = 0.0) -> np.ndarray:
        rate = FRAME_RATE
        frame, hop = int(FRAME_S * rate), int(HOP_S * rate)
        length = (count - 1) * hop + frame
        a = self._rows("video", first * hop, length)
        best = None
        shift = int(round(lag_s * rate))
        for extra in ((-1, 0, 1) if spread > 0 else (0,)):
            b = self._rows("dub", first * hop + shift + extra, length)
            value = self._windows(a, b, frame, hop) / self._frame_sd
            best = value if best is None else np.maximum(best, value)
        return best[None, :count].astype(np.float32)

    def fine_frames(self, start_s: float, count: int, lag_s: float) -> Tuple[np.ndarray, np.ndarray]:
        rate = FRAME_RATE
        first = int(round(start_s * rate))
        a = self._rows("video", first, count)
        b = self._rows("dub", first + int(round(lag_s * rate)), count)
        scale = self._scale(self._a, self._b)
        values = (a * b).sum(axis=1) / scale / self._step_sd
        centres = (first + np.arange(count) + 0.5) / rate
        return centres, values[None, :].astype(np.float32)
