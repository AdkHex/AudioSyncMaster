"""Where one track's waveform sits in another's.

A dub built on the original's music and effects carries the same recording
underneath its own voices. Correlated with the phase transform (GCC-PHAT)
that shared part lines up at one lag across the whole spectrum and stands
as a single spike tens to hundreds of times the floor, to a fraction of a
sample, whatever codec, equaliser or level sits between the two tracks.
Nothing else in a soundtrack gives evidence that sharp, so it is asked
first; ``features`` is for pairs that share no waveform.

Two things make the transform usable on a film rather than on a clean pair:

*   Each signal is levelled against its own loudness over a quarter of a
    second before it is correlated. The transform weighs every frequency
    alike but not every moment: searching a quiet scene inside a minute of
    loud ones, the loud ones decide every phase and the scene is lost.
    Measured on a talkative pair, a ten-second window was found in a
    +-60 s search 29 times in 40 without the levelling and 60 in 60 with it.
*   The wide search runs at 2 kHz, where a minute either way costs ten
    milliseconds; the exact lag is then read at 16 kHz around the answer.

Lags are in seconds, positive when the dub's material sits later on its
own (speed-corrected) clock than on the video's: ``dub time = video time +
lag``, the convention of ``dubplan.scores.Block.offset_s``.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .pcm import SR, Pcm

COARSE_DIV = 8
COARSE_SR = SR // COARSE_DIV
"""Samples per second of the wide search."""

LEVEL_SPAN_S = 0.25
"""Loudness is taken over this long when a signal is levelled."""
LEVEL_FLOOR_SHARE = 0.02
"""...and never below this share of the track's own RMS, so silence is not
raised into noise."""

PEAK_GUARD_S = 0.004
"""Peaks closer together than this are one peak."""

FRAME = 1024
"""Samples (at COARSE_SR) of one frame of the agreement curve: half a second."""
HOP = 256
"""...and how far apart the frames start: an eighth of a second."""
FRAME_S = FRAME / COARSE_SR
HOP_S = HOP / COARSE_SR

FINE_FRAME = 512
"""Samples (at SR) of one frame where an edge is placed: 32 ms."""
FINE_HOP = 64
"""...and their spacing: 4 ms."""

TAPER_SHARE = 0.05
"""Each end of a searched window fades over this share of it. A window cut
square leaks across the spectrum, the phase transform weighs that leak like
signal, and two square windows then agree where their corners meet: a false
peak at the very edge of the search whenever the tracks share little."""


def fast_size(n: int) -> int:
    """Smallest 5-smooth transform size >= n."""
    if n <= 16:
        return 16
    best = 1 << (n - 1).bit_length()
    three = 1
    while three < best:
        odd = three
        while odd < best:
            candidate = odd
            while candidate < n:
                candidate *= 2
            best = min(best, candidate)
            odd *= 5
        three *= 3
    return best


def level(samples: np.ndarray, span: int, floor: float) -> np.ndarray:
    """``samples`` divided by their own RMS over ``span`` samples around
    each one, as float32."""
    values = samples.astype(np.float32)
    if len(values) == 0:
        return values
    squares = np.concatenate([[0.0], np.cumsum(values.astype(np.float64) ** 2)])
    n = len(values)
    index = np.arange(n)
    lo = np.clip(index - span // 2, 0, n)
    hi = np.clip(index + span // 2 + 1, 0, n)
    rms = np.sqrt((squares[hi] - squares[lo]) / np.maximum(hi - lo, 1))
    return (values / (rms + floor)).astype(np.float32)


def _decimate(samples: np.ndarray, factor: int, block: int = 1 << 22) -> np.ndarray:
    """Every ``factor`` samples averaged into one, a block at a time so a
    whole film is never held as floats."""
    n = len(samples) // factor * factor
    out = np.empty(n // factor, dtype=np.float32)
    step = block * factor
    for first in range(0, n, step):
        last = min(n, first + step)
        out[first // factor: last // factor] = (
            np.asarray(samples[first:last], dtype=np.float32).reshape(-1, factor).mean(axis=1)
        )
    return out


def _robust_sigma(values: np.ndarray) -> float:
    """The spread of a correlation's floor, untouched by its peak."""
    if len(values) > 200_000:
        values = values[:: len(values) // 100_000]
    median = float(np.median(values))
    return 1.4826 * float(np.median(np.abs(values - median))) + 1e-12


def _parabola(values: np.ndarray, index: int) -> float:
    """Sub-sample position of a peak from the three values around it."""
    if index <= 0 or index >= len(values) - 1:
        return float(index)
    left, centre, right = float(values[index - 1]), float(values[index]), float(values[index + 1])
    denom = left - 2.0 * centre + right
    if abs(denom) < 1e-12:
        return float(index)
    shift = 0.5 * (left - right) / denom
    return index + shift if abs(shift) <= 1.0 else float(index)


def taper(samples: np.ndarray, share: float = TAPER_SHARE) -> np.ndarray:
    """``samples`` with both ends faded in and out (in place)."""
    n = int(len(samples) * share)
    if n >= 2:
        ramp = (0.5 - 0.5 * np.cos(np.pi * np.arange(n) / n)).astype(np.float32)
        samples[:n] *= ramp
        samples[-n:] *= ramp[::-1]
    return samples


def frame_agreement(
    a: np.ndarray, b: np.ndarray, frame: int, hop: int, fraction: float = 0.0, spread: float = 0.0,
) -> np.ndarray:
    """How well ``b`` repeats ``a``, frame by frame, at no shift but
    ``fraction`` of a sample.

    Frame ``k`` holds samples ``k * hop`` to ``k * hop + frame`` of each. The
    value is the mean cosine of the phase difference across the spectrum,
    scaled so that two unrelated signals give about +-1 and the same
    recording gives ``sqrt(frame)``: the phase transform's value at one lag,
    without transforming back. Signed: an inverted copy gives the negative.

    ``spread`` also tries ``fraction`` +- that much and keeps the strongest,
    for a lag known to a sample or so.
    """
    count = (min(len(a), len(b)) - frame) // hop + 1
    if count <= 0:
        return np.zeros(0, dtype=np.float32)
    window = np.hanning(frame).astype(np.float32)
    omega = 2.0 * np.pi * np.fft.rfftfreq(frame)
    offsets = [fraction] if spread <= 0 else [fraction - spread, fraction, fraction + spread]
    turns = [np.exp(1j * omega * offset).astype(np.complex64) for offset in offsets]
    scale = np.sqrt(2.0 * (frame // 2)) / (frame // 2)
    out = np.zeros(count, dtype=np.float32)
    step = max(1, (1 << 19) // frame)
    for first in range(0, count, step):
        last = min(count, first + step)
        length = (last - first - 1) * hop + frame
        rows_a = np.lib.stride_tricks.sliding_window_view(a[first * hop: first * hop + length], frame)[::hop]
        rows_b = np.lib.stride_tricks.sliding_window_view(b[first * hop: first * hop + length], frame)[::hop]
        cross = np.fft.rfft(rows_b * window, axis=1) * np.conj(np.fft.rfft(rows_a * window, axis=1))
        cross = cross[:, 1:].astype(np.complex64)
        size = np.abs(cross)
        np.divide(cross, size, out=cross, where=size > 0)
        best = None
        for turn in turns:
            value = np.real(cross * turn[1:]).sum(axis=1)
            best = value if best is None else np.where(np.abs(value) > np.abs(best), value, best)
        out[first:last] = best * scale
    return out


def phat(template: np.ndarray, signal: np.ndarray) -> np.ndarray:
    """GCC-PHAT of ``template`` against every position of ``signal``.

    Returns ``len(signal) - len(template) + 1`` values: entry ``k`` is the
    agreement with the template laid at ``signal[k:]``. Signed, so a track
    whose polarity is inverted shows as a negative spike.
    """
    positions = len(signal) - len(template) + 1
    if positions <= 0 or len(template) == 0:
        return np.zeros(0, dtype=np.float32)
    size = fast_size(len(signal))
    cross = np.fft.rfft(signal, size) * np.conj(np.fft.rfft(template, size))
    cross /= np.abs(cross) + 1e-9
    return np.fft.irfft(cross, size)[:positions].astype(np.float32)


@dataclass
class Peak:
    lag_s: float
    z: float
    """Height above the floor of the search it was found in, in that
    floor's own deviations."""
    sign: float = 1.0
    channel: str = "mid"


def top_peaks(curve: np.ndarray, count: int, guard: int) -> List[Tuple[int, float]]:
    """The ``count`` tallest values of ``|curve|`` at least ``guard`` apart,
    as (index, signed value), tallest first."""
    magnitude = np.abs(curve)
    out: List[Tuple[int, float]] = []
    work = magnitude.copy()
    for _ in range(count):
        index = int(np.argmax(work))
        if work[index] <= 0.0:
            break
        out.append((index, float(curve[index])))
        work[max(0, index - guard): index + guard + 1] = 0.0
    return out


def _stretch(samples: np.ndarray, speed: float, block: int = 1 << 21) -> np.ndarray:
    """``samples`` played ``speed`` times as long: output sample ``m`` is the
    input at ``m / speed``, read between its neighbours."""
    n = int(len(samples) * speed)
    out = np.empty(n, dtype=np.float32)
    for first in range(0, n, block):
        last = min(n, first + block)
        at = np.arange(first, last, dtype=np.float64) / speed
        base = int(at[0])
        part = samples[base: int(at[-1]) + 2]
        out[first:last] = np.interp(at - base, np.arange(len(part)), part)
    return out


ENV_DIV = 32
"""Samples (at COARSE_SR) of one step of the loudness curves: 16 ms."""
ENV_STEP_S = ENV_DIV / COARSE_SR

ACTIVITY_SMOOTH_S = 0.1
ACTIVITY_TREND_S = 3.0
"""Voice activity is the loudness smoothed over the first, less its own
average over the second: when someone starts and stops speaking, and not
how loud the scene is."""
SIDE_MIN_SHARE = 0.05
"""A track whose stereo difference is under this share of its full mix is
mono in all but name."""


def _smooth(values: np.ndarray, width: int) -> np.ndarray:
    if width <= 1 or len(values) == 0:
        return values
    kernel = np.ones(width, dtype=np.float64) / width
    return np.convolve(values, kernel, mode="same")


@dataclass
class Tuning:
    """What differs between kinds of evidence: how long a window must be to
    say something, and how loudly it then says it."""

    chunk_s: float
    step_s: float
    probe_s: float
    anchor_s: Tuple[float, ...]
    anchor_step_s: float
    z_search: float
    """A search peak this far above its floor is worth checking."""
    z_frame: float
    """A frame agreeing this strongly is the same material."""
    z_zero: float
    """Agreement above this argues for a line, below it against."""
    lag_bin_s: float
    """Lags closer than this are one line."""
    line_margin_s: float
    edge_reach_s: float
    speed_done: float
    speed_snap: float
    overlap: float
    """How many fine steps one fine frame spans: neighbouring values are
    that far from independent."""
    edit_slack_s: float = 0.6
    """How far the video between two lines may differ from what the lag fell
    by and the two still be taken to meet at one clean cut: what an edge
    placed on its own can be out by."""
    continue_z: float = 0.0
    """What the window next to one found must agree by, at the same lag,
    for the find to count; nothing is asked at zero. For evidence in which
    the tallest of a search's lags can be a coincidence: a coincidence does
    not carry on into the next window, the same film does."""


class Levels:
    """How loud each track is, every 16 ms: what is silent, what is audible,
    and when the voices speak."""

    def __init__(self) -> None:
        self.speed = 1.0
        self._rms: Dict[str, np.ndarray] = {}
        self._edge: Dict[str, np.ndarray] = {}
        self._typical: Dict[str, float] = {}
        self._activity: Dict[str, np.ndarray] = {}
        self._side: Dict[str, np.ndarray] = {}
        self._side_typical: Dict[str, float] = {}

    def add_side(self, which: str, rough: np.ndarray) -> None:
        """Take a track's stereo difference at COARSE_SR: what is left of a
        mix with its centred dialogue taken out, which is its music and
        effects."""
        n = len(rough) // ENV_DIV * ENV_DIV
        blocks = rough[:n].astype(np.float64).reshape(-1, ENV_DIV)
        self._side[which] = np.sqrt((blocks ** 2).mean(axis=1)).astype(np.float32)
        self._side_typical[which] = float(np.sqrt(np.mean(self._side[which].astype(np.float64) ** 2))) if n else 0.0

    def bed(self, which: str, start_s: float, end_s: float) -> Optional[float]:
        """How loud the track's music and effects are over a span of the
        video's clock, against what they typically are in it. None for a
        track that is mono, or as good as: there the voices cannot be told
        from what lies under them."""
        typical = self._side_typical.get(which, 0.0)
        whole = self._rms.get(which)
        if whole is None or typical <= 0.0:
            return None
        if typical < SIDE_MIN_SHARE * float(np.sqrt(np.mean(whole.astype(np.float64) ** 2))):
            return None
        lo = int(np.ceil(max(0.0, float(self._index(which, start_s)))))
        hi = int(np.floor(max(0.0, float(self._index(which, end_s)))))
        values = self._side[which][lo:max(lo, hi)]
        if len(values) == 0:
            return None
        return float(np.sqrt(np.mean(values.astype(np.float64) ** 2))) / typical

    def add(self, which: str, rough: np.ndarray, typical: float) -> None:
        """Take a track's full mix at COARSE_SR (unlevelled)."""
        n = len(rough) // ENV_DIV * ENV_DIV
        blocks = rough[:n].astype(np.float64).reshape(-1, ENV_DIV)
        self._rms[which] = np.sqrt((blocks ** 2).mean(axis=1)).astype(np.float32)
        # The same with the bass taken off: voices, not the score under them.
        steps = np.diff(blocks, axis=1)
        self._edge[which] = np.sqrt((steps ** 2).mean(axis=1)).astype(np.float32)
        self._typical[which] = float(typical)

    def level(self, which: str) -> float:
        """The track's own typical loudness."""
        return self._typical[which]

    def _index(self, which: str, time_s) -> np.ndarray:
        scale = 1.0 if which == "video" else 1.0 / self.speed
        return np.asarray(time_s, dtype=np.float64) * scale / ENV_STEP_S

    def steps(self, which: str, start_s: float, end_s: float) -> np.ndarray:
        """Loudness of each 16 ms wholly inside a span of the video's clock."""
        lo = int(np.ceil(max(0.0, float(self._index(which, start_s)))))
        hi = int(np.floor(max(0.0, float(self._index(which, end_s)))))
        return self._rms[which][lo:max(lo, hi)]

    def windows(self, which: str, starts_s: np.ndarray, length_s: float) -> np.ndarray:
        """Loudness of the window of ``length_s`` from each start (zero
        where the track has nothing)."""
        values = self._rms[which]
        squares = np.concatenate([[0.0], np.cumsum(values.astype(np.float64) ** 2)])
        lo = np.rint(self._index(which, starts_s)).astype(np.int64)
        hi = np.rint(self._index(which, np.asarray(starts_s) + length_s)).astype(np.int64)
        ok = (lo >= 0) & (hi <= len(values)) & (hi > lo)
        out = np.zeros(len(lo), dtype=np.float32)
        out[ok] = np.sqrt((squares[hi[ok]] - squares[lo[ok]]) / (hi[ok] - lo[ok]))
        return out

    def quiet_runs(self, which: str, start_s: float, end_s: float, floor: float, shortest_s: float) -> List[Tuple[float, float]]:
        """Every run of at least ``shortest_s`` inside a span in which the
        track stays under ``floor``, on the video's clock."""
        scale = 1.0 if which == "video" else 1.0 / self.speed
        step = ENV_STEP_S / scale
        lo = int(np.ceil(max(0.0, start_s / step)))
        hi = int(np.floor(max(0.0, end_s / step)))
        below = (self._rms[which][lo:max(lo, hi)] < floor).astype(np.int8)
        edges = np.flatnonzero(np.diff(np.concatenate([[0], below, [0]])))
        return [
            ((lo + a) * step, (lo + b) * step)
            for a, b in zip(edges[::2].tolist(), edges[1::2].tolist()) if (b - a) * step >= shortest_s
        ]

    def _voices(self, which: str) -> np.ndarray:
        if which not in self._activity:
            values = self._edge[which].astype(np.float64)
            floor = 0.05 * float(np.median(values)) + 1e-3
            curve = _smooth(np.log(values + floor), max(1, int(round(ACTIVITY_SMOOTH_S / ENV_STEP_S))))
            self._activity[which] = (curve - _smooth(curve, int(round(ACTIVITY_TREND_S / ENV_STEP_S)))).astype(np.float32)
        return self._activity[which]

    def activity(self, lag_s: float, start_s: float, end_s: float) -> np.ndarray:
        """How the dub's voice activity follows the video's between two
        times, at ``lag_s``: one value per 16 ms, positive where both speak
        or both pause, averaging zero where the two are unrelated and
        towards one where they move together."""
        video, dub = self._voices("video"), self._voices("dub")
        count = int((end_s - start_s) / ENV_STEP_S)
        if count < 8:
            return np.zeros(0, dtype=np.float32)
        at = start_s + np.arange(count) * ENV_STEP_S
        i = np.rint(self._index("video", at)).astype(np.int64)
        j = np.rint(self._index("dub", at + lag_s)).astype(np.int64)
        ok = (i >= 0) & (i < len(video)) & (j >= 0) & (j < len(dub))
        a = np.where(ok, video[np.clip(i, 0, len(video) - 1)], 0.0)
        b = np.where(ok, dub[np.clip(j, 0, len(dub) - 1)], 0.0)
        a = a - a.mean()
        b = b - b.mean()
        scale = float(np.sqrt(np.mean(a * a) * np.mean(b * b))) + 1e-9
        return (a * b / scale).astype(np.float32)


WAVE_TUNING = Tuning(
    chunk_s=10.0, step_s=5.0, probe_s=3.0, anchor_s=(2.0, 4.0, 8.0, 8.0, 8.0), anchor_step_s=15.0,
    z_search=8.5, z_frame=6.0, z_zero=4.0, lag_bin_s=0.0005, line_margin_s=8.0, edge_reach_s=0.75,
    speed_done=4e-7, speed_snap=2e-7, overlap=FINE_FRAME / FINE_HOP,
)
"""For the waveform. The tallest of a few hundred thousand lags of noise
reaches six or seven deviations, so 8.5 is worth a look; unrelated material
stayed under 5.4 in every half-second frame measured, the same recording
under dialogue above 14 in ninety-nine of a hundred."""


class Waves:
    """Two tracks' waveforms, ready to be searched against each other.

    ``video`` is read as it is. ``dub`` is read at ``speed``: its sample at
    video-clock time ``u`` is its own sample at ``u / speed``.

    Frames (see ``frames``) sit on one grid for the whole film: frame ``k``
    is the video's ``k * HOP_S`` to ``k * HOP_S + FRAME_S``.
    """

    def __init__(self, video: Pcm, dub: Pcm, speed: float = 1.0) -> None:
        self.video = video
        self.dub = dub
        self.channels = ["side", "mid"] if video.side is not None and dub.side is not None else ["mid"]
        self.tune = WAVE_TUNING
        self.frame_s, self.hop_s, self.fine_step_s = FRAME_S, HOP_S, FINE_HOP / SR
        self.levels = Levels()
        self._floor: Dict[Tuple[str, str], float] = {}
        self._coarse_native: Dict[Tuple[str, str], np.ndarray] = {}

        def prepare(name: str, pcm: Pcm, channel: str) -> None:
            source = pcm.side if channel == "side" else pcm.mid
            rough = _decimate(source, COARSE_DIV)
            whole = pcm.side_rms if channel == "side" else pcm.mid_rms
            self._floor[(name, channel)] = LEVEL_FLOOR_SHARE * whole + 1.0
            if channel == "mid":
                self.levels.add(name, rough, pcm.mid_rms / np.sqrt(COARSE_DIV))
            else:
                self.levels.add_side(name, rough)
            self._coarse_native[(name, channel)] = level(
                rough, int(LEVEL_SPAN_S * COARSE_SR), LEVEL_FLOOR_SHARE * whole / np.sqrt(COARSE_DIV) + 0.5
            )

        # Each signal of each track by itself, side by side: over a film
        # this is a second of arithmetic on four arrays that share nothing.
        todo = [(name, pcm, channel) for name, pcm in (("video", video), ("dub", dub)) for channel in self.channels]
        with ThreadPoolExecutor(max_workers=len(todo)) as pool:
            for job in [pool.submit(prepare, *each) for each in todo]:
                job.result()
        self._coarse_dub: Dict[str, np.ndarray] = {}
        self.speed = 0.0
        self.set_speed(speed)

    # -- speed -------------------------------------------------------------

    def set_speed(self, speed: float) -> None:
        """Put the dub on the video's clock at this playback speed."""
        if abs(speed - self.speed) < 1e-12:
            return
        self.speed = self.levels.speed = float(speed)
        for channel in self.channels:
            native = self._coarse_native[("dub", channel)]
            if abs(speed - 1.0) < 1e-12:
                self._coarse_dub[channel] = native
            else:
                self._coarse_dub[channel] = _stretch(native, speed)

    @property
    def video_s(self) -> float:
        return self.video.duration_s

    @property
    def dub_s(self) -> float:
        """The dub's length on the video's clock."""
        return self.dub.duration_s * self.speed

    @property
    def frame_count(self) -> int:
        """Frames of the grid that lie wholly inside the video."""
        return max(0, (len(self._coarse_native[("video", self.channels[0])]) - FRAME) // HOP + 1)

    # -- reading -----------------------------------------------------------

    def _coarse(self, which: str, channel: str, start: int, length: int) -> np.ndarray:
        source = self._coarse_native[("video", channel)] if which == "video" else self._coarse_dub[channel]
        out = np.zeros(max(0, length), dtype=np.float32)
        lo, hi = max(0, start), min(len(source), start + length)
        if hi > lo:
            out[lo - start: hi - start] = source[lo:hi]
        return out

    def _fine(self, which: str, channel: str, first: float, length: int) -> np.ndarray:
        """``length`` samples at SR from sample ``first`` of the video's
        clock, levelled. ``first`` is whole for the video; the dub is read
        between its own samples where the speed or the lag puts it there."""
        if which == "video":
            raw = self.video.span(channel, int(first), length) * 32767.0
        elif abs(self.speed - 1.0) < 1e-12 and float(first).is_integer():
            raw = self.dub.span(channel, int(first), length) * 32767.0
        else:
            at = (first + np.arange(length, dtype=np.float64)) / self.speed
            base = int(np.floor(at[0])) - 1
            native = self.dub.span(channel, base, int(np.ceil(at[-1])) - base + 3) * 32767.0
            raw = np.interp(at - base, np.arange(len(native)), native).astype(np.float32)
        return level(raw, int(LEVEL_SPAN_S * SR), self._floor[(which, channel)])

    # -- measuring ---------------------------------------------------------

    def search(
        self, start_s: float, length_s: float, lag_lo_s: float, lag_hi_s: float,
        channel: Optional[str] = None, count: int = 3,
    ) -> List[Peak]:
        """The best places for the video's ``[start_s, start_s + length_s)``
        in the dub, among lags ``lag_lo_s`` to ``lag_hi_s``, at 2 kHz.

        Each channel is searched and the peaks pooled: the stereo
        difference hears through the dialogue where there is one, the full
        mix where there is not.
        """
        rate = COARSE_SR
        start = int(round(start_s * rate))
        width = int(round(length_s * rate))
        dub_len = len(self._coarse_dub[self.channels[0]])
        # Only where at least half the window lies on the dub.
        lo = max(int(np.floor(lag_lo_s * rate)), -start - width // 2)
        hi = min(int(np.ceil(lag_hi_s * rate)), dub_len - start - width // 2)
        if width < rate // 4 or hi <= lo:
            return []
        guard = max(1, int(PEAK_GUARD_S * rate))
        found: List[Peak] = []
        for name in ([channel] if channel else self.channels):
            template = self._coarse("video", name, start, width)
            if np.count_nonzero(template) < width // 4:
                continue
            signal = self._coarse("dub", name, start + lo, width + hi - lo)
            if np.count_nonzero(signal) < width // 4:
                continue
            curve = phat(taper(template), taper(signal, min(TAPER_SHARE, 0.25 * rate / len(signal))))
            sigma = _robust_sigma(curve)
            for index, value in top_peaks(curve, count, guard):
                exact = _parabola(np.abs(curve), index)
                found.append(Peak((lo + exact) / rate, abs(value) / sigma, 1.0 if value >= 0 else -1.0, name))
        found.sort(key=lambda p: -p.z)
        merged: List[Peak] = []
        for peak in found:
            if all(abs(peak.lag_s - kept.lag_s) > PEAK_GUARD_S for kept in merged):
                merged.append(peak)
        return merged[:count]

    def refine(
        self, start_s: float, length_s: float, lag_s: float, reach_s: float = 0.006,
        channel: Optional[str] = None,
    ) -> Optional[Peak]:
        """The exact lag of the video's ``[start_s, start_s + length_s)``
        within ``reach_s`` of ``lag_s``, at 16 kHz, or None when the
        waveforms do not agree there."""
        width = int(round(length_s * SR))
        reach = max(2, int(round(reach_s * SR)))
        if width < SR // 8:
            return None
        first = int(round(start_s * SR))
        centre = int(round(first + lag_s * SR))
        best: Optional[Peak] = None
        for name in ([channel] if channel else self.channels):
            template = self._fine("video", name, first, width)
            if not np.any(template):
                continue
            signal = self._fine("dub", name, centre - reach, width + 2 * reach)
            if not np.any(signal):
                continue
            curve = phat(taper(template), signal)
            if len(curve) < 3:
                continue
            magnitude = np.abs(curve)
            index = int(np.argmax(magnitude))
            if index == 0 or index == len(curve) - 1:
                continue
            # The floor of a search this narrow is mostly the peak's own
            # skirt; a transform of noise this long has a known one.
            sigma = 1.0 / np.sqrt(fast_size(len(signal)))
            peak = Peak(
                (centre - reach + _parabola(magnitude, index) - first) / SR,
                float(magnitude[index]) / sigma,
                1.0 if curve[index] >= 0 else -1.0,
                name,
            )
            if best is None or peak.z > best.z:
                best = peak
        return best

    def fine_search(self, start_s: float, length_s: float, lag_lo_s: float, lag_hi_s: float) -> Optional[Peak]:
        """The best place for the video's ``[start_s, start_s + length_s)``
        among lags ``lag_lo_s`` to ``lag_hi_s``, at 16 kHz.

        What ``search`` does at 2 kHz, where it is cheap enough to ask of
        every window of a film. Up here the whole spectrum is heard, and a
        bed too faint under the dialogue to show in the lowest kilohertz
        still shows above it. Dear -- a transform of the whole range at
        16 kHz -- so it is for the few windows nothing else has placed.
        Its ``z`` is in deviations of what a transform of noise that long
        gives at one lag; the tallest of its millions reaches five or six.
        """
        width = int(round(length_s * SR))
        first = int(round(start_s * SR))
        lo = int(np.floor(lag_lo_s * SR))
        hi = int(np.ceil(lag_hi_s * SR))
        if width < SR or hi <= lo:
            return None
        best: Optional[Peak] = None
        for name in self.channels:
            template = self._fine("video", name, first, width)
            if not np.any(template):
                continue
            signal = self._fine("dub", name, first + lo, width + hi - lo)
            if not np.any(signal):
                continue
            curve = phat(taper(template), signal)
            magnitude = np.abs(curve)
            index = int(np.argmax(magnitude))
            sigma = 1.0 / np.sqrt(fast_size(len(signal)))
            peak = Peak(
                (lo + _parabola(magnitude, index)) / SR, float(magnitude[index]) / sigma,
                1.0 if curve[index] >= 0 else -1.0, name,
            )
            if best is None or peak.z > best.z:
                best = peak
        return best

    def frames(self, lag_s: float, first: int, count: int, spread: float = 0.0) -> np.ndarray:
        """How strongly each frame ``first`` .. ``first + count - 1`` of the
        grid is in the dub at ``lag_s``: one row per channel (in
        ``self.channels`` order), signed, about +-1 where the tracks share
        nothing and tens where they share the recording."""
        exact = lag_s * COARSE_SR
        shift = int(round(exact))
        length = (count - 1) * HOP + FRAME
        out = np.zeros((len(self.channels), count), dtype=np.float32)
        for row, name in enumerate(self.channels):
            a = self._coarse("video", name, first * HOP, length)
            b = self._coarse("dub", name, first * HOP + shift, length)
            out[row] = frame_agreement(a, b, FRAME, HOP, exact - shift, spread)
        return out

    def fine_frames(self, start_s: float, count: int, lag_s: float) -> Tuple[np.ndarray, np.ndarray]:
        """The same at 16 kHz in 32 ms frames every 4 ms from ``start_s``,
        for placing an edge: (centre time of each frame, one row per
        channel)."""
        first = int(round(start_s * SR))
        length = (count - 1) * FINE_HOP + FINE_FRAME
        exact = first + lag_s * SR
        whole = float(np.round(exact)) if abs(self.speed - 1.0) < 1e-12 else exact
        out = np.zeros((len(self.channels), count), dtype=np.float32)
        for row, name in enumerate(self.channels):
            a = self._fine("video", name, first, length)
            b = self._fine("dub", name, whole, length)
            out[row] = frame_agreement(a, b, FINE_FRAME, FINE_HOP, exact - whole)
        centres = (first + np.arange(count) * FINE_HOP + FINE_FRAME / 2) / SR
        return centres, out
