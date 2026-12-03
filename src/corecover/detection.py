from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.stats import pearsonr


@dataclass(frozen=True)
class DetectorConfig:
    embedding: int
    corr_window: int
    corr_step: int
    ewma_lambda: float
    threshold_pct: float
    kle_mode: int = 0

    def __post_init__(self) -> None:
        if self.embedding < 2:
            raise ValueError("embedding must be at least 2")
        if self.corr_window < 2:
            raise ValueError("corr_window must be at least 2")
        if self.corr_step < 1:
            raise ValueError("corr_step must be at least 1")
        if not 0.0 < self.ewma_lambda <= 1.0:
            raise ValueError("ewma_lambda must lie in (0, 1]")
        if self.kle_mode < 0:
            raise ValueError("kle_mode must be non-negative")


ChannelPair = Callable[[object], Tuple[np.ndarray, np.ndarray]]


def delay_embedding(series: np.ndarray, window: int) -> np.ndarray:
    series = np.asarray(series, dtype=float)
    n = len(series)
    if n <= window:
        raise ValueError("series of length %d is too short for embedding %d"
                         % (n, window))
    return np.array([series[i:n - window + i] for i in range(window)]).T


def fit_basis(series: np.ndarray, window: int) -> Tuple[np.ndarray, np.ndarray]:
    embedded = delay_embedding(series, window)
    mean_vec = np.mean(embedded, axis=0, keepdims=True)
    covariance = np.cov(embedded - mean_vec, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(covariance)
    return eigvecs[:, np.argsort(-eigvals)], mean_vec


def project(series: np.ndarray, eigvecs: np.ndarray, mean_vec: np.ndarray,
            window: int, quad_order: int = 41) -> np.ndarray:
    embedded = delay_embedding(series, window)
    centered = embedded - mean_vec
    nodes, weights = leggauss(quad_order)
    nodes = 0.5 * (nodes + 1.0) * (window - 1)
    weights = 0.5 * (window - 1) * weights
    grid = np.arange(window)
    sample = np.array([np.interp(nodes, grid, centered[i])
                       for i in range(centered.shape[0])])
    basis = np.array([np.interp(nodes, grid, eigvecs[:, i])
                      for i in range(eigvecs.shape[1])])
    kernel = (weights[None, None, :] * sample[:, None, :] * basis[None, :, :])
    return np.sum(kernel, axis=-1)


def fisher_z_stream(coef_a: np.ndarray, coef_b: np.ndarray,
                    cfg: DetectorConfig) -> np.ndarray:
    mode = cfg.kle_mode
    out: List[float] = []
    last = len(coef_a) - cfg.corr_window + 1
    for start in range(0, last, cfg.corr_step):
        r, _ = pearsonr(coef_a[start:start + cfg.corr_window, mode],
                        coef_b[start:start + cfg.corr_window, mode])
        if np.isfinite(r):
            out.append(abs(math.atanh(float(np.clip(r, -1 + 1e-6, 1 - 1e-6)))))
        else:
            out.append(float("nan"))
    return np.asarray(out, dtype=float)


@dataclass
class DetectorModel:
    cfg: DetectorConfig
    basis_a: np.ndarray
    mean_a: np.ndarray
    basis_b: np.ndarray
    mean_b: np.ndarray
    center: float
    scale_ewma: float
    threshold: float
    n_train_traces: int
    n_train_samples: int

    def save(self, path: str) -> None:
        np.savez(path, basis_a=self.basis_a, mean_a=self.mean_a,
                 basis_b=self.basis_b, mean_b=self.mean_b,
                 center=self.center, scale_ewma=self.scale_ewma,
                 threshold=self.threshold,
                 n_train_traces=self.n_train_traces,
                 n_train_samples=self.n_train_samples,
                 embedding=self.cfg.embedding,
                 corr_window=self.cfg.corr_window,
                 corr_step=self.cfg.corr_step,
                 ewma_lambda=self.cfg.ewma_lambda,
                 threshold_pct=self.cfg.threshold_pct,
                 kle_mode=self.cfg.kle_mode)

    @staticmethod
    def load(path: str) -> "DetectorModel":
        z = np.load(path, allow_pickle=False)
        cfg = DetectorConfig(embedding=int(z["embedding"]),
                             corr_window=int(z["corr_window"]),
                             corr_step=int(z["corr_step"]),
                             ewma_lambda=float(z["ewma_lambda"]),
                             threshold_pct=float(z["threshold_pct"]),
                             kle_mode=int(z["kle_mode"]))
        return DetectorModel(cfg=cfg,
                             basis_a=z["basis_a"], mean_a=z["mean_a"],
                             basis_b=z["basis_b"], mean_b=z["mean_b"],
                             center=float(z["center"]),
                             scale_ewma=float(z["scale_ewma"]),
                             threshold=float(z["threshold"]),
                             n_train_traces=int(z["n_train_traces"]),
                             n_train_samples=int(z["n_train_samples"]))


def _ewma_scores(z_stream: np.ndarray, center: float, scale_ewma: float,
                 lam: float) -> np.ndarray:
    scores = np.zeros(len(z_stream), dtype=float)
    state = center
    for i, z in enumerate(z_stream):
        if np.isfinite(z):
            state = lam * float(z) + (1.0 - lam) * state
            scores[i] = abs(state - center) / (scale_ewma + 1e-12)
        else:
            scores[i] = 0.0
    return scores


def fit(benign_traces: Sequence[object], pair: ChannelPair,
        cfg: DetectorConfig) -> DetectorModel:
    if not benign_traces:
        raise ValueError("no benign training trace supplied")

    parts_a, parts_b = [], []
    for trace in benign_traces:
        a, b = pair(trace)
        n = min(len(a), len(b))
        parts_a.append(np.asarray(a[:n], dtype=float))
        parts_b.append(np.asarray(b[:n], dtype=float))
    series_a = np.concatenate(parts_a)
    series_b = np.concatenate(parts_b)

    basis_a, mean_a = fit_basis(series_a, cfg.embedding)
    basis_b, mean_b = fit_basis(series_b, cfg.embedding)
    coef_a = project(series_a, basis_a, mean_a, cfg.embedding)
    coef_b = project(series_b, basis_b, mean_b, cfg.embedding)

    z_stream = fisher_z_stream(coef_a, coef_b, cfg)
    finite = z_stream[np.isfinite(z_stream)]
    if finite.size < 10:
        raise ValueError("only %d finite training windows" % finite.size)

    center = float(np.median(finite))
    mad = float(np.median(np.abs(finite - center)))
    scale = 1.4826 * mad
    if not np.isfinite(scale) or scale <= 1e-12:
        scale = float(np.std(finite, ddof=1) + 1e-12)
    lam = cfg.ewma_lambda
    scale_ewma = float(math.sqrt(lam / (2.0 - lam)) * scale)

    scores = _ewma_scores(z_stream, center, scale_ewma, lam)
    scores = scores[np.isfinite(z_stream)]
    threshold = float(np.percentile(scores, cfg.threshold_pct))

    return DetectorModel(cfg=cfg, basis_a=basis_a, mean_a=mean_a,
                         basis_b=basis_b, mean_b=mean_b,
                         center=center, scale_ewma=scale_ewma,
                         threshold=threshold,
                         n_train_traces=len(benign_traces),
                         n_train_samples=int(len(series_a)))


@dataclass
class Alarm:
    raised: bool
    n_windows: int
    peak_score: float
    window_index: Optional[int] = None
    raw_first: Optional[int] = None
    raw_last: Optional[int] = None
    k_on: Optional[int] = None
    score: Optional[float] = None


def detect(trace: object, pair: ChannelPair, model: DetectorModel) -> Alarm:
    cfg = model.cfg
    a, b = pair(trace)
    n = min(len(a), len(b))
    series_a = np.asarray(a[:n], dtype=float)
    series_b = np.asarray(b[:n], dtype=float)

    if n < cfg.embedding + cfg.corr_window:
        return Alarm(raised=False, n_windows=0, peak_score=0.0)

    coef_a = project(series_a, model.basis_a, model.mean_a, cfg.embedding)
    coef_b = project(series_b, model.basis_b, model.mean_b, cfg.embedding)

    lam = cfg.ewma_lambda
    state = model.center
    peak = 0.0
    hit: Optional[Alarm] = None
    n_windows = 0

    last = len(coef_a) - cfg.corr_window + 1
    for start in range(0, last, cfg.corr_step):
        r, _ = pearsonr(coef_a[start:start + cfg.corr_window, cfg.kle_mode],
                        coef_b[start:start + cfg.corr_window, cfg.kle_mode])
        n_windows += 1
        if np.isfinite(r):
            z = abs(math.atanh(float(np.clip(r, -1 + 1e-6, 1 - 1e-6))))
            state = lam * z + (1.0 - lam) * state
            score = abs(state - model.center) / (model.scale_ewma + 1e-12)
        else:
            score = 0.0
        peak = max(peak, score)

        if hit is None and score >= model.threshold:
            hit = Alarm(raised=True, n_windows=n_windows, peak_score=peak,
                        window_index=n_windows - 1,
                        raw_first=int(start),
                        raw_last=int(start + cfg.corr_window - 1
                                     + cfg.embedding - 1),
                        k_on=int(max(0, start - cfg.corr_step)),
                        score=float(score))

    if hit is not None:
        hit.peak_score = peak
        hit.n_windows = n_windows
        return hit
    return Alarm(raised=False, n_windows=n_windows, peak_score=peak)


class DetectorBank:

    def __init__(self, members: Dict[str, Tuple[ChannelPair, DetectorConfig]]):
        if not members:
            raise ValueError("a bank needs at least one member")
        self.members = dict(members)
        self.models: Dict[str, DetectorModel] = {}

    def fit(self, benign_traces: Sequence[object]) -> "DetectorBank":
        for name, (pair, cfg) in self.members.items():
            if cfg.threshold_pct > 100.0:
                continue
            self.models[name] = fit(benign_traces, pair, cfg)
        return self

    def detect(self, trace: object) -> Tuple[Optional[str], Alarm,
                                             Dict[str, Alarm]]:
        per_member: Dict[str, Alarm] = {}
        best_name, best = None, None
        for name, model in self.models.items():
            pair, _ = self.members[name]
            alarm = detect(trace, pair, model)
            per_member[name] = alarm
            if alarm.raised and (best is None or alarm.raw_last < best.raw_last):
                best_name, best = name, alarm
        if best is None:
            peak = max((a.peak_score for a in per_member.values()), default=0.0)
            n_win = max((a.n_windows for a in per_member.values()), default=0)
            return None, Alarm(raised=False, n_windows=n_win,
                               peak_score=peak), per_member
        return best_name, best, per_member

    def trace_score(self, trace: object) -> float:
        _, _, per_member = self.detect(trace)
        return max((a.peak_score for a in per_member.values()), default=0.0)
