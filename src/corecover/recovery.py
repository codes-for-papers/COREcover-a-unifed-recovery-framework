from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np


def clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


class FirstOrderFilter:

    def __init__(self, tau: float, dt: float, init: float = 0.0):
        self.alpha = dt / max(tau + dt, 1e-9)
        self.y = init

    def step(self, x: float) -> float:
        self.y += self.alpha * (x - self.y)
        return self.y


class RateLimiter:

    def __init__(self, max_rate_per_sec: float, dt: float, init: float = 0.0):
        self.max_delta = max_rate_per_sec * dt
        self.y = init

    def step(self, x: float) -> float:
        self.y += clamp(x - self.y, -self.max_delta, self.max_delta)
        return self.y


class AntiWindupPID:

    def __init__(self, kp: float, ki: float, kd: float, dt: float,
                 u_min: float, u_max: float):
        self.kp, self.ki, self.kd, self.dt = kp, ki, kd, dt
        self.u_min, self.u_max = u_min, u_max
        self.integral = 0.0
        self.previous: Optional[float] = None

    def step(self, target: float, actual: float) -> float:
        error = target - actual
        derivative = 0.0 if self.previous is None else (
            (error - self.previous) / self.dt)
        self.previous = error
        raw = (self.kp * error
               + self.ki * (self.integral + error * self.dt)
               + self.kd * derivative)
        out = clamp(raw, self.u_min, self.u_max)
        if out == raw:
            self.integral += error * self.dt
        return out


@dataclass
class Reference:
    positions: np.ndarray
    speeds: Optional[np.ndarray]
    k_on: int
    k_act: int
    first: int
    last: int
    n_replaced: int


def build_reference(own_positions: np.ndarray,
                    own_speeds: np.ndarray,
                    estimate_rows: Sequence[int],
                    estimate_positions: np.ndarray,
                    estimate_speeds: Optional[np.ndarray],
                    k_on: int,
                    k_act: int,
                    use_estimated_speed: bool = False) -> Reference:
    own_positions = np.asarray(own_positions, dtype=float)
    own_speeds = np.asarray(own_speeds, dtype=float)
    rows = np.asarray(estimate_rows, dtype=int)
    est_xy = np.asarray(estimate_positions, dtype=float)

    if rows.size < 2:
        raise ValueError("need at least two estimated rows")
    if est_xy.shape != (rows.size, 2):
        raise ValueError("estimate_positions must have shape (%d, 2)"
                         % rows.size)

    first, last = int(rows[0]), int(rows[-1])
    last = min(last, len(own_positions) - 1)
    if first > last:
        raise ValueError("the estimated span lies past the end of the log")

    positions = own_positions[:last + 1].copy()
    speeds = own_speeds[:last + 1].copy()

    replaced = 0
    for j, row in enumerate(rows):
        if row < 0 or row > last:
            continue
        positions[row] = est_xy[j]
        if use_estimated_speed and estimate_speeds is not None:
            speeds[row] = float(estimate_speeds[j])
        replaced += 1

    span = last - first + 1
    if replaced != span:
        raise ValueError("estimate covers %d of %d rows in [%d, %d]"
                         % (replaced, span, first, last))

    return Reference(positions=positions,
                     speeds=speeds if use_estimated_speed else None,
                     k_on=int(k_on), k_act=int(k_act),
                     first=first, last=last, n_replaced=replaced)


def build_path(positions: np.ndarray, min_step: float = 1e-3
               ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw = np.asarray(positions, dtype=float)
    if len(raw) < 2:
        raise ValueError("need at least two path points")
    keep = np.ones(len(raw), dtype=bool)
    keep[1:] = np.linalg.norm(raw[1:] - raw[:-1], axis=1) > min_step
    pts = raw[keep]
    steps = np.r_[0.0, np.linalg.norm(pts[1:] - pts[:-1], axis=1)]
    return pts, np.cumsum(steps), np.nonzero(keep)[0]


def speed_from_path(arc_length: np.ndarray, orig_idx: np.ndarray, dt: float,
                    smooth_rows: int, accel_max: float) -> np.ndarray:
    n = len(arc_length)
    v = np.zeros(n, dtype=float)
    if n < 2:
        return v

    row_gap = np.diff(np.asarray(orig_idx, dtype=float))
    row_gap[row_gap < 1.0] = 1.0
    v[1:] = np.diff(arc_length) / (row_gap * dt)
    v[0] = v[1]

    w = max(1, int(smooth_rows))
    if w > 1:
        kernel = np.ones(w) / float(w)
        padded = np.r_[np.repeat(v[0], w // 2), v, np.repeat(v[-1], w // 2)]
        v = np.convolve(padded, kernel, "same")[w // 2:w // 2 + n]

    if accel_max and accel_max > 0:
        for i in range(1, n):
            limit = accel_max * dt * max(1.0, row_gap[i - 1])
            delta = v[i] - v[i - 1]
            if delta > limit:
                v[i] = v[i - 1] + limit
            elif delta < -limit:
                v[i] = v[i - 1] - limit
    return v


@dataclass(frozen=True)
class ControllerConfig:
    dt: float
    lateral_kp: float
    lateral_ki: float
    lateral_kd: float
    long_kp: float
    long_ki: float
    long_kd: float
    lookahead_base: float
    lookahead_gain: float
    steer_tau: float
    steer_rate_limit: float
    steer_limit: float
    anchor_mode: str
    max_lead: float

    def __post_init__(self) -> None:
        if self.anchor_mode not in ("row", "project", "clamp"):
            raise ValueError("anchor_mode must be row, project or clamp")
        if self.dt <= 0:
            raise ValueError("dt must be positive")


class RecoveryController:

    def __init__(self, path: np.ndarray, arc_length: np.ndarray,
                 speed_setpoint: np.ndarray, cfg: ControllerConfig):
        self.path = np.asarray(path, dtype=float)
        self.arc = np.asarray(arc_length, dtype=float)
        self.speed_setpoint = np.asarray(speed_setpoint, dtype=float)
        self.cfg = cfg
        self.anchor = 0

        self.lateral = AntiWindupPID(cfg.lateral_kp, cfg.lateral_ki,
                                     cfg.lateral_kd, cfg.dt,
                                     -cfg.steer_limit, cfg.steer_limit)
        self.longitudinal = AntiWindupPID(cfg.long_kp, cfg.long_ki,
                                          cfg.long_kd, cfg.dt, -1.0, 1.0)
        self.steer_filter = FirstOrderFilter(cfg.steer_tau, cfg.dt)
        self.steer_rate = RateLimiter(cfg.steer_rate_limit, cfg.dt)

    def nearest_index(self, position: np.ndarray, search_back: int = 0
                      ) -> int:
        lo = max(0, self.anchor - search_back)
        d = np.linalg.norm(self.path[lo:] - np.asarray(position, float), axis=1)
        return lo + int(np.argmin(d))

    def lookahead_point(self, anchor: int, speed: float) -> np.ndarray:
        distance = self.cfg.lookahead_base + self.cfg.lookahead_gain * max(
            0.0, speed)
        target_s = self.arc[anchor] + distance
        idx = int(np.searchsorted(self.arc, target_s))
        return self.path[min(idx, len(self.path) - 1)]

    def step(self, position: np.ndarray, heading: float, speed: float,
             row_anchor: Optional[int] = None
             ) -> Tuple[float, float, float, dict]:
        cfg = self.cfg
        near = self.nearest_index(position)

        if cfg.anchor_mode == "row":
            if row_anchor is None:
                raise ValueError("anchor_mode 'row' needs row_anchor")
            self.anchor = int(np.clip(row_anchor, 0, len(self.arc) - 1))
        elif cfg.anchor_mode == "project":
            self.anchor = near
        else:
            lead = self.arc[self.anchor] - self.arc[near]
            if lead > cfg.max_lead:
                pass
            else:
                self.anchor = max(self.anchor, near)

        anchor = self.anchor
        target = self.lookahead_point(anchor, speed)

        delta = target - np.asarray(position, dtype=float)
        bearing = float(np.arctan2(delta[1], delta[0]))
        error = float((bearing - heading + np.pi) % (2 * np.pi) - np.pi)
        raw_steer = self.lateral.step(error, 0.0)
        steer = self.steer_rate.step(self.steer_filter.step(raw_steer))
        steer = clamp(steer, -cfg.steer_limit, cfg.steer_limit)

        target_speed = float(self.speed_setpoint[anchor])
        command = self.longitudinal.step(target_speed, speed)
        throttle = max(0.0, command)
        brake = max(0.0, -command)

        lag = float(self.arc[anchor] - self.arc[min(near, len(self.arc) - 1)])
        return steer, throttle, brake, {
            "anchor": anchor,
            "nearest": near,
            "heading_error": error,
            "target_speed": target_speed,
            "along_track_lag": lag,
        }
