from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence, Tuple

import numpy as np

GRAVITY = 9.80665

IX, IY, IV, IPSI, IA, IOMEGA = range(6)
STATE_DIM = 6


@dataclass(frozen=True)
class VehicleParams:
    dt: float
    l_f: float
    l_r: float
    mu_tire: float
    omega_max: float
    speed_min: float
    speed_max: float
    max_steer_rad: float
    accel_gain: float
    brake_gain: float

    @property
    def wheelbase(self) -> float:
        return self.l_f + self.l_r

    def __post_init__(self) -> None:
        if self.dt <= 0:
            raise ValueError("dt must be positive")
        if self.wheelbase <= 0:
            raise ValueError("wheelbase must be positive")
        if self.speed_min > self.speed_max:
            raise ValueError("speed_min exceeds speed_max")
        if self.accel_gain <= 0 or self.brake_gain <= 0:
            raise ValueError("accel_gain and brake_gain must be positive")


def wrap_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def circular_mean(angles: Sequence[float]) -> float:
    angles = np.asarray(angles, dtype=float)
    return math.atan2(float(np.sin(angles).mean()), float(np.cos(angles).mean()))


def process(x: np.ndarray, p: VehicleParams) -> np.ndarray:
    xk, yk, v, psi, a, omega = (float(t) for t in x[:STATE_DIM])

    if abs(v) < 1e-3:
        omega_eff = 0.0
    else:
        friction_cap = p.mu_tire * GRAVITY / max(v, 0.1)
        cap = min(p.omega_max, friction_cap)
        omega_eff = max(-cap, min(omega, cap))

    if abs(v) < 1e-3:
        beta = 0.0
    else:
        beta = math.asin(max(-1.0, min(omega_eff * p.l_r / v, 1.0)))

    return np.array([
        xk + v * math.cos(psi + beta) * p.dt,
        yk + v * math.sin(psi + beta) * p.dt,
        max(0.0, min(v + a * p.dt, p.speed_max)),
        float(wrap_angle(psi + omega_eff * p.dt)),
        a,
        omega_eff,
    ], dtype=float)


def measurement(x: np.ndarray, channels: Sequence[str]) -> np.ndarray:
    out = []
    for name in channels:
        if name == "position_x":
            out.append(x[IX])
        elif name == "position_y":
            out.append(x[IY])
        elif name == "speed":
            out.append(x[IV])
        elif name == "heading":
            out.append(x[IPSI])
        elif name == "accel_x":
            out.append(x[IA])
        elif name == "yaw_rate":
            out.append(x[IOMEGA])
        else:
            raise ValueError("unknown channel %r" % (name,))
    return np.asarray(out, dtype=float)


def heading_channel_index(channels: Sequence[str]) -> int:
    try:
        return list(channels).index("heading")
    except ValueError:
        return -1


def controls_to_commands(steer: float, throttle: float, brake: float,
                         speed: float, p: VehicleParams) -> Tuple[float, float]:
    s = float(np.clip(steer, -1.0, 1.0))
    t = float(np.clip(throttle, 0.0, 1.0))
    b = float(np.clip(brake, 0.0, 1.0))
    delta = s * p.max_steer_rad
    accel_cmd = p.accel_gain * t - p.brake_gain * b
    yaw_cmd = (speed / max(p.wheelbase, 1e-6)) * math.tan(delta)
    return accel_cmd, yaw_cmd


def controls_from_state(x: np.ndarray, p: VehicleParams
                        ) -> Tuple[float, float, float]:
    speed = float(max(x[IV], 0.1))
    accel_des = float(x[IA])
    yaw_des = float(x[IOMEGA])

    if accel_des >= 0.0:
        throttle = float(np.clip(accel_des / p.accel_gain, 0.0, 1.0))
        brake = 0.0
    else:
        throttle = 0.0
        brake = float(np.clip(-accel_des / p.brake_gain, 0.0, 1.0))

    if abs(speed) < 0.2 or abs(yaw_des) < 1e-4:
        steer = 0.0
    else:
        delta_des = math.atan2(yaw_des * p.wheelbase, speed)
        steer = float(np.clip(delta_des / p.max_steer_rad, -1.0, 1.0))

    return steer, throttle, brake
