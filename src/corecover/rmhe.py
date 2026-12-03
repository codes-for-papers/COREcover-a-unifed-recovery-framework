from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import least_squares

from .vehicle_model import (IA, IOMEGA, IPSI, IV, STATE_DIM, VehicleParams,
                            circular_mean, controls_from_state,
                            controls_to_commands, heading_channel_index,
                            measurement, process, wrap_angle)


@dataclass(frozen=True)
class RMHEWeights:
    arrival: np.ndarray
    process: np.ndarray
    measurement: np.ndarray
    control: np.ndarray
    sparsity: np.ndarray
    scale_trusted: float
    scale_untrusted: float

    def __post_init__(self) -> None:
        if len(self.arrival) != STATE_DIM or len(self.process) != STATE_DIM:
            raise ValueError("arrival and process weights must have length %d"
                             % STATE_DIM)
        if len(self.control) != 2:
            raise ValueError("control weight must have length 2")
        if len(self.measurement) != len(self.sparsity):
            raise ValueError("measurement and sparsity weights must agree")
        if self.scale_untrusted > self.scale_trusted:
            raise ValueError("scale_untrusted must not exceed scale_trusted")


@dataclass(frozen=True)
class RMHEConfig:
    window_n: int
    max_nfev: int
    eval_limit: int
    tol: float
    huber_scale: float
    prior_smooth: int
    prior_lag: int

    def __post_init__(self) -> None:
        if self.window_n < 2:
            raise ValueError("window_n must be at least 2")
        if self.max_nfev < 1 or self.eval_limit < 1:
            raise ValueError("max_nfev and eval_limit must be positive")
        if self.prior_smooth < 1:
            raise ValueError("prior_smooth must be at least 1")


@dataclass
class WindowSolution:
    states: np.ndarray
    attacks: np.ndarray
    nfev: int
    truncated: bool
    status: Optional[int] = None
    message: Optional[str] = None

    @property
    def converged(self) -> bool:
        return (not self.truncated) and self.status is not None and self.status > 0


class _EvalLimitReached(RuntimeError):
    pass


def solve_window(prior_state: np.ndarray,
                 observations: np.ndarray,
                 controls: np.ndarray,
                 trusted_mask: np.ndarray,
                 channels: Sequence[str],
                 params: VehicleParams,
                 weights: RMHEWeights,
                 cfg: RMHEConfig,
                 z_init: Optional[np.ndarray] = None,
                 terminal_box: Optional[Tuple[float, float, float, float]] = None,
                 terminal_heading: Optional[Tuple[float, float]] = None,
                 solver: Callable = least_squares) -> WindowSolution:
    n = len(observations)
    ny = observations.shape[1]
    if controls.shape != (n, 3):
        raise ValueError("controls must have shape (%d, 3)" % n)
    if trusted_mask.shape != (n,):
        raise ValueError("trusted_mask must have shape (%d,)" % n)
    if len(channels) != ny:
        raise ValueError("channels names %d columns, observations have %d"
                         % (len(channels), ny))

    n_state = (n + 1) * STATE_DIM
    n_attack = n * ny

    def unpack(z):
        return (z[:n_state].reshape(n + 1, STATE_DIM),
                z[n_state:n_state + n_attack].reshape(n, ny))

    if z_init is not None and z_init.size == n_state + n_attack:
        z0 = np.asarray(z_init, dtype=float).copy()
    else:
        seq = [np.asarray(prior_state, dtype=float).copy()]
        try:
            idx_accel = list(channels).index("accel_x")
        except ValueError:
            idx_accel = None
        try:
            idx_yaw = list(channels).index("yaw_rate")
        except ValueError:
            idx_yaw = None

        for k in range(n):
            xk = seq[-1].copy()
            if idx_accel is not None:
                xk[IA] = float(observations[k, idx_accel])
            if idx_yaw is not None:
                xk[IOMEGA] = float(observations[k, idx_yaw])
            if trusted_mask[k] > 0.5:
                steer, throttle, brake = (float(t) for t in controls[k])
            else:
                steer, throttle, brake = controls_from_state(xk, params)
            accel_cmd, yaw_cmd = controls_to_commands(
                steer, throttle, brake, float(xk[IV]), params)
            xk[IA], xk[IOMEGA] = accel_cmd, yaw_cmd

            nxt = process(xk, params)
            nxt[IPSI] = wrap_angle(nxt[IPSI])
            nxt[IV] = np.clip(nxt[IV], params.speed_min, params.speed_max)
            nxt[IOMEGA] = np.clip(nxt[IOMEGA], -params.omega_max,
                                  params.omega_max)
            seq.append(nxt)

        states0 = np.asarray(seq, dtype=float)
        states0[:, IPSI] = wrap_angle(states0[:, IPSI])
        states0[:, IV] = np.clip(states0[:, IV], params.speed_min,
                                 params.speed_max)
        states0[:, IOMEGA] = np.clip(states0[:, IOMEGA], -params.omega_max,
                                     params.omega_max)
        z0 = np.concatenate([states0.reshape(-1), np.zeros(n_attack)])

    w_arrival = np.sqrt(np.asarray(weights.arrival, dtype=float))
    w_process = np.sqrt(np.asarray(weights.process, dtype=float))
    w_meas = np.sqrt(np.asarray(weights.measurement, dtype=float))
    w_control = np.sqrt(np.asarray(weights.control, dtype=float))
    w_sparse = np.sqrt(np.asarray(weights.sparsity, dtype=float))
    w_sparse_trusted = weights.scale_trusted * w_sparse
    w_sparse_untrusted = weights.scale_untrusted * w_sparse

    i_heading = heading_channel_index(channels)
    prior = np.asarray(prior_state, dtype=float)

    counter = {"n": 0}
    last_z = {"z": z0.copy()}

    def residual(z):
        if getattr(residual, "count_evals", True):
            counter["n"] += 1
            last_z["z"] = np.asarray(z, dtype=float).copy()
            if counter["n"] > cfg.eval_limit:
                raise _EvalLimitReached()

        states, attacks = unpack(z)
        blocks: List[np.ndarray] = [w_arrival * (states[0] - prior)]

        for k in range(n):
            speed_k = float(states[k][IV])
            if trusted_mask[k] > 0.5:
                steer, throttle, brake = (float(t) for t in controls[k])
            else:
                steer, throttle, brake = controls_from_state(states[k], params)
            accel_cmd, yaw_cmd = controls_to_commands(
                steer, throttle, brake, speed_k, params)

            driven = states[k].copy()
            driven[IA] = accel_cmd
            driven[IOMEGA] = yaw_cmd
            blocks.append(w_process * (states[k + 1] - process(driven, params)))

            predicted = measurement(states[k + 1], channels)
            err = observations[k] - predicted - attacks[k]
            if 0 <= i_heading < len(err):
                err[i_heading] = wrap_angle(err[i_heading])
            blocks.append(w_meas * err)

            if trusted_mask[k] > 0.5:
                blocks.append(w_control * np.array(
                    [states[k][IA] - accel_cmd,
                     states[k][IOMEGA] - yaw_cmd], dtype=float))
                blocks.append(w_sparse_trusted * attacks[k])
            else:
                blocks.append(w_sparse_untrusted * attacks[k])

        return np.concatenate([b.ravel() for b in blocks])

    residual.count_evals = True

    lb = np.full(n_state + n_attack, -np.inf)
    ub = np.full(n_state + n_attack, np.inf)
    for k in range(n + 1):
        base = k * STATE_DIM
        lb[base + IV], ub[base + IV] = params.speed_min, params.speed_max
        lb[base + IPSI], ub[base + IPSI] = -np.pi, np.pi
        lb[base + IOMEGA] = -params.omega_max
        ub[base + IOMEGA] = params.omega_max

    if terminal_box is not None:
        base = n * STATE_DIM
        x_min, x_max, y_min, y_max = terminal_box
        lb[base + 0], ub[base + 0] = x_min, x_max
        lb[base + 1], ub[base + 1] = y_min, y_max
    if terminal_heading is not None:
        base = n * STATE_DIM
        psi_min, psi_max = terminal_heading
        lb[base + IPSI] = max(-np.pi, psi_min)
        ub[base + IPSI] = min(np.pi, psi_max)

    z0 = np.clip(z0, lb, ub)

    try:
        sol = solver(residual, z0, method="trf", bounds=(lb, ub),
                     loss="huber", f_scale=cfg.huber_scale,
                     max_nfev=cfg.max_nfev, ftol=cfg.tol, xtol=cfg.tol,
                     gtol=cfg.tol, verbose=0)
        states, attacks = unpack(np.asarray(sol.x, dtype=float))
        return WindowSolution(states=states, attacks=attacks,
                              nfev=int(getattr(sol, "nfev", counter["n"])),
                              truncated=False,
                              status=int(getattr(sol, "status", 0)),
                              message=str(getattr(sol, "message", "")))
    except _EvalLimitReached:
        states, attacks = unpack(last_z["z"])
        return WindowSolution(states=states, attacks=attacks,
                              nfev=counter["n"], truncated=True)


def robust_prior(state_rows: np.ndarray) -> np.ndarray:
    rows = np.asarray(state_rows, dtype=float)
    if rows.ndim == 1:
        rows = rows[None, :]
    out = np.median(rows, axis=0)
    out[IPSI] = circular_mean(rows[:, IPSI])
    return out


@dataclass
class RecedingResult:
    indices: List[int]
    states: np.ndarray
    attack_l1: np.ndarray
    solve_times: np.ndarray
    truncated: int
    n_windows: int

    @property
    def truncation_rate(self) -> float:
        return float(self.truncated) / max(1, self.n_windows)


def run_receding(state_rows: np.ndarray,
                 observations: np.ndarray,
                 controls: np.ndarray,
                 trusted_until: int,
                 start_idx: int,
                 end_idx: int,
                 channels: Sequence[str],
                 params: VehicleParams,
                 weights: RMHEWeights,
                 cfg: RMHEConfig,
                 terminal_box: Optional[Tuple[float, float, float, float]] = None,
                 terminal_heading: Optional[Tuple[float, float]] = None,
                 solver: Callable = least_squares,
                 progress: Optional[Callable[[int, int], None]] = None
                 ) -> RecedingResult:
    if cfg.window_n > end_idx - start_idx + cfg.window_n:
        raise ValueError("window_n exceeds the available history")

    first_t = start_idx + cfg.window_n - 1
    if first_t >= end_idx:
        raise ValueError("no row has %d measurements of history before %d"
                         % (cfg.window_n, end_idx))

    indices: List[int] = []
    states_out: List[np.ndarray] = []
    attack_l1: List[float] = []
    times: List[float] = []
    truncated = 0

    previous: Optional[WindowSolution] = None

    for t in range(first_t, end_idx):
        lo = t - cfg.window_n + 1
        hi = t + 1
        obs_w = np.asarray(observations[lo:hi], dtype=float)
        ctl_w = np.asarray(controls[lo:hi], dtype=float)
        mask_w = (np.arange(lo, hi) <= trusted_until).astype(float)

        if previous is None:
            anchor = max(0, lo - cfg.prior_lag)
            low = max(0, anchor - (cfg.prior_smooth - 1))
            prior = robust_prior(state_rows[low:anchor + 1])
            z_init = None
        else:
            prior = previous.states[1].copy()
            prior[IPSI] = wrap_angle(prior[IPSI])
            prior[IV] = np.clip(prior[IV], params.speed_min, params.speed_max)
            prior[IOMEGA] = np.clip(prior[IOMEGA], -params.omega_max,
                                    params.omega_max)

            shifted = previous.states[1:].copy()
            shifted = np.vstack([shifted, process(shifted[-1], params)])
            shifted[:, IPSI] = wrap_angle(shifted[:, IPSI])
            shifted[:, IV] = np.clip(shifted[:, IV], params.speed_min,
                                     params.speed_max)
            shifted[:, IOMEGA] = np.clip(shifted[:, IOMEGA], -params.omega_max,
                                         params.omega_max)
            atk = previous.attacks[1:].copy()
            while atk.shape[0] < obs_w.shape[0]:
                atk = np.vstack([atk, np.zeros((1, atk.shape[1]))])
            z_init = np.concatenate([shifted.reshape(-1), atk.reshape(-1)])

        is_last = (t == end_idx - 1)
        started = time.perf_counter()
        sol = solve_window(prior, obs_w, ctl_w, mask_w, channels, params,
                           weights, cfg, z_init=z_init,
                           terminal_box=terminal_box if is_last else None,
                           terminal_heading=terminal_heading if is_last else None,
                           solver=solver)
        times.append(time.perf_counter() - started)

        if sol.truncated:
            truncated += 1
        indices.append(t)
        states_out.append(sol.states[-1].copy())
        attack_l1.append(float(np.linalg.norm(sol.attacks[-1], ord=1)))
        previous = sol

        if progress is not None:
            progress(t - first_t + 1, end_idx - first_t)

    return RecedingResult(indices=indices,
                          states=np.asarray(states_out, dtype=float),
                          attack_l1=np.asarray(attack_l1, dtype=float),
                          solve_times=np.asarray(times, dtype=float),
                          truncated=truncated,
                          n_windows=len(indices))
