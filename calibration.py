from __future__ import annotations
from typing import Tuple
import numpy as np


def breslow_baseline_hazard(
    risks: np.ndarray, times: np.ndarray, events: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Breslow's estimator of the cumulative baseline hazard H_0(t).

    Returns (event_times, H_0) — H_0 is the cumulative baseline hazard at each
    unique event time, evaluated in sorted order.
    """
    risks = np.asarray(risks).flatten()
    times = np.asarray(times).flatten()
    events = np.asarray(events).flatten()
    exp_risks = np.exp(risks)

    unique_event_times = np.unique(times[events == 1])
    H0_jumps = np.empty_like(unique_event_times, dtype=float)
    for i, et in enumerate(unique_event_times):
        d_i = int(np.sum((times == et) & (events == 1)))
        risk_set = exp_risks[times >= et].sum()
        H0_jumps[i] = d_i / risk_set if risk_set > 0 else 0.0
    return unique_event_times, np.cumsum(H0_jumps)


def predict_survival(
    risks_test: np.ndarray,
    baseline_times: np.ndarray,
    baseline_cum_hazard: np.ndarray,
    t_eval: np.ndarray,
) -> np.ndarray:
    """S(t|x) = exp(-H_0(t) * exp(risk)) for each test sample and t in t_eval.

    Returns shape (n_test, n_t_eval).
    """
    risks_test = np.asarray(risks_test).flatten()
    t_eval = np.atleast_1d(np.asarray(t_eval, dtype=float))
    # right-continuous step function: H_0(t) = H_cum at largest event time <= t
    idx = np.searchsorted(baseline_times, t_eval, side="right") - 1
    H0_at_t = np.where(
        idx >= 0,
        np.take(baseline_cum_hazard, np.clip(idx, 0, len(baseline_cum_hazard) - 1)),
        0.0,
    )
    return np.exp(-H0_at_t[None, :] * np.exp(risks_test)[:, None])


def kaplan_meier(
    times: np.ndarray, events: np.ndarray, t_eval: np.ndarray,
) -> np.ndarray:
    """Kaplan-Meier survival estimate at each point in t_eval."""
    times = np.asarray(times).flatten()
    events = np.asarray(events).flatten()
    order = np.argsort(times)
    t_s, e_s = times[order], events[order]
    n_at_risk = len(t_s)
    surv = 1.0
    km_t, km_s = [], []
    for i in range(len(t_s)):
        if e_s[i] == 1 and n_at_risk > 0:
            surv *= 1 - 1 / n_at_risk
        km_t.append(t_s[i])
        km_s.append(surv)
        n_at_risk -= 1
    km_t = np.asarray(km_t)
    km_s = np.asarray(km_s)
    t_eval = np.atleast_1d(np.asarray(t_eval, dtype=float))
    idx = np.searchsorted(km_t, t_eval, side="right") - 1
    return np.where(idx >= 0, np.take(km_s, np.clip(idx, 0, len(km_s) - 1)), 1.0)


def calibration_curve(
    predicted_surv_at_t: np.ndarray,
    times: np.ndarray,
    events: np.ndarray,
    t_horizon: float,
    n_groups: int = 5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Reliability diagram for survival probability at a fixed horizon.

    Bins samples by predicted survival at t_horizon into `n_groups` quantile bins,
    then compares the mean predicted survival vs. KM-observed survival in each bin.
    """
    predicted_surv_at_t = np.asarray(predicted_surv_at_t).flatten()
    times = np.asarray(times).flatten()
    events = np.asarray(events).flatten()
    quantiles = np.linspace(0, 1, n_groups + 1)
    edges = np.quantile(predicted_surv_at_t, quantiles)
    edges[0] -= 1e-9
    edges[-1] += 1e-9
    bin_ids = np.digitize(predicted_surv_at_t, edges[1:-1])

    pred_means, obs_kms = [], []
    for g in range(n_groups):
        mask = bin_ids == g
        if not mask.any():
            continue
        pred_means.append(float(predicted_surv_at_t[mask].mean()))
        obs_kms.append(float(kaplan_meier(times[mask], events[mask], np.array([t_horizon]))[0]))
    return np.asarray(pred_means), np.asarray(obs_kms)


def integrated_brier_score(
    survival_matrix: np.ndarray,
    t_grid: np.ndarray,
    times: np.ndarray,
    events: np.ndarray,
) -> float:
    """Simplified IBS that ignores censoring weights (Graf et al. approximation).

    survival_matrix: (N, T) predicted S(t|x_i) for each t in t_grid.
    Lower is better; 0 is perfect.
    """
    survival_matrix = np.asarray(survival_matrix)
    t_grid = np.asarray(t_grid, dtype=float).flatten()
    times = np.asarray(times).flatten()
    events = np.asarray(events).flatten()

    brier_scores = np.empty_like(t_grid)
    for j, t in enumerate(t_grid):
        observed_alive = (times > t).astype(float)
        keep = (times > t) | (events == 1)
        diff = (survival_matrix[:, j] - observed_alive) ** 2
        brier_scores[j] = diff[keep].mean() if keep.any() else 0.0
    return float(np.trapz(brier_scores, t_grid) / (t_grid[-1] - t_grid[0]))
