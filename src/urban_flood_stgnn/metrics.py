"""Physical-unit metrics, explicit undefined cases, and event-level uncertainty."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def divide(numerator: float, denominator: float) -> float | None:
    return float(numerator / denominator) if denominator else None


def regression(truth, prediction, mask=None, dt_minutes=None) -> dict:
    truth, prediction = np.asarray(truth), np.asarray(prediction)
    valid = np.isfinite(truth) & np.isfinite(prediction)
    if mask is not None:
        valid &= np.asarray(mask, dtype=bool)
    y, p = truth[valid], prediction[valid]
    if not len(y):
        return {"count": 0, "mae": None, "rmse": None, "nse": None, "bias": None}
    error = p - y
    result = {
        "count": len(y),
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "bias": float(error.mean()),
        "nse": None
        if np.sum((y - y.mean()) ** 2) < 1e-12
        else float(1 - np.sum(error**2) / np.sum((y - y.mean()) ** 2)),
    }
    if dt_minutes is not None:
        result["signed_volume_bias_m3"] = float(error.sum() * dt_minutes * 60)
    return result


def classification(truth, probability, threshold=0.5, mask=None) -> dict:
    y, p = np.asarray(truth), np.asarray(probability)
    valid = np.isfinite(y) & np.isfinite(p)
    if mask is not None:
        valid &= np.asarray(mask, dtype=bool)
    y, p = y[valid].astype(bool), p[valid]
    if not len(y):
        return {"count": 0}
    alarm = p >= threshold
    tp, fp = int((alarm & y).sum()), int((alarm & ~y).sum())
    fn, tn = int((~alarm & y).sum()), int((~alarm & ~y).sum())
    return {
        "count": len(y),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": divide(tp, tp + fp),
        "recall": divide(tp, tp + fn),
        "f1": divide(2 * tp, 2 * tp + fp + fn),
        "csi": divide(tp, tp + fp + fn),
        "false_alarm_ratio": divide(fp, tp + fp),
        "false_positive_rate": divide(fp, fp + tn),
        "pr_auc": float(average_precision_score(y, p)) if y.any() and (~y).any() else None,
        # Threshold-free ranking quality; undefined with one class. PR-AUC suits rare floods better.
        "roc_auc": float(roc_auc_score(y, p)) if y.any() and (~y).any() else None,
        "brier": float(np.mean((p - y) ** 2)),
    }


def choose_threshold(truth, probability, mask=None) -> float:
    scores = [
        (classification(truth, probability, float(t), mask).get("f1") or 0, float(t))
        for t in np.linspace(0.05, 0.95, 19)
    ]
    # Prefer proximity to 0.5 in ties, rather than creating alerts for all dry validation data.
    return max(scores, key=lambda pair: (pair[0], -abs(pair[1] - 0.5)))[1]


def ranking(truth, probability, k=10, mask=None) -> dict:
    y, p = np.asarray(truth), np.asarray(probability)
    valid = np.isfinite(y) & np.isfinite(p)
    if mask is not None:
        valid &= mask
    y, p = y[valid].astype(bool), p[valid]
    k = min(k, len(y))
    if k == 0 or not y.any():
        return {"recall_at_10": None, "ndcg_at_10": None}
    selected = y[np.argsort(-p, kind="stable")[:k]]
    discounts = 1 / np.log2(np.arange(k) + 2)
    ideal = np.sort(y)[::-1][:k]
    return {
        "recall_at_10": float(selected.sum() / y.sum()),
        "ndcg_at_10": float((selected * discounts).sum() / (ideal * discounts).sum()),
    }


def bootstrap_events(values, seed=7, repetitions=1000) -> dict:
    values = np.array([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    if not len(values):
        return {"mean": None, "ci95": None, "events": 0}
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, (repetitions, len(values)), replace=True).mean(axis=1)
    return {
        "mean": float(values.mean()),
        "ci95": np.quantile(samples, [0.025, 0.975]).tolist(),
        "events": len(values),
    }


def cluster_bootstrap(values, clusters, seed=7, repetitions=1000) -> dict:
    """Resample whole clusters, e.g. storm families shared by events in several networks.

    The statistic is the event-weighted mean of the resampled clusters' events.
    """
    values = np.asarray([np.nan if v is None else v for v in values], dtype=float)
    clusters = np.asarray(clusters)
    keep = np.isfinite(values)
    values, clusters = values[keep], clusters[keep]
    if not len(values):
        return {"mean": None, "ci95": None, "events": 0, "clusters": 0}
    labels, index = np.unique(clusters, return_inverse=True)
    sums = np.bincount(index, weights=values, minlength=len(labels))
    counts = np.bincount(index, minlength=len(labels))
    draws = np.random.default_rng(seed).integers(0, len(labels), (repetitions, len(labels)))
    samples = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return {
        "mean": float(values.mean()),
        "ci95": np.quantile(samples, [0.025, 0.975]).tolist(),
        "events": len(values),
        "clusters": len(labels),
    }


def peak_metrics(truth, prediction, mask, dt_minutes):
    """Per-rollout peak errors over valid nodes, not across unrelated windows.

    truth, prediction, mask: [steps, nodes]; depths in m, dt in minutes.
    """
    nodes = np.asarray(mask, dtype=bool).any(axis=0)
    if not nodes.any():
        return {"peak_mae_m": None, "peak_time_mae_minutes": None}
    true = np.where(mask, truth, -np.inf)[:, nodes]
    pred = np.where(mask, prediction, -np.inf)[:, nodes]
    timing = np.abs(pred.argmax(axis=0) - true.argmax(axis=0)) * dt_minutes
    return {
        "peak_mae_m": float(np.abs(pred.max(axis=0) - true.max(axis=0)).mean(dtype=float)),
        "peak_time_mae_minutes": float(timing.mean()),
    }


def alert_metrics(event, records, threshold):
    """Evaluate node-event onsets visible from at least one complete forecast window.

    An alert is positive if any forecast step exceeds the frozen probability threshold.
    False alert episodes merge consecutive positive issue windows with no true crossing.
    Records share one rollout length; prob and mask are [steps, nodes].
    """
    leads, missed, eligible = [], 0, 0
    if not records:
        return {
            "evaluable_node_event_onsets": 0,
            "missed_onsets": 0,
            "mean_lead_minutes": None,
            "false_alert_node_episodes": 0,
        }
    dt = float(event.minutes[1] - event.minutes[0])
    truth = event.depth > event.graph.flood_threshold  # [T, N]; NaN depth is not flooded
    records = sorted(records, key=lambda r: r["issue"])
    issues = np.array([r["issue"] for r in records])  # [R], ascending
    mask = np.stack([r["mask"] for r in records]).astype(bool)  # [R, S, N]
    alarm = np.stack([(r["prob"] >= threshold).any(axis=0) for r in records])  # [R, N]
    steps = mask.shape[1]
    finite = np.isfinite(event.depth)
    rising = truth[1:] & ~truth[:-1] & finite[1:] & finite[:-1]  # [T-1, N]
    for node, before in zip(*np.nonzero(rising.T), strict=True):
        onset = before + 1
        offset = onset - issues - 1  # rollout index of the onset in each window
        rows = np.flatnonzero((offset >= 0) & (offset < steps))
        rows = rows[mask[rows, offset[rows], node]]
        if not len(rows):
            continue
        eligible += 1
        alarmed = rows[alarm[rows, node]]
        if len(alarmed):
            leads.append((onset - issues[alarmed].min()) * dt)
        else:
            missed += 1
    # Flooded-step counts inside each rollout window, via cumulative sums over time.
    flooded = np.concatenate([np.zeros((1, truth.shape[1]), int), np.cumsum(truth, axis=0)])
    start = np.minimum(issues + 1, len(truth))
    future = flooded[np.minimum(start + steps, len(truth))] - flooded[start] > 0  # [R, N]
    false = mask.all(axis=1) & alarm & ~future
    gaps = np.diff(np.unique(issues))
    adjacent = np.r_[False, np.diff(issues) == (int(gaps.min()) if len(gaps) else 1)]
    continued = np.vstack([np.zeros_like(false[:1]), false[:-1]]) & adjacent[:, None]
    false_episodes = int((false & ~continued).sum())
    return {
        "evaluable_node_event_onsets": eligible,
        "missed_onsets": missed,
        "mean_lead_minutes": float(np.mean(leads)) if leads else None,
        "false_alert_node_episodes": false_episodes,
    }
