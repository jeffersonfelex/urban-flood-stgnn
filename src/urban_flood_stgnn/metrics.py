"""Physical-unit metrics, explicit undefined cases, and event-level uncertainty."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score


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


def peak_metrics(truth, prediction, mask, dt_minutes):
    """Per-rollout peak errors over valid nodes, not across unrelated windows."""
    depth_errors, time_errors = [], []
    for node in range(truth.shape[1]):
        valid = mask[:, node]
        if not valid.any():
            continue
        true = np.where(valid, truth[:, node], -np.inf)
        pred = np.where(valid, prediction[:, node], -np.inf)
        depth_errors.append(abs(float(pred.max() - true.max())))
        time_errors.append(abs(int(pred.argmax()) - int(true.argmax())) * dt_minutes)
    return {
        "peak_mae_m": float(np.mean(depth_errors)) if depth_errors else None,
        "peak_time_mae_minutes": float(np.mean(time_errors)) if time_errors else None,
    }


def alert_metrics(event, records, threshold):
    """Evaluate node-event onsets visible from at least one complete forecast window.

    An alert is positive if any forecast step exceeds the frozen probability threshold.
    False alert episodes merge consecutive positive issue windows with no true crossing.
    """
    leads, missed, eligible, false_episodes = [], 0, 0, 0
    dt = float(event.minutes[1] - event.minutes[0])
    truth = event.depth > event.graph.flood_threshold
    for node in range(truth.shape[1]):
        onsets = np.flatnonzero(truth[1:, node] & ~truth[:-1, node]) + 1
        onsets = [t for t in onsets if np.isfinite(event.depth[t - 1 : t + 1, node]).all()]
        for onset in onsets:
            candidates = [
                r
                for r in records
                if r["issue"] < onset <= r["issue"] + len(r["prob"])
                and r["mask"][onset - r["issue"] - 1, node]
            ]
            if not candidates:
                continue
            eligible += 1
            alarms = [r["issue"] for r in candidates if np.any(r["prob"][:, node] >= threshold)]
            if alarms:
                leads.append((onset - min(alarms)) * dt)
            else:
                missed += 1
        previous_false = False
        previous_issue = None
        issue_gaps = np.diff(sorted({r["issue"] for r in records}))
        issue_stride = int(issue_gaps.min()) if len(issue_gaps) else 1
        for record in sorted(records, key=lambda r: r["issue"]):
            start = record["issue"] + 1
            valid = record["mask"][:, node]
            future = truth[start : start + len(valid), node]
            false = bool(
                valid.all() and (record["prob"][:, node] >= threshold).any() and not future.any()
            )
            adjacent = (
                previous_issue is not None and record["issue"] - previous_issue == issue_stride
            )
            false_episodes += int(false and not (previous_false and adjacent))
            previous_false, previous_issue = false, record["issue"]
    return {
        "evaluable_node_event_onsets": eligible,
        "missed_onsets": missed,
        "mean_lead_minutes": float(np.mean(leads)) if leads else None,
        "false_alert_node_episodes": false_episodes,
    }
