"""Train, calibrate on validation, freeze, and evaluate event-level forecasts."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import random
import time
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from urban_flood_stgnn import __version__
from urban_flood_stgnn.baselines import BoostedTrees, persistence
from urban_flood_stgnn.data import RELATIONS, Normalizer, Windows, load_dataset, split_events
from urban_flood_stgnn.metrics import (
    alert_metrics,
    bootstrap_events,
    choose_threshold,
    classification,
    cluster_bootstrap,
    peak_metrics,
    ranking,
    regression,
)
from urban_flood_stgnn.models import Forecaster

AUX_LOSSES = {"velocity", "volume", "peak"}
LR_SCHEDULES = {"none", "plateau", "cosine"}
LOSSES = {"mse", "huber"}


@dataclass
class Config:
    data: str
    output: str
    models: list[str] = field(default_factory=lambda: ["persistence", "stgnn"])
    seeds: list[int] = field(default_factory=lambda: [7, 19, 43])
    history_minutes: int = 120
    horizons_minutes: list[int] = field(default_factory=lambda: [15, 30, 60, 120])
    hidden_dim: int = 64
    message_layers: int = 3
    epochs: int = 100
    patience: int = 10
    batch_size: int = 8
    learning_rate: float = 0.001
    stride: int = 1
    device: str = "cpu"
    threads: int = 2
    ablation: str = "none"
    sensor_dropout: float = 0.0
    train_network: str | None = None
    test_network: str | None = None
    finetune_fraction: float = 0.0
    # Extra loss weights on top of depth/flood/flow: velocity, volume, peak (all off by default).
    aux_weights: dict[str, float] = field(default_factory=dict)
    # Optimization options; defaults reproduce the earlier Adam + squared-error training.
    weight_decay: float = 0.0  # decoupled (AdamW); 0 is plain Adam
    lr_schedule: str = "none"  # "none", "plateau" (halve on stalled validation), or "cosine"
    loss: str = "mse"  # "mse" or "huber" (robust to extreme-peak errors) for regression terms
    depth_balance: bool = False  # equal weight for observed drainage/surface groups
    flow_weight: float = 1.0  # existing flow objective; zero disables training/support

    def validate(self):
        if (
            not isinstance(self.depth_balance, bool)
            or not np.isfinite(self.flow_weight)
            or self.flow_weight < 0
        ):
            raise ValueError("depth_balance must be bool and flow_weight finite and >= 0")
        if self.weight_decay < 0 or self.lr_schedule not in LR_SCHEDULES or self.loss not in LOSSES:
            raise ValueError(
                f"need weight_decay >= 0, lr_schedule in {sorted(LR_SCHEDULES)}, "
                f"loss in {sorted(LOSSES)}"
            )
        if not set(self.aux_weights) <= AUX_LOSSES or min(self.aux_weights.values(), default=0) < 0:
            raise ValueError(f"aux_weights keys must be in {sorted(AUX_LOSSES)} with weights >= 0")
        known = {"persistence", "xgboost", *Forecaster.KINDS}
        if not self.models or not set(self.models) <= known or not self.seeds:
            raise ValueError(f"models must be selected from {sorted(known)}; seeds cannot be empty")
        if len(set(self.models)) != len(self.models) or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("duplicate models/seeds would overwrite results")
        if min(self.epochs, self.patience, self.batch_size, self.threads, self.stride) < 1:
            raise ValueError("epochs, patience, batch_size, threads, and stride must be positive")
        if self.learning_rate <= 0 or not 0 <= self.sensor_dropout < 1:
            raise ValueError("invalid learning rate or sensor dropout")
        if not 0 <= self.finetune_fraction <= 1:
            raise ValueError("finetune_fraction must be in [0,1]")
        if bool(self.train_network) != bool(self.test_network):
            raise ValueError("transfer requires both train_network and test_network")
        if self.finetune_fraction and not self.train_network:
            raise ValueError("fine-tuning requires an explicit transfer experiment")
        if self.finetune_fraction and any(m not in Forecaster.KINDS for m in self.models):
            raise ValueError("fine-tuning is supported for neural models only")


def write_json(path: Path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def seed_everything(seed, threads=2):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def masked_mean(values, mask):
    return values[mask].mean() if mask.any() else values.sum() * 0


def grouped_mean(error, mask, groups, count):
    """Average per relation/node type, then sum, so 16 pipes are not drowned by 8,000 cells."""
    total = error.sum() * 0
    for group in range(count):
        total = total + masked_mean(error, mask & (groups == group)[None, None])
    return total


def penalty(prediction, target, kind="mse"):
    """Elementwise error on normalized values; Huber turns linear beyond one std."""
    if kind == "huber":
        return torch.nn.functional.huber_loss(prediction, target, reduction="none", delta=1.0)
    return (prediction - target) ** 2


def objective(
    output,
    batch,
    graph,
    norm,
    regression_only=False,
    surface_only=False,
    aux_weights=None,
    loss_kind="mse",
    depth_balance=False,
    flow_weight=1.0,
):
    aux = aux_weights or {}
    mask = batch["mask"]
    if surface_only:
        mask = mask & (graph["node_type"] == 1)[None, None]
    depth_error = penalty(output["depth"], batch["y"], loss_kind)
    loss = masked_mean(depth_error, mask)
    if depth_balance:
        groups = [mask & (graph["node_type"] == kind)[None, None] for kind in (0, 1)]
        observed = [group for group in groups if group.any()]
        if observed:
            loss = torch.stack([masked_mean(depth_error, group) for group in observed]).mean()
    if not regression_only:
        labels = (batch["y"] * norm.depth_std + norm.depth_mean > graph["threshold"]).float()
        positives = labels[mask].sum()
        negatives = mask.sum() - positives
        weight = (negatives / positives.clamp_min(1)).clamp(1, 100)
        flood_loss = torch.nn.functional.binary_cross_entropy_with_logits(
            output["logits"],
            labels,
            reduction="none",
            pos_weight=weight,
        )
        loss = loss + masked_mean(flood_loss, mask)
    edges, nodes = graph["edge_type"], graph["node_type"]
    if not surface_only:
        flow = penalty(output["flow"], batch["flow"], loss_kind)
        loss = loss + flow_weight * grouped_mean(flow, batch["flow_mask"], edges, len(RELATIONS))
        if aux.get("velocity"):
            error = penalty(output["velocity"], batch["velocity"], loss_kind)
            loss = loss + aux["velocity"] * grouped_mean(
                error, batch["velocity_mask"], edges, len(RELATIONS)
            )
    if aux.get("volume"):
        observed = batch["volume_mask"]
        if surface_only:
            observed = observed & (nodes == 1)[None, None]
        error = penalty(output["volume"], batch["volume"], loss_kind)
        loss = loss + aux["volume"] * grouped_mean(error, observed, nodes, 2)
    if aux.get("peak"):
        # Rollout peak depth per node; finite fill keeps masked entries out of the gradient.
        floor = -1e9
        peak_true = batch["y"].masked_fill(~mask, floor).amax(dim=1)
        peak_pred = output["depth"].masked_fill(~mask, floor).amax(dim=1)
        peak = penalty(peak_pred, peak_true, loss_kind)
        loss = loss + aux["peak"] * masked_mean(peak, mask.any(dim=1))
    return loss


def to_device(batch, device):
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


def fit_model(model, train, val, config, directory, seed, epochs=None):
    """Batch order depends on the run seed, so seed spread covers data order and init."""
    # AdamW with weight_decay=0 is identical to Adam, so the default behavior is unchanged.
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    best, stale, history = float("inf"), 0, []
    count = epochs or config.epochs
    scheduler = {
        "plateau": lambda: torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, factor=0.5, patience=max(1, config.patience // 3)
        ),
        "cosine": lambda: torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=count),
    }.get(config.lr_schedule, lambda: None)()
    norm = train.norm
    cache = {
        e.graph.network_id: norm.graph_tensors(e.graph, config.device)
        for e in train.events + val.events
    }
    for epoch in range(count):
        started = time.perf_counter()
        model.train()
        losses = []
        forcing = max(0.0, 1 - epoch / max(1, count / 2))
        for batch in train.batches(config.batch_size, seed=seed + epoch):
            batch = to_device(batch, config.device)
            graph = cache[batch["graph"].network_id]
            optimizer.zero_grad()
            output = model(
                batch["x"],
                graph,
                batch["y"].shape[1],
                teacher=batch["y"],
                teacher_mask=batch["mask"],
                teacher_forcing=forcing,
            )
            loss = objective(
                output,
                batch,
                graph,
                norm,
                config.ablation == "regression_only",
                model.kind == "cnn",
                config.aux_weights,
                config.loss,
                depth_balance=config.depth_balance,
                flow_weight=config.flow_weight,
            )
            if not torch.isfinite(loss):
                raise RuntimeError("nonfinite training loss; inspect data and normalization")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            losses.append(float(loss.detach()))
        model.eval()
        sums, counts = np.zeros(len(val.horizons)), np.zeros(len(val.horizons))
        with torch.no_grad():
            for batch in val.batches(config.batch_size):
                batch = to_device(batch, config.device)
                graph = cache[batch["graph"].network_id]
                output = model(batch["x"], graph, batch["y"].shape[1])
                for h, step in enumerate(batch["rows"][0]["steps"]):
                    mask = batch["mask"][:, step - 1]
                    if model.kind == "cnn":
                        mask = mask & (graph["node_type"] == 1)
                    errors = (output["depth"][:, step - 1] - batch["y"][:, step - 1]) ** 2
                    sums[h] += float(errors[mask].sum())
                    counts[h] += int(mask.sum())
        if not counts.all():
            raise ValueError("validation has no observed targets at one or more horizons")
        score = float(np.sqrt(sums / counts).mean())
        history.append(
            {
                "epoch": epoch + 1,
                "loss": float(np.mean(losses)),
                "val_mean_normalized_rmse": score,
                "teacher_forcing": forcing,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "seconds": time.perf_counter() - started,
            }
        )
        print(
            f"epoch {epoch + 1}/{count}: loss={history[-1]['loss']:.6g}, "
            f"validation_normalized_rmse={score:.6g} ({history[-1]['seconds']:.1f}s)",
            flush=True,
        )
        if config.lr_schedule == "plateau":
            scheduler.step(score)
        elif scheduler is not None:
            scheduler.step()
        if score < best:
            best, stale = score, 0
            torch.save(model.state_dict(), directory / "best_weights.pt")
        else:
            stale += 1
        if stale >= config.patience:
            break
    model.load_state_dict(
        torch.load(directory / "best_weights.pt", weights_only=True, map_location=config.device)
    )
    model.eval()
    return history


def predict_records(model, windows, config, seed=7):
    records = []
    lost = {}  # (network, event) -> sensors absent for the whole event
    cache = {
        e.graph.network_id: windows.norm.graph_tensors(e.graph, config.device)
        for e in windows.events
    }
    norm = windows.norm
    for i in range(len(windows)):
        sample = windows.sample(i)
        graph = cache[sample["event"].graph.network_id]
        sample["x"] = sample["x"].copy()
        if config.sensor_dropout:
            event = sample["event"]
            key = (event.graph.network_id, event.event_id)
            if key not in lost:
                # A failed sensor stays failed for the entire event; set depends on seed and event.
                rng = np.random.default_rng([seed, zlib.crc32("|".join(key).encode())])
                lost[key] = rng.random(sample["x"].shape[1]) < config.sensor_dropout
            missing = lost[key]
            sample["x"][:, missing, 0] = 0  # train mean; do not reveal hidden sensor history
            sample["x"][:, missing, 2] = 0
        started = time.perf_counter()
        etype, ntype = sample["event"].graph.edge_type, sample["event"].graph.node_type
        flow = np.full(sample["flow"].shape, np.nan)
        velocity = np.full(sample["velocity"].shape, np.nan)
        volume = np.full(sample["volume"].shape, np.nan)
        velocity_mask, volume_mask = sample["velocity_mask"].copy(), sample["volume_mask"].copy()
        if model == "persistence":
            normalized = persistence(sample)
            score = None
        elif isinstance(model, BoostedTrees):
            normalized = model.predict(sample, graph)
            score = None
        else:
            with torch.no_grad():
                output = model(
                    torch.as_tensor(sample["x"][None], device=config.device),
                    graph,
                    len(sample["y"]),
                )
            normalized = output["depth"][0].cpu().numpy()
            score = output["logits"][0].cpu().numpy()
            if config.ablation == "regression_only":
                score = None
            if model.kind != "cnn":
                flow = (
                    output["flow"][0].cpu().numpy() * norm.flow_std[etype] + norm.flow_mean[etype]
                )
                supported = getattr(model, "flow_relations", [])
                flow[:, ~np.isin(etype, supported)] = np.nan
                # Auxiliary heads count only where the training events had that target.
                velocity = (
                    output["velocity"][0].cpu().numpy() * norm.velocity_std[etype]
                    + norm.velocity_mean[etype]
                )
                velocity_mask &= np.isin(etype, getattr(model, "velocity_relations", []))
                volume = (
                    output["volume"][0].cpu().numpy() * norm.volume_std[ntype]
                    + norm.volume_mean[ntype]
                )
                volume_mask &= np.isin(ntype, getattr(model, "volume_types", []))
        if config.device.startswith("cuda"):
            torch.cuda.synchronize()
        latency = time.perf_counter() - started
        depth = np.maximum(0, normalized * norm.depth_std + norm.depth_mean)
        physical_truth = sample["y"] * norm.depth_std + norm.depth_mean
        mask = sample["mask"].copy()
        if isinstance(model, Forecaster) and model.kind == "cnn":
            mask &= sample["event"].graph.node_type[None] == 1
        if score is None:
            score = (depth - sample["event"].graph.flood_threshold) / norm.depth_std
        records.append(
            {
                "event": sample["event"],
                "issue": sample["issue"],
                "steps": sample["steps"],
                "truth": physical_truth,
                "depth": depth,
                "score": score,
                "mask": mask,
                "flow_truth": sample["flow"] * norm.flow_std[etype] + norm.flow_mean[etype],
                "flow": flow,
                "flow_mask": sample["flow_mask"],
                "velocity_truth": sample["velocity"] * norm.velocity_std[etype]
                + norm.velocity_mean[etype],
                "velocity": velocity,
                "velocity_mask": velocity_mask,
                "volume_truth": sample["volume"] * norm.volume_std[ntype] + norm.volume_mean[ntype],
                "volume": volume,
                "volume_mask": volume_mask,
                "latency_seconds": latency,
            }
        )
    return records


def fit_calibration(records):
    scores = np.concatenate([r["score"][r["mask"]] for r in records])
    labels = np.concatenate(
        [(r["truth"] > r["event"].graph.flood_threshold)[r["mask"]] for r in records]
    ).astype(int)
    if not len(labels):
        raise ValueError("no validation labels for calibration")
    if len(np.unique(labels)) < 2:
        calibration = {"constant": float(labels.mean()), "warning": "single-class validation"}
    else:
        fitted = LogisticRegression(random_state=0).fit(scores.reshape(-1, 1), labels)
        calibration = {
            "coefficient": float(fitted.coef_[0, 0]),
            "intercept": float(fitted.intercept_[0]),
        }
    probabilities = calibrate(scores, calibration)
    return calibration, choose_threshold(labels, probabilities)


def calibrate(scores, calibration):
    if "constant" in calibration:
        return np.full(np.shape(scores), calibration["constant"])
    logit = np.clip(scores * calibration["coefficient"] + calibration["intercept"], -50, 50)
    return 1 / (1 + np.exp(-logit))


def rainfall_total(event):
    if not np.isfinite(event.rain).all():
        return None
    dt = float(event.minutes[1] - event.minutes[0])
    return float(event.rain.mean(axis=1).sum() * dt * 60 * 1000)  # mm/event


def summarize(records, calibration, threshold, extreme_cutoff, seed):
    by_event = {}
    for record in records:
        record["prob"] = calibrate(record["score"], calibration)
        event = record["event"]
        by_event.setdefault((event.graph.network_id, event.event_id), []).append(record)
    summaries = []
    for (network_id, event_id), rows in by_event.items():
        event = rows[0]["event"]
        dt = float(event.minutes[1] - event.minutes[0])
        total = rainfall_total(event)
        result = {
            "network": network_id,
            "event": event_id,
            "family": event.family_id,
            "rainfall_total_mm": total,
            "extreme": total is not None and extreme_cutoff is not None and total > extreme_cutoff,
            "horizons": {},
        }
        for h, step in enumerate(rows[0]["steps"]):
            y, p, prob, mask = [
                np.stack([r[key][step - 1] for r in rows])
                for key in ("truth", "depth", "prob", "mask")
            ]
            labels = y > event.graph.flood_threshold
            ranks = [ranking(a, b, mask=c) for a, b, c in zip(labels, prob, mask, strict=True)]
            rank_means = {}
            for key in ("recall_at_10", "ndcg_at_10"):
                values = [r[key] for r in ranks if r[key] is not None]
                rank_means[key] = float(np.mean(values)) if values else None
            stacked = {
                key: np.stack([r[key][step - 1] for r in rows])
                for key in (
                    "flow_truth",
                    "flow",
                    "flow_mask",
                    "velocity_truth",
                    "velocity",
                    "velocity_mask",
                    "volume_truth",
                    "volume",
                    "volume_mask",
                )
            }
            etype, ntype = event.graph.edge_type, event.graph.node_type

            def by_group(name, groups, names, stacked=stacked):
                truth, prediction, observed = (
                    stacked[f"{name}_truth"],
                    stacked[name],
                    stacked[f"{name}_mask"],
                )
                return {
                    label: regression(truth, prediction, observed & (groups == g))
                    for g, label in enumerate(names)
                    if (observed & (groups == g)).any()
                }

            result["horizons"][str(int(step * dt))] = {
                "depth_m": regression(y, p, mask),
                "drain_depth_m": regression(y, p, mask & (event.graph.node_type == 0)),
                "surface_depth_m": regression(y, p, mask & (event.graph.node_type == 1)),
                "flood": classification(labels, prob, threshold, mask),
                "ranking": rank_means,
                "flow_m3s": regression(
                    stacked["flow_truth"], stacked["flow"], stacked["flow_mask"]
                ),
                # Pooling relations hides pipe errors under surface cells; report them apart.
                "flow_m3s_by_relation": by_group("flow", etype, RELATIONS),
                "velocity_ms_by_relation": by_group("velocity", etype, RELATIONS),
                "volume_m3_by_node_type": by_group("volume", ntype, ("drain", "surface")),
            }
        peaks = [peak_metrics(r["truth"], r["depth"], r["mask"], dt) for r in rows]
        result["rollout_peaks"] = {
            k: float(np.mean([p[k] for p in peaks if p[k] is not None]))
            if any(p[k] is not None for p in peaks)
            else None
            for k in peaks[0]
        }
        result["alerts"] = alert_metrics(event, rows, threshold)
        result["mean_latency_seconds"] = float(np.mean([r["latency_seconds"] for r in rows]))
        # Integrate each complete rollout separately; overlapping windows are never summed.
        volumes = [
            float(
                ((r["flow"] - r["flow_truth"])[r["flow_mask"] & np.isfinite(r["flow"])]).sum()
                * dt
                * 60
            )
            for r in rows
            if (r["flow_mask"] & np.isfinite(r["flow"])).any()
        ]
        result["mean_rollout_signed_volume_bias_m3"] = float(np.mean(volumes)) if volumes else None
        summaries.append(result)
    aggregate = {}
    for horizon in summaries[0]["horizons"]:
        aggregate[horizon] = {}
        for subset in ("all", "extreme"):
            events = [e for e in summaries if subset == "all" or e["extreme"]]
            aggregate[horizon][subset] = {
                "depth_rmse_m": bootstrap_events(
                    [e["horizons"][horizon]["depth_m"]["rmse"] for e in events], seed
                ),
                "flood_csi": bootstrap_events(
                    [e["horizons"][horizon]["flood"].get("csi") for e in events], seed
                ),
            }
    return {
        "threshold": threshold,
        "calibration": calibration,
        "extreme_cutoff_mm_train_p90": extreme_cutoff,
        "events": summaries,
        "event_macro_bootstrap": aggregate,
    }


def dataset_fingerprint(root):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    names = ["manifest.json"] + [g["graph"] for g in manifest["networks"]]
    names += [e["file"] for e in manifest["events"]]
    hashes = {}
    for name in sorted(set(names)):
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError("dataset path escapes root")
        with path.open("rb") as stream:
            hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return hashes


def save_predictions(directory, records):
    grouped = {}
    for record in records:
        event = record["event"]
        grouped.setdefault((event.graph.network_id, event.event_id), []).append(record)
    index = []
    for number, ((network, event), rows) in enumerate(grouped.items()):
        filename = f"predictions_{number:04d}.npz"
        np.savez_compressed(
            directory / filename,
            **{
                k: np.stack([r[k] for r in rows])
                for k in ("depth", "truth", "prob", "mask", "flow", "flow_truth", "flow_mask")
            },
            # Auxiliary targets are large (every surface edge); float32 halves the files.
            **{
                k: np.stack([r[k] for r in rows]).astype(
                    bool if k.endswith("_mask") else np.float32
                )
                for k in (
                    "velocity",
                    "velocity_truth",
                    "velocity_mask",
                    "volume",
                    "volume_truth",
                    "volume_mask",
                )
            },
            issue_index=np.array([r["issue"] for r in rows]),
            node_ids=rows[0]["event"].graph.node_ids,
            steps=np.array(rows[0]["steps"]),
        )
        index.append({"network": network, "event": event, "file": filename})
    write_json(directory / "predictions.json", index)


def run(config: Config) -> dict:
    config.validate()
    events, manifest = load_dataset(config.data)
    intervals = [float(e.minutes[1] - e.minutes[0]) for e in events]
    if not np.allclose(intervals, intervals[0]):
        raise ValueError("one experiment requires a shared native timestep across all events")
    splits = split_events(events)
    adaptation = None
    if config.train_network:
        if config.train_network == config.test_network:
            raise ValueError("transfer requires distinct source and target networks")
        if config.finetune_fraction:
            target = [e for e in splits["train"] if e.graph.network_id == config.test_network]
            families = sorted({e.family_id for e in target})
            selected = set(
                families[: max(1, int(np.ceil(len(families) * config.finetune_fraction)))]
            )
            adaptation = {
                "train": [e for e in target if e.family_id in selected],
                "val": [e for e in splits["val"] if e.graph.network_id == config.test_network],
            }
            if not all(adaptation.values()):
                raise ValueError("target train/validation data are required for fine-tuning")
        splits = {
            k: [
                e
                for e in partition
                if e.graph.network_id
                == (config.test_network if k == "test" else config.train_network)
            ]
            for k, partition in splits.items()
        }
        if not all(splits.values()):
            raise ValueError("requested transfer networks have missing partitions")
    norm = Normalizer.fit(splits["train"])
    windows = {
        k: Windows(partition, norm, config.history_minutes, config.horizons_minutes, config.stride)
        for k, partition in splits.items()
    }
    root = Path(config.output)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"use a new output directory; refusing to overwrite {root}")
    root.mkdir(parents=True, exist_ok=True)
    totals = [rainfall_total(e) for e in splits["train"]]
    totals = [t for t in totals if t is not None]
    cutoff = float(np.quantile(totals, 0.9)) if totals else None
    write_json(
        root / "provenance.json",
        {
            "package_version": __version__,
            "config": asdict(config),
            "dataset": manifest,
            "sha256": dataset_fingerprint(config.data),
            "versions": {
                p: importlib.metadata.version(p)
                for p in ("numpy", "torch", "torch-geometric", "scikit-learn")
            },
            "splits": {
                k: [
                    {"network": e.graph.network_id, "event": e.event_id, "family": e.family_id}
                    for e in partition
                ]
                for k, partition in splits.items()
            },
            "adaptation": None
            if adaptation is None
            else {k: [e.event_id for e in partition] for k, partition in adaptation.items()},
            "windows": {k: len(w) for k, w in windows.items()},
            "normalizer": norm.to_dict(),
            "synthetic": bool(manifest.get("synthetic", False)),
            "warning": "Synthetic runs validate software only; they are not research evidence."
            if manifest.get("synthetic")
            else "Simulated-state availability must be disclosed.",
        },
    )
    reports = {}
    for name in config.models:
        for seed in config.seeds:
            seed_everything(seed, config.threads)
            directory = root / f"{name}_seed{seed}"
            directory.mkdir()
            started = time.perf_counter()
            history = []
            if name == "persistence":
                model = "persistence"
            elif name == "xgboost":
                model = BoostedTrees(seed).fit(windows["train"])
                for step, estimator in model.estimators.items():
                    estimator.save_model(directory / f"tree_step_{step:03d}.json")
            else:
                model = Forecaster(
                    norm, name, config.hidden_dim, config.message_layers, config.ablation
                ).to(config.device)
                history = fit_model(
                    model, windows["train"], windows["val"], config, directory, seed
                )
                if adaptation:
                    adapt_windows = {
                        k: Windows(
                            partition,
                            norm,
                            config.history_minutes,
                            config.horizons_minutes,
                            config.stride,
                        )
                        for k, partition in adaptation.items()
                    }
                    history += fit_model(
                        model,
                        adapt_windows["train"],
                        adapt_windows["val"],
                        config,
                        directory,
                        seed,
                    )
                trained_events = splits["train"] + (adaptation["train"] if adaptation else [])
                model.flow_relations = sorted(
                    {
                        int(relation)
                        for e in trained_events
                        if config.flow_weight > 0
                        for relation in e.graph.edge_type[np.isfinite(e.flow).any(axis=0)]
                    }
                )
                # Only meaningful when the matching aux loss trained the head.
                model.velocity_relations = sorted(
                    {
                        int(relation)
                        for e in trained_events
                        if e.velocity is not None and config.aux_weights.get("velocity")
                        for relation in e.graph.edge_type[np.isfinite(e.velocity).any(axis=0)]
                    }
                )
                model.volume_types = sorted(
                    {
                        int(kind)
                        for e in trained_events
                        if e.volume is not None and config.aux_weights.get("volume")
                        for kind in e.graph.node_type[np.isfinite(e.volume).any(axis=0)]
                    }
                )
            training_seconds = time.perf_counter() - started
            validation_windows = windows["val"]
            if adaptation:
                validation_windows = adapt_windows["val"]
            validation = predict_records(model, validation_windows, config, seed)
            calibration, threshold = fit_calibration(validation)
            if isinstance(model, Forecaster):
                torch.save(
                    {
                        "state_dict": model.state_dict(),
                        "normalizer": norm.to_dict(),
                        "model": name,
                        "seed": seed,
                        "config": asdict(config),
                        "calibration": calibration,
                        "threshold": threshold,
                        "dt_minutes": intervals[0],
                        "flow_relations": model.flow_relations,
                    },
                    directory / "checkpoint.pt",
                )
            test_records = predict_records(model, windows["test"], config, seed)
            report = summarize(test_records, calibration, threshold, cutoff, seed)
            report["training_seconds"] = training_seconds
            report["model"] = name
            report["seed"] = seed
            report["synthetic"] = bool(manifest.get("synthetic", False))
            report["peak_process_memory_bytes"] = _peak_memory()
            write_json(directory / "history.json", history)
            write_json(directory / "report.json", report)
            save_predictions(directory, test_records)
            reports[f"{name}_seed{seed}"] = report["event_macro_bootstrap"]
            print(f"{name} seed={seed}: completed ({training_seconds:.2f}s training)", flush=True)
    write_json(root / "summary.json", reports)
    return reports


COMPARISONS = {
    # name: (report section, key, lower is better)
    "depth_rmse_m": ("depth_m", "rmse", True),
    "surface_depth_rmse_m": ("surface_depth_m", "rmse", True),
    "flood_csi": ("flood", "csi", False),
    "flood_pr_auc": ("flood", "pr_auc", False),
}


def _event_seed_means(reports, horizon, section, key):
    """Average each test event over the seeds where the metric is defined."""
    values = {}
    for report in reports:
        for event in report["events"]:
            if "family" not in event:
                raise ValueError("report predates family records; rerun the experiment")
            value = event["horizons"][horizon][section].get(key)
            entry = values.setdefault((event["network"], event["event"]), (event["family"], []))
            if value is not None:
                entry[1].append(value)
    return {k: (family, float(np.mean(v)) if v else None) for k, (family, v) in values.items()}


def compare(baseline, candidate, seed=7, repetitions=1000) -> dict:
    """Paired candidate-minus-baseline event differences, bootstrapped by storm family.

    `baseline` and `candidate` are RUN_DIR/MODEL prefixes of RUN_DIR/MODEL_seedN/report.json.
    Both runs must share dataset hashes and test events; ablations may be separate runs.
    """
    runs, reports = {}, {}
    for role, prefix in (("baseline", Path(baseline)), ("candidate", Path(candidate))):
        provenance = prefix.parent / "provenance.json"
        runs[role] = json.loads(provenance.read_text(encoding="utf-8"))
        paths = sorted(prefix.parent.glob(f"{prefix.name}_seed*/report.json"))
        if not paths:
            raise FileNotFoundError(f"no reports match {prefix}_seed*/report.json")
        rows = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
        reports[role] = sorted(rows, key=lambda r: r["seed"])
    if runs["baseline"]["sha256"] != runs["candidate"]["sha256"]:
        raise ValueError("runs used different dataset files; paired comparison is invalid")
    if runs["baseline"]["splits"]["test"] != runs["candidate"]["splits"]["test"]:
        raise ValueError("runs evaluated different test events; paired comparison is invalid")
    horizons = list(reports["baseline"][0]["events"][0]["horizons"])
    result = {
        "baseline": str(baseline),
        "candidate": str(candidate),
        "seeds": {role: [r["seed"] for r in rows] for role, rows in reports.items()},
        "synthetic": any(r["synthetic"] for rows in reports.values() for r in rows),
        "difference": "candidate - baseline of seed-averaged event metrics",
        "note": "Family-cluster bootstrap; no multiplicity correction across horizons/metrics.",
        "horizons": {},
    }
    for horizon in horizons:
        result["horizons"][horizon] = {}
        for name, (section, key, lower) in COMPARISONS.items():
            base = _event_seed_means(reports["baseline"], horizon, section, key)
            cand = _event_seed_means(reports["candidate"], horizon, section, key)
            paired = [
                (family, cand[k][1] - value)
                for k, (family, value) in sorted(base.items())
                if value is not None and k in cand and cand[k][1] is not None
            ]
            differences = [d for _, d in paired]
            summary = cluster_bootstrap(differences, [f for f, _ in paired], seed, repetitions)
            summary["lower_is_better"] = lower
            summary["candidate_better_events"] = int(
                sum(d < 0 if lower else d > 0 for d in differences)
            )
            result["horizons"][horizon][name] = summary
    return result


def _peak_memory():
    import psutil

    info = psutil.Process().memory_info()
    return int(getattr(info, "peak_wset", info.rss))


def forecast(checkpoint_path, data, network, event_id, output, issue=None, explain=False):
    """Forecast at any observed timestamp, including the event's final timestamp.

    Future event measurements are removed before constructing the model input.
    Perturbation sensitivities are descriptive model responses, not causal effects.
    """
    from dataclasses import replace

    destination = Path(output)
    metadata = destination.with_suffix(".json")
    if destination.suffix != ".npz":
        raise ValueError("forecast output must end in .npz")
    if destination.exists() or metadata.exists():
        raise FileExistsError("forecast refuses to overwrite an existing output")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = Config(**checkpoint["config"])
    seed_everything(config.seeds[0], config.threads)
    norm = Normalizer.from_dict(checkpoint["normalizer"])
    model = Forecaster(
        norm, checkpoint["model"], config.hidden_dim, config.message_layers, config.ablation
    ).eval()
    model.load_state_dict(checkpoint["state_dict"])
    events, manifest = load_dataset(data)
    matches = [e for e in events if e.graph.network_id == network and e.event_id == event_id]
    if len(matches) != 1:
        raise ValueError("select exactly one existing network/event identity")
    event = matches[0]
    issue = len(event.minutes) - 1 if issue is None else issue
    if not 0 <= issue < len(event.minutes):
        raise ValueError("issue index is outside the event")
    dt = float(event.minutes[1] - event.minutes[0])
    if not np.isclose(dt, checkpoint["dt_minutes"]):
        raise ValueError("forecast timestep differs from the training timestep")
    max_steps = max(config.horizons_minutes) / dt
    if not float(max_steps).is_integer():
        raise ValueError("forecast horizons must align with timestep")
    max_steps = int(max_steps)

    def padded(values):
        return np.concatenate([values[: issue + 1], np.full((max_steps, values.shape[1]), np.nan)])

    causal_event = replace(
        event,
        depth=padded(event.depth),
        rain=padded(event.rain),
        flow=padded(event.flow),
        velocity=None,  # auxiliary targets are not forecast inputs; lengths would not match
        volume=None,
        minutes=np.arange(issue + 1 + max_steps) * dt + event.minutes[0],
    )
    windows = Windows([causal_event], norm, config.history_minutes, config.horizons_minutes)
    sample = windows.sample(len(windows) - 1)
    if sample["issue"] != issue:
        raise ValueError("insufficient historical measurements for the requested issue time")
    graph = norm.graph_tensors(event.graph)
    x = torch.as_tensor(sample["x"][None])

    def predict(inputs, tensors):
        with torch.no_grad():
            result = model(inputs, tensors, max_steps)
        # Same nonnegative depth contract as predict_records, despite float round-off.
        depth = np.maximum(0, result["depth"][0].numpy() * norm.depth_std + norm.depth_mean)
        scores = result["logits"][0].numpy()
        if config.ablation == "regression_only":
            scores = (depth - event.graph.flood_threshold) / norm.depth_std
        probability = calibrate(scores, checkpoint["calibration"])
        etype = event.graph.edge_type
        flow = result["flow"][0].numpy() * norm.flow_std[etype] + norm.flow_mean[etype]
        supported_edges = np.isin(event.graph.edge_type, checkpoint["flow_relations"])
        flow[:, ~supported_edges] = np.nan
        if model.kind == "cnn":
            depth[:, event.graph.node_type != 1] = np.nan
            probability[:, event.graph.node_type != 1] = np.nan
            flow[:] = np.nan
        return depth, probability, flow

    depth, probability, flow = predict(x, graph)
    horizon_indices = np.array(sample["steps"]) - 1
    rankings = {}
    for horizon, index in zip(windows.horizons, horizon_indices, strict=True):
        valid_nodes = np.arange(len(event.graph.node_ids))
        if model.kind == "cnn":
            valid_nodes = valid_nodes[event.graph.node_type == 1]
        order = valid_nodes[np.argsort(-probability[index, valid_nodes], kind="stable")[:10]]
        rankings[str(horizon)] = [
            {"node": str(event.graph.node_ids[n]), "probability": float(probability[index, n])}
            for n in order
        ]
    sensitivities = {}
    if explain:
        for group in ("depth_history", "rain_history", "node_attributes", "edge_attributes"):
            changed_x, changed_graph = x.clone(), dict(graph)
            if group in ("depth_history", "rain_history"):
                channel = 0 if group == "depth_history" else 1
                changed_x[..., channel] = 0
                changed_x[..., channel + 2] = 0
            else:
                key = "static" if group == "node_attributes" else "edge_attr"
                changed_graph[key] = torch.zeros_like(graph[key])
            changed_depth, _, _ = predict(changed_x, changed_graph)
            sensitivities[group] = np.nanmean(
                np.abs(changed_depth[horizon_indices] - depth[horizon_indices]),
                axis=1,
            ).tolist()
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        destination,
        depth_m=depth,
        probability=probability,
        flow_m3s=flow,
        node_ids=event.graph.node_ids,
        supported_node_mask=event.graph.node_type == 1
        if model.kind == "cnn"
        else np.ones(len(event.graph.node_ids), dtype=bool),
        forecast_minutes=event.minutes[issue] + np.arange(1, max_steps + 1) * dt,
    )
    write_json(
        metadata,
        {
            "network": network,
            "event": event_id,
            "issue_index": issue,
            "issue_elapsed_minutes": float(event.minutes[issue]),
            "horizons_minutes": list(windows.horizons),
            "alert_threshold": checkpoint["threshold"],
            "rankings": rankings,
            "sensitivity_mean_absolute_depth_change_m": sensitivities,
            "synthetic": bool(manifest.get("synthetic", False)),
            "sensitivity_note": "Group masking measures model sensitivity, not causal influence.",
        },
    )
    return metadata
