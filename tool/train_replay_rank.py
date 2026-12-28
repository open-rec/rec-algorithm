"""Train comparable binary and LambdaRank challengers on a verified public replay."""

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from algorithm.feature.context_feature import candidate_freshness
from algorithm.feature.feature_catalog import FRESHNESS_FEATURES
from algorithm.feature.feature_space import FeatureSpace
from algorithm.rank.lightgbm import LightGBMBinaryModel, LightGBMRankModel
from algorithm.rank.replay import FEATURES, decision_features, samples
from sklearn.metrics import roc_auc_score

from tool.check_default_artifacts import sha256, valid


def write(path, data):
    path.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n")


def train(data, parent, output, snapshots=6, horizon=86400, negatives=96, seed=42, freshness=False):
    if not valid(data, parent):
        raise ValueError("parent must match the replay history")
    manifest = json.loads((parent / "default.manifest.json").read_text())
    cutoff = manifest["training"].get("replay_epoch_seconds")
    if not cutoff or "replay_rank" in manifest["training"]:
        raise ValueError("expected a standard replay bundle")
    if output.exists() or parent.resolve() in output.resolve().parents:
        raise ValueError("use a new output directory outside the parent")
    events = pd.read_csv(data / "event.csv")
    items = pd.read_csv(data / "item.csv")
    recipe = {"snapshots": snapshots, "horizon": horizon, "negatives": negatives, "seed": seed}
    rows = samples(events, items, cutoff, **recipe)
    users = decision_features(events, rows, "user")
    candidates = decision_features(events, rows, "item")
    published = rows.item_id.map(items.set_index("id").pub_time)
    candidates["content_age_hours"] = (rows.decision - published) / 3600
    selection = {
        "user": ["user." + key for key in FEATURES],
        "candidate": ["item." + key for key in candidates],
    }
    contexts = None
    if freshness:
        selection["context"] = list(FRESHNESS_FEATURES)
        contexts = candidate_freshness(rows.group, rows.decision, published)
        recipe["freshness"] = True
    fit = rows.window < snapshots - 1
    space = FeatureSpace.for_model("lightgbm", "item", selection, relative_time=True)
    space.fit(users[fit], candidates[fit], contexts=contexts[fit] if freshness else None)
    features = space.transform_candidates(users, candidates, contexts=contexts).astype(np.float32)
    labels, groups = rows.label.to_numpy(), rows.group.to_numpy()
    validation = features[~fit], labels[~fit], groups[~fit]
    options = {
        "random_state": seed,
        "deterministic": True,
        "force_col_wise": True,
        "n_estimators": 120,
        "min_child_samples": 100,
        "num_leaves": 15,
    }
    recipe.update(
        first_decision=int(rows.decision.min()),
        last_decision=int(rows.decision.max()),
        validation_start=cutoff - horizon,
        groups=int(rows.group.nunique()),
        objective_options=options,
        sampling="unseen-catalog-v1",
    )
    output.mkdir(parents=True)
    for objective, model in (
        ("binary", LightGBMBinaryModel(**options)),
        ("lambdarank", LightGBMRankModel(eval_at=(10,), early_stopping_rounds=20, **options)),
    ):
        model.fit(features[fit], labels[fit], groups[fit], validation)
        auc = float(roc_auc_score(validation[1], model.predict_proba(validation[0])))
        dest = output / objective
        shutil.copytree(parent, dest)
        folder = dest / "rank/item/lightgbm"
        model.save(folder / "lightgbm.txt")
        sidecar = folder / "lightgbm.features.json"
        space.save(sidecar)
        path = folder / "lightgbm.manifest.json"
        meta = json.loads(path.read_text())
        minimum = meta["gate"]["min_auc"]
        timestamp = datetime.now(timezone.utc).isoformat()
        last_training = int(rows.decision[fit].max())
        meta.update(
            created_at=timestamp,
            version="replay-" + objective,
            objective=objective,
            feature_selection=space.selection,
            input_dim=space.dim,
            training_seed=seed,
            feature_sha256=sha256(sidecar),
            feature_cutoff_time=last_training,
            gate={"min_auc": minimum, "passed": auc >= minimum},
            metrics={
                "auc": auc,
                "samples": int(sum(fit)),
                "validation_samples": int(sum(~fit)),
                "feature_dim": space.dim,
                "positive_rate": float(labels[fit].mean()),
                "n_estimators": model.booster.current_iteration(),
            },
        )
        write(path, meta)
        manifest.update(created_at=timestamp, source="rec-algorithm/tool/train_replay_rank.py")
        manifest["training"]["replay_rank"] = dict(
            recipe, objective=objective, feature_cutoff_time=last_training
        )
        for artifact in (path, sidecar, folder / "lightgbm.txt"):
            manifest["outputs"][str(artifact.relative_to(dest))] = sha256(artifact)
        write(dest / "default.manifest.json", manifest)
        print(objective, meta["metrics"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--snapshots", type=int, default=6)
    parser.add_argument("--horizon", type=int, default=86400)
    parser.add_argument("--negatives", type=int, default=96)
    parser.add_argument("--freshness", action="store_true")
    train(**vars(parser.parse_args()))
