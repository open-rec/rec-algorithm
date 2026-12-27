"""Build or reuse the complete deployable ``model`` bundle from raw OpenRec CSVs."""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Subset

from algorithm.feature.item_feature import ItemFeature
from algorithm.feature.feature_catalog import FeatureCatalog, select_training_features
from algorithm.feature.feature_space import FeatureSpace
from algorithm.feature.user_feature import UserFeature
from algorithm.rank.fm import FMRecModel
from algorithm.rank.lightgbm import LightGBMBinaryModel
from algorithm.rank.lr import LRRecModel, TRAINING_SEED, seeded_model
from algorithm.rank.lr import EventDataSet
from tool.gen_recall_data import generate as generate_recall


from tool.check_default_artifacts import (
    SCHEMA_VERSION, BUILD_VERSION, EVENT_TIME_MODES, REQUIRED, OPTIONAL, output_names_valid, training_recipe,
)

RECALL_REQUIRED = tuple(name for name in REQUIRED if name.startswith("recall/"))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def input_hashes(data_dir):
    return {name: sha256(Path(data_dir) / name) for name in ("user.csv", "item.csv", "event.csv")}


def catalog_provenance():
    catalog = FeatureCatalog.load()
    return {"catalog_version": catalog.version, "catalog_sha256": catalog.sha256}


def reusable(model_root, inputs, catalog=None, include_text_embeddings=False, recipe=None):
    root = Path(model_root)
    catalog = catalog or catalog_provenance()
    manifest_path = root / "default.manifest.json"
    if not manifest_path.is_file() or any(not (root / name).is_file() for name in REQUIRED):
        return False
    try:
        manifest = json.loads(manifest_path.read_text())
        return (manifest.get("schema_version") == SCHEMA_VERSION
                and manifest.get("build_version") == BUILD_VERSION
                and (recipe is None or manifest.get("training") == recipe)
                and manifest.get("inputs") == inputs
                and all(manifest.get(name) == value for name, value in catalog.items())
                and output_names_valid(manifest.get("outputs", {}))
                and (not include_text_embeddings
                     or all(name in manifest["outputs"] for name in OPTIONAL))
                and all(sha256(root / name) == digest
                        for name, digest in manifest.get("outputs", {}).items()))
    except (OSError, ValueError):
        return False


def reusable_recall(model_root, inputs):
    """Recall does not depend on the rank feature catalog; preserve it when raw data is unchanged."""
    root = Path(model_root)
    try:
        manifest = json.loads((root / "default.manifest.json").read_text())
        outputs = manifest.get("outputs", {})
        return (manifest.get("inputs") == inputs
                and all((root / name).is_file() and outputs.get(name) == sha256(root / name)
                        for name in RECALL_REQUIRED))
    except (OSError, ValueError):
        return False


def copy_optional_recall(model_root, stage, inputs):
    """Preserve verified title vectors independently of rank/catalog rebuilds."""
    model_root, stage = Path(model_root), Path(stage)
    try:
        previous = json.loads((model_root / "default.manifest.json").read_text())
    except (OSError, ValueError):
        return []
    copied = []
    for name in OPTIONAL:
        source = model_root / name
        if (previous.get("inputs", {}).get("item.csv") == inputs["item.csv"]
                and source.is_file()
                and previous.get("outputs", {}).get(name) == sha256(source)):
            (stage / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, stage / name)
            copied.append(name)
    return copied


def _bootstrap_space(model_type, target_type, users, candidates, event_time="absolute"):
    """Seed models use only features present in the deterministic CSV snapshot."""
    catalog = FeatureCatalog.load()
    supported = select_training_features(model_type, target_type)
    selection = {}
    for role, frame in (("user", users), ("candidate", candidates)):
        selection[role] = [feature_id for feature_id in supported[role]
                           if catalog.require(feature_id)["name"] in frame
                           and frame[catalog.require(feature_id)["name"]].notna().any()]
    if event_time == "drop-item-first" and target_type == "item":
        selection["candidate"].remove("item.event_first_time")
    return FeatureSpace.for_model(model_type, target_type, selection,
                                  relative_time=event_time == "relative")


def _train(model_class, model_type, users, candidates, feature_events, labels, cutoff, stage,
           epochs, factor_dim, min_auc, target_type="item", event_time="absolute"):
    model_file = stage / "rank" / target_type / model_type / (model_type + ".pth")
    feature_file = stage / "rank" / target_type / model_type / (model_type + ".features.json")
    kwargs = {"factor_dim": factor_dim} if model_type == "fm" else {}
    candidate_features = (ItemFeature(candidates, feature_events, cutoff) if target_type == "item"
                          else UserFeature(candidates, feature_events, cutoff))
    user_features = UserFeature(users, feature_events, cutoff)
    candidate_frame = (candidate_features.items if target_type == "item"
                       else candidate_features.users)
    space = _bootstrap_space(model_type, target_type, user_features.users, candidate_frame, event_time)
    model = seeded_model(model_class, user_features, candidate_features, labels,
                        scene=target_type, model_file=model_file, feature_file=feature_file,
                        target_type=target_type, feature_space=space, **kwargs)
    if not len(model.dataset) or model.dataset.positive_rate in (0.0, 1.0):
        raise ValueError("%s training requires non-empty click and unclicked-expose labels" % model_type)
    model.train(epoch_num=epochs, batch_size=256, val_ratio=.2)
    _, validation = model._split(val_ratio=.2, seed=TRAINING_SEED)
    auc = model.evaluate(validation, batch_size=256)
    if auc is None:
        raise ValueError("%s validation AUC is undefined" % model_type)
    if auc < min_auc:
        raise ValueError("%s validation AUC %.6f is below %.6f" % (model_type, auc, min_auc))
    model.save()
    feature_space = model.dataset.feature_space
    manifest = {
        "training_seed": TRAINING_SEED,
        "version": "default", "scene": target_type, "model_type": model_type,
        "target_type": target_type,
        "created_at": datetime.now(timezone.utc).isoformat(), "status": "evaluated",
        "feature_cutoff_time": cutoff, "model": model_file.name, "feature": feature_file.name,
        "feature_selection": feature_space.selection,
        "feature_set": feature_space.feature_set, "catalog_version": feature_space.catalog_version,
        "catalog_sha256": feature_space.catalog_sha256,
        "feature_sha256": sha256(feature_file), "input_dim": model.model.dim,
        "metrics": {"auc": auc, "positive_rate": model.dataset.positive_rate,
                    "samples": len(model.dataset), "feature_dim": model.model.dim,
                    **({"factor_dim": model.model.factor_dim} if model_type == "fm" else {})},
        "gate": {"min_auc": min_auc, "passed": True},
    }
    (stage / "rank" / target_type / model_type / (model_type + ".manifest.json")).write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def _lightgbm_matrix(dataset, indices, batch_size=4096):
    """Encode one deterministic dataset slice without exposing fitted internals."""
    subset = Subset(dataset, np.asarray(indices, dtype=int).tolist())
    features, labels = [], []
    for users, candidates, batch_labels in DataLoader(subset, batch_size=batch_size):
        features.append(np.concatenate((users.numpy(), candidates.numpy()), axis=1))
        labels.append(batch_labels.numpy())
    return np.concatenate(features), np.concatenate(labels)


def _train_lightgbm(users, candidates, feature_events, labels, cutoff, stage,
                    min_auc, target_type="item", event_time="absolute"):
    """Train a binary LightGBM default artifact over the shared FeatureSpace."""
    model_file = stage / "rank" / target_type / "lightgbm" / "lightgbm.txt"
    feature_file = stage / "rank" / target_type / "lightgbm" / "lightgbm.features.json"
    candidate_features = (ItemFeature(candidates, feature_events, cutoff)
                          if target_type == "item"
                          else UserFeature(candidates, feature_events, cutoff))
    user_features = UserFeature(users, feature_events, cutoff)
    candidate_frame = (candidate_features.items if target_type == "item"
                       else candidate_features.users)
    feature_space = _bootstrap_space("lightgbm", target_type, user_features.users, candidate_frame, event_time)
    dataset = EventDataSet(
        user_features, candidate_features, labels,
        feature_space=feature_space, target_type=target_type,
    )
    if not len(dataset) or dataset.positive_rate in (0.0, 1.0):
        raise ValueError("lightgbm training requires non-empty click and unclicked-expose labels")
    training, validation = dataset.split_indices(.2)
    x_train, y_train = _lightgbm_matrix(dataset, training)
    x_validation, y_validation = _lightgbm_matrix(dataset, validation)
    model = LightGBMBinaryModel(
        n_estimators=300, learning_rate=.05, num_leaves=31,
        min_child_samples=50, random_state=TRAINING_SEED, deterministic=True, force_col_wise=True,
    ).fit(x_train, y_train, validation=(x_validation, y_validation, None))
    predictions = model.predict_proba(x_validation)
    auc = roc_auc_score(y_validation, predictions)
    if auc < min_auc:
        raise ValueError("lightgbm validation AUC %.6f is below %.6f" % (auc, min_auc))
    model.save(model_file)
    dataset.feature_space.save(feature_file)
    manifest = {
        "training_seed": TRAINING_SEED,
        "version": "default", "scene": target_type, "model_type": "lightgbm",
        "target_type": target_type,
        "created_at": datetime.now(timezone.utc).isoformat(), "status": "evaluated",
        "feature_cutoff_time": cutoff, "model": model_file.name,
        "feature": feature_file.name,
        "feature_selection": dataset.feature_space.selection,
        "feature_set": dataset.feature_space.feature_set,
        "catalog_version": dataset.feature_space.catalog_version,
        "catalog_sha256": dataset.feature_space.catalog_sha256,
        "feature_sha256": sha256(feature_file), "input_dim": dataset.feature_dim,
        "metrics": {"auc": auc, "positive_rate": dataset.positive_rate,
                    "samples": len(dataset), "feature_dim": dataset.feature_dim,
                    "n_estimators": 300},
        "gate": {"min_auc": min_auc, "passed": True},
    }
    (stage / "rank" / target_type / "lightgbm" / "lightgbm.manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def _user_pair_labels(events, users):
    """Derive balanced U2U supervision from shared positive item behaviour."""
    positive_events = events[events["type"].isin(("click", "buy", "collect"))].copy()
    pairs = positive_events.merge(positive_events, on=["scene", "item_id"], suffixes=("", "_r"))
    pairs = pairs[pairs["user_id"] != pairs["user_id_r"]]
    positives = pairs[["user_id", "user_id_r", "time"]].drop_duplicates(
        ["user_id", "user_id_r"]).rename(columns={"user_id_r": "item_id"})
    positives["type"] = "click"
    ids = users["id"].dropna().astype(str).drop_duplicates().tolist()
    all_pairs = pd.DataFrame([(left, right) for left in ids for right in ids if left != right],
                             columns=["user_id", "item_id"])
    negatives = all_pairs.merge(positives[["user_id", "item_id"]].assign(hit=True),
                                how="left", on=["user_id", "item_id"])
    negatives = negatives[negatives["hit"].isna()].drop(columns="hit").head(len(positives))
    negatives["type"] = "expose"
    negatives["time"] = int(pd.to_numeric(events["time"], errors="coerce").max())
    result = pd.concat([positives, negatives], ignore_index=True)
    result = result.sample(frac=1.0, random_state=TRAINING_SEED).reset_index(drop=True)
    result["time"] = range(len(result))
    result["trace_id"] = ["u2u-%d" % index for index in range(len(result))]
    if result.empty or result["type"].nunique() != 2:
        raise ValueError("user rank training requires shared positive behaviour and negative pairs")
    return result


def build(data_dir, model_root, epochs=8, factor_dim=8, min_auc=.70, force=False,
          include_text_embeddings=False, event_time="absolute"):
    data_dir, model_root = Path(data_dir).resolve(), Path(model_root).resolve()
    inputs = input_hashes(data_dir)
    catalog = catalog_provenance()
    if epochs < 1 or factor_dim < 1 or not 0 <= min_auc <= 1:
        raise ValueError("invalid bootstrap training settings")
    recipe = training_recipe(epochs, factor_dim, min_auc, event_time)
    if not force and reusable(model_root, inputs, catalog, include_text_embeddings, recipe):
        return {"status": "reused", "model_root": str(model_root), "inputs": inputs}
    model_root.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".default-build-", dir=str(model_root)))
    try:
        for name in REQUIRED:
            (stage / name).parent.mkdir(parents=True, exist_ok=True)
        users = pd.read_csv(data_dir / "user.csv")
        items = pd.read_csv(data_dir / "item.csv")
        events = pd.read_csv(data_dir / "event.csv")
        times = pd.to_numeric(events["time"], errors="coerce").dropna()
        if times.empty:
            raise ValueError("event.csv has no valid timestamps")
        cutoff = int(times.quantile(.8))
        feature_events = events[pd.to_numeric(events["time"], errors="coerce") < cutoff]
        labels = events[pd.to_numeric(events["time"], errors="coerce") >= cutoff]

        # Replay serves at the outer split, while fitting still uses the earlier inner split.
        as_of = recipe.get("replay_epoch_seconds", cutoff)
        history = feature_events
        if "replay_epoch_seconds" in recipe:
            if len(times) != len(events) or times.max() >= as_of:
                raise ValueError("all replay training events must precede the replay cutoff")
            history = events
        user_snapshot = UserFeature(users, history, as_of).users.copy()
        item_snapshot = ItemFeature(items, history, as_of).items.copy()
        user_snapshot.insert(1, "as_of_time", as_of)
        item_snapshot.insert(1, "as_of_time", as_of)
        for family in ("lr", "fm", "lightgbm"):
            user_snapshot.to_csv(stage / "rank/item" / family / "user_feature.csv", index=False)
            item_snapshot.to_csv(stage / "rank/item" / family / "item_feature.csv", index=False)
            user_snapshot.to_csv(stage / "rank/user" / family / "user_feature.csv", index=False)
        _train(LRRecModel, "lr", users, items, feature_events, labels, cutoff, stage,
               epochs, factor_dim, min_auc, "item", event_time)
        _train(FMRecModel, "fm", users, items, feature_events, labels, cutoff, stage,
               epochs, factor_dim, min_auc, "item", event_time)
        _train_lightgbm(users, items, feature_events, labels, cutoff, stage,
                        min_auc, "item", event_time)
        user_labels = _user_pair_labels(events, users)
        _train(LRRecModel, "lr", users, users, feature_events, user_labels, cutoff, stage,
               epochs, factor_dim, 0.0, "user", event_time)
        _train(FMRecModel, "fm", users, users, feature_events, user_labels, cutoff, stage,
               epochs, factor_dim, 0.0, "user", event_time)
        _train_lightgbm(users, users, feature_events, user_labels, cutoff, stage,
                        0.0, "user", event_time)
        if reusable_recall(model_root, inputs):
            for name in RECALL_REQUIRED:
                shutil.copy2(model_root / name, stage / name)
        else:
            generate_recall(data_dir / "item.csv", data_dir / "event.csv", stage / "recall",
                            user_file=data_dir / "user.csv")

        selected = list(REQUIRED)
        selected.extend(copy_optional_recall(model_root, stage, inputs))
        if include_text_embeddings and not all(name in selected for name in OPTIONAL):
            from tool.gen_text_embedding_data import generate
            generate(data_dir / "item.csv", stage / "recall/item")
            selected.extend(name for name in OPTIONAL if name not in selected)
        outputs = {name: sha256(stage / name) for name in selected}
        manifest = {"schema_version": SCHEMA_VERSION, "build_version": BUILD_VERSION,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "source": "rec-algorithm/tool/build_default_artifacts.py",
                    "feature_cutoff_time": cutoff, "inputs": inputs, "outputs": outputs,
                    "training": recipe,
                    **catalog}
        for name in selected:
            target = model_root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(stage / name, target)
        for name in OPTIONAL:
            if name not in selected:
                (model_root / name).unlink(missing_ok=True)
        (model_root / "default.manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        return {"status": "built", "model_root": str(model_root), "inputs": inputs,
                "feature_cutoff_time": cutoff}
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--model-root", required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--factor-dim", type=int, default=8)
    parser.add_argument("--min-auc", type=float, default=.70)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--include-text-embeddings", action="store_true",
                        help="generate optional Qwen title vectors (requires text extra and weights)")
    parser.add_argument("--event-time", choices=EVENT_TIME_MODES, default="absolute",
                        help="compare relative time or drop-item-first against the absolute baseline")
    args = parser.parse_args()
    print(json.dumps(build(args.data, args.model_root, args.epochs, args.factor_dim,
                           args.min_auc, args.force, args.include_text_embeddings, args.event_time),
                     sort_keys=True))


if __name__ == "__main__":
    main()
