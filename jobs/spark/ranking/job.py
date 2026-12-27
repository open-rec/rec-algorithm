"""
Train and evaluate a versioned rank artifact from cumulative Hive entity data.
"""

import argparse
import json
import os
import re
import shutil
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
import subprocess
import sys

from pyspark.sql import Window, functions as F

from jobs.spark.common.session import get_spark
from jobs.spark.common.io import (
    read_events_as_of,
    read_event_history,
    read_items,
    read_users,
    read_item_history,
    read_user_history,
)
from algorithm.feature.feature_catalog import select_training_features

from jobs.spark.ranking.point_in_time import materialize_point_in_time_samples_spark


def parser():
    result = argparse.ArgumentParser(
        description="OpenRec rank model training job"
    )
    result.add_argument("--date", required=True)
    result.add_argument("--revision", default="r001")
    result.add_argument("--scene", default="scene_0")
    result.add_argument(
        "--event-path", default="hdfs://namenode:8020/openrec/hive/event"
    )
    result.add_argument(
        "--item-path", default="hdfs://namenode:8020/openrec/hive/item"
    )
    result.add_argument(
        "--user-path", default="hdfs://namenode:8020/openrec/hive/user"
    )
    result.add_argument("--artifact-root", default="/models/releases")
    result.add_argument("--feature-selection", type=json.loads, default=None)
    result.add_argument("--epochs", type=int, default=5)
    result.add_argument("--batch-size", type=int, default=256)
    result.add_argument("--validation-ratio", type=float, default=0.2)
    result.add_argument("--min-auc", type=float, default=0.0)
    result.add_argument(
        "--model-type", choices=("lr", "fm", "lightgbm"), default="lr"
    )
    result.add_argument(
        "--target-type", choices=("item", "user"), default="item"
    )
    result.add_argument("--event-time", choices=("absolute", "relative"), default="absolute")
    result.add_argument("--factor-dim", type=int, default=8)
    result.add_argument("--max-events", type=int, default=200000)
    result.add_argument("--max-history-rows", type=int, default=5000000)
    result.add_argument(
        "--max-materialization-seconds", type=int, default=1800
    )
    result.add_argument("--user-label-window-days", type=int, default=7)
    return result


def _validate(args):
    args.feature_selection = select_training_features(
        args.model_type, args.target_type, args.feature_selection
    )
    if not re.match(r"^\d{4}-\d{2}-\d{2}$", args.date):
        raise ValueError("date must use YYYY-MM-DD")
    if not re.match(r"^r\d{3,}$", args.revision):
        raise ValueError("revision must look like r001")
    if not re.match(r"^[A-Za-z0-9_-]+$", args.scene):
        raise ValueError("scene contains unsupported characters")
    if not 0 <= args.min_auc <= 1 or not 0 < args.validation_ratio < 1:
        raise ValueError("invalid evaluation threshold or validation ratio")
    if not 1 <= args.factor_dim <= 256:
        raise ValueError("factor_dim must be between 1 and 256")
    if not 1 <= args.user_label_window_days <= 30:
        raise ValueError("user_label_window_days must be between 1 and 30")
    if (
        args.max_history_rows < args.max_events
        or args.max_materialization_seconds < 1
    ):
        raise ValueError("invalid PIT materialization resource gate")


def _freeze_feature_history(all_events, labelled_events):
    """Return a strictly-prior feature population and its auditable cutoff."""
    cutoff = labelled_events.agg(F.min("time").alias("cutoff")).first()[
        "cutoff"
    ]
    if cutoff is None:
        raise ValueError("rank training data has no labelled events")
    return all_events.filter(F.col("time") < F.lit(cutoff)), cutoff


def _user_pair_events(events, users, max_events):
    """
    Build balanced point-in-time U2U labels from active users in one label
    window.
    """
    user_ids = users.select(
        F.col("id").cast("string").alias("id")
    ).dropDuplicates()
    positive = (
        events.filter(F.col("type").isin("click", "buy", "collect"))
        .filter(F.col("user_id").isNotNull() & F.col("item_id").isNotNull())
        .select("scene", "user_id", "item_id", "time")
        .join(user_ids, F.col("user_id") == F.col("id"), "left_semi")
        .dropDuplicates()
    )
    pairs = (
        positive.alias("l")
        .join(
            positive.alias("r"),
            (F.col("l.scene") == F.col("r.scene"))
            & (F.col("l.item_id") == F.col("r.item_id"))
            & (F.col("l.user_id") != F.col("r.user_id")),
        )
        .select(
            F.col("l.user_id").alias("user_id"),
            F.col("r.user_id").alias("item_id"),
            F.greatest(F.col("l.time"), F.col("r.time")).alias("time"),
        )
        .groupBy("user_id", "item_id")
        .agg(F.min("time").alias("time"))
    )
    active_ids = positive.select(F.col("user_id").alias("id")).dropDuplicates()
    source_stats = pairs.groupBy("user_id").agg(
        F.count("*").alias("positive_count"), F.max("time").alias("label_time")
    )
    negative_rank = Window.partitionBy("user_id").orderBy(
        F.xxhash64("user_id", "item_id")
    )
    negatives = (
        active_ids.alias("l")
        .crossJoin(active_ids.alias("r"))
        .filter(F.col("l.id") != F.col("r.id"))
        .select(F.col("l.id").alias("user_id"), F.col("r.id").alias("item_id"))
        .join(
            pairs.select("user_id", "item_id"),
            ["user_id", "item_id"],
            "left_anti",
        )
        .join(source_stats, "user_id")
        .withColumn("rank", F.row_number().over(negative_rank))
        .filter(F.col("rank") <= F.col("positive_count"))
        .select("user_id", "item_id", F.col("label_time").alias("time"))
    )
    per_class_limit = max(1, max_events // 2)
    positives = (
        pairs.orderBy(F.xxhash64("user_id", "item_id"))
        .limit(per_class_limit)
        .withColumn("type", F.lit("click"))
    )
    negatives = (
        negatives.orderBy(F.xxhash64("user_id", "item_id"))
        .limit(per_class_limit)
        .withColumn("type", F.lit("expose"))
    )
    return (
        positives.unionByName(negatives)
        .withColumn(
            "trace_id", F.concat_ws("-", F.lit("u2u"), "user_id", "item_id")
        )
        .orderBy("time", "user_id", "item_id", "type")
    )


def run(args, spark=None):
    _validate(args)
    spark = get_spark("openrec-rank-train", spark, hive=True)
    business_day = datetime.strptime(args.date, "%Y-%m-%d").replace(
        tzinfo=timezone.utc
    )
    label_days = (
        args.user_label_window_days if args.target_type == "user" else 1
    )
    label_from = int(
        (business_day - timedelta(days=label_days - 1)).timestamp()
    )
    label_until = int((business_day + timedelta(days=1)).timestamp())
    # This immutable boundary makes reruns reproducible: mutations arriving
    # after the business
    # window closed cannot add, update, or retract labels retrospectively.
    label_observation_cutoff = label_until
    all_events = read_events_as_of(
        spark,
        date=args.date,
        path=args.event_path,
        observation_cutoff=label_observation_cutoff,
    )
    label_window = all_events.filter(
        (
            F.lit(True)
            if args.scene == "global"
            else F.col("scene") == args.scene
        )
        & (F.col("time") >= label_from)
        & (F.col("time") < label_until)
    )
    events = (
        label_window.filter(F.col("type").isin("click", "expose"))
        .orderBy(F.desc("time"))
        .limit(args.max_events)
    )
    input_label_count = events.count()

    # The provisional snapshot is used only while constructing labels. Full
    # entity histories and
    # behaviour up to the latest label are exported below and resolved for each
    # individual label.
    provisional_cutoff = events.agg(F.min("time").alias("cutoff")).first()[
        "cutoff"
    ]
    if provisional_cutoff is None:
        raise ValueError("rank training data has no labelled events")
    items = read_items(
        spark,
        date=args.date,
        cumulative=True,
        path=args.item_path,
        as_of_time=provisional_cutoff,
    ).filter(
        F.lit(True) if args.scene == "global" else F.col("scene") == args.scene
    )
    users = read_users(
        spark,
        date=args.date,
        cumulative=True,
        path=args.user_path,
        as_of_time=provisional_cutoff,
    )
    active_events = events
    if args.target_type == "user":
        active_events = _user_pair_events(label_window, users, args.max_events)
    constructed_label_count = active_events.count()
    label_bounds = active_events.agg(F.min("time"), F.max("time")).first()
    feature_cutoff_time, feature_until_time = label_bounds[0], label_bounds[1]
    if feature_cutoff_time is None or feature_until_time is None:
        raise ValueError(
            "rank training data has no labelled events "
            "after target construction"
        )
    feature_events = read_event_history(
        spark,
        date=args.date,
        path=args.event_path,
        until_time=feature_until_time,
    )
    items = read_item_history(
        spark,
        date=args.date,
        path=args.item_path,
        until_time=feature_until_time,
    ).filter(
        F.lit(True) if args.scene == "global" else F.col("scene") == args.scene
    )
    users = read_user_history(
        spark,
        date=args.date,
        path=args.user_path,
        until_time=feature_until_time,
    )
    history_rows = feature_events.count() + items.count() + users.count()
    if history_rows > args.max_history_rows:
        raise ValueError(
            "PIT history rows %d exceed gate %d"
            % (history_rows, args.max_history_rows)
        )
    started = time.monotonic()
    sample_events, sample_users, sample_items = (
        materialize_point_in_time_samples_spark(
            active_events, feature_events, users, items, args.target_type
        )
    )
    materialized_count = sample_events.count()
    elapsed = time.monotonic() - started
    if not materialized_count:
        raise ValueError(
            "rank training data is empty after point-in-time joins"
        )
    if elapsed > args.max_materialization_seconds:
        raise ValueError(
            "PIT materialization took %.1fs, exceeding gate %ds"
            % (elapsed, args.max_materialization_seconds)
        )
    version = "%s-%s" % (args.date.replace("-", ""), args.revision)
    dataset_dir = (
        Path(args.artifact_root).parent
        / "training"
        / args.target_type
        / args.scene
        / version
    )
    if dataset_dir.exists():
        shutil.rmtree(dataset_dir)
    dataset_dir.mkdir(parents=True)
    try:
        # Spark's default filesystem is HDFS. The trainer reads the driver's
        # shared model volume, which is not mounted on Spark executors.
        # Stream rows instead of collecting the entire dataset into memory.
        for frame, filename in (
            (sample_events, "events.jsonl"),
            (sample_users, "sample_users.jsonl"),
            (sample_items, "sample_items.jsonl"),
        ):
            with (dataset_dir / filename).open(
                "w", encoding="utf-8"
            ) as output:
                for row in frame.toJSON().toLocalIterator():
                    output.write(row + "\n")
        configuration = {
            "feature_selection": args.feature_selection,
            "event_time": args.event_time,
            "scene": args.scene,
            "version": version,
            "business_date": args.date,
            "revision": args.revision,
            "dataset_dir": str(dataset_dir),
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "validation_ratio": args.validation_ratio,
            "min_auc": args.min_auc,
            "model_type": args.model_type,
            "target_type": args.target_type,
            "factor_dim": args.factor_dim,
            "label_observation_cutoff": label_observation_cutoff,
            "input_label_count": input_label_count,
            "constructed_label_count": constructed_label_count,
            "materialized_label_count": materialized_count,
            "history_row_count": history_rows,
            "materialization_seconds": elapsed,
            "feature_cutoff_time": int(feature_cutoff_time),
            "feature_until_time": int(feature_until_time),
        }
        request_path = dataset_dir / "training-request.json"
        request_path.write_text(json.dumps(configuration))
        subprocess.run(
            [
                os.environ.get("RANK_TRAINING_PYTHON", sys.executable),
                "-m",
                "algorithm.rank.training",
                "--request",
                str(request_path),
                "--artifact-root",
                args.artifact_root,
            ],
            check=True,
        )
        manifest_path = (
            Path(args.artifact_root)
            / args.target_type
            / args.scene
            / version
            / "manifest.json"
        )
        manifest = json.loads(manifest_path.read_text())
        print("OPENREC_MODEL_MANIFEST=" + json.dumps(manifest, sort_keys=True))
        return manifest
    except Exception:
        shutil.rmtree(dataset_dir, ignore_errors=True)
        raise


if __name__ == "__main__":
    run(parser().parse_args())
