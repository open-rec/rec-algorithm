"""Entity-level behavioural features derived from the event stream.

The result is deliberately a flat, stable table: it can be written to the offline user/item
feature table and copied to Redis without requiring rank-engine to read the event stream.
"""

import numpy as np
import pandas as pd

from algorithm.feature.feature_catalog import FeatureCatalog


DAY_SECONDS = 24 * 60 * 60


def _behavior_contract():
    catalog = FeatureCatalog.load()
    definitions = [value for value in catalog.features.values()
                   if value.get("entity") == "user" and value.get("group") == "behavior"
                   and value.get("materialization", {}).get("online")
                   and value.get("source", {}).get("logical_entity") == "event"]
    window_features = tuple(
        (value["name"], value["aggregation"])
        for value in definitions
        if value.get("aggregation", {}).get("window_seconds")
        and value.get("aggregation", {}).get("operator") != "ratio"
    )
    rate_features = tuple(
        (value["name"], value["aggregation"])
        for value in definitions
        if value.get("aggregation", {}).get("operator") == "ratio"
    )
    event_types = dict.fromkeys(
        value["aggregation"]["filter"]["type"] for value in definitions
        if value.get("aggregation", {}).get("filter")
    )
    return tuple(event_types), window_features, rate_features


DEFAULT_EVENT_TYPES, WINDOW_FEATURES, RATE_FEATURES = _behavior_contract()


def event_feature_columns(counterpart_name, event_types=DEFAULT_EVENT_TYPES):
    columns = [
        "event_count", "event_value_sum", "event_value_mean", "event_active_days",
        "event_unique_scene_count", f"event_unique_{counterpart_name}_count",
        "event_first_time", "event_last_time", "event_recency_seconds",
    ]
    columns.extend(name for name, _ in WINDOW_FEATURES)
    columns.extend(f"event_{event_type}_count" for event_type in event_types)
    columns.append("event_click_rate")
    columns.extend(name for name, _ in RATE_FEATURES)
    return columns


def aggregate_event_features(events, entity="user", as_of_time=None,
                             event_types=DEFAULT_EVENT_TYPES):
    """Aggregate events by user or item, returning one row per observed entity.

    ``as_of_time`` makes snapshots reproducible and prevents events after the snapshot from leaking
    in. When omitted, the newest valid event timestamp is used.
    """
    if entity not in ("user", "item"):
        raise ValueError("entity must be 'user' or 'item'")
    key = f"{entity}_id"
    counterpart = "item" if entity == "user" else "user"
    columns = [key] + event_feature_columns(counterpart, event_types)
    if events is None or events.empty or key not in events.columns:
        return pd.DataFrame(columns=columns)

    frame = events.copy()
    raw_time = frame["time"] if "time" in frame else pd.Series(np.nan, index=frame.index)
    frame["time"] = pd.to_numeric(raw_time, errors="coerce")
    integral_time = np.isfinite(frame["time"]) & (frame["time"] == np.floor(frame["time"]))
    frame = frame[frame[key].notna() & frame["time"].notna() & integral_time].copy()
    if frame.empty:
        return pd.DataFrame(columns=columns)
    snapshot = float(frame["time"].max()) if as_of_time is None else float(as_of_time)
    frame = frame[frame["time"] <= snapshot].copy()
    if frame.empty:
        return pd.DataFrame(columns=columns)

    event_id = frame.get("event_id", pd.Series("", index=frame.index)).fillna("").astype(str)
    trace = frame.get("trace_id", pd.Series("", index=frame.index)).fillna("").astype(str)
    fallback = (frame.get("user_id", pd.Series("", index=frame.index)).astype(str) + "\x1f" +
                frame.get("item_id", pd.Series("", index=frame.index)).astype(str) + "\x1f" +
                frame.get("scene", pd.Series("", index=frame.index)).fillna("").astype(str) + "\x1f" +
                frame.get("type", pd.Series("", index=frame.index)).fillna("").astype(str) + "\x1f" +
                frame["time"].astype("int64").astype(str) + "\x1f" + trace)
    frame["_event_identity"] = np.where(event_id.str.strip().ne(""), "event:" + event_id,
                                         "fields:" + fallback)
    frame = frame.drop_duplicates("_event_identity", keep="first")
    raw_value = frame["value"] if "value" in frame else pd.Series(0.0, index=frame.index)
    frame["value_num"] = pd.to_numeric(raw_value, errors="coerce").replace([np.inf, -np.inf], 0).fillna(0.0)
    if "scene" not in frame:
        frame["scene"] = ""
    frame["scene"] = frame["scene"].fillna("").astype(str).str.strip().replace("", np.nan)
    frame["event_day"] = np.floor(frame["time"] / DAY_SECONDS)
    grouped = frame.groupby(key, sort=False)
    result = grouped.agg(
        event_count=(key, "size"),
        event_value_sum=("value_num", "sum"),
        event_value_mean=("value_num", "mean"),
        event_active_days=("event_day", "nunique"),
        event_unique_scene_count=("scene", "nunique"),
        event_first_time=("time", "min"),
        event_last_time=("time", "max"),
    )
    counterpart_key = f"{counterpart}_id"
    if counterpart_key in frame.columns:
        result[f"event_unique_{counterpart}_count"] = grouped[counterpart_key].nunique()
    else:
        result[f"event_unique_{counterpart}_count"] = 0
    result["event_recency_seconds"] = snapshot - result["event_last_time"]

    for name, aggregation in WINDOW_FEATURES:
        recent = frame[frame["time"] >= snapshot - aggregation["window_seconds"]]
        event_filter = aggregation.get("filter", {}).get("type")
        if event_filter is not None:
            recent = recent[recent.get("type", "") == event_filter]
        if aggregation["operator"] == "sum":
            values = recent.groupby(key)["value_num"].sum()
        else:
            values = recent.groupby(key).size()
        result[name] = values.reindex(result.index, fill_value=0)

    event_type = frame.get("type", pd.Series("", index=frame.index)).fillna("").astype(str)
    for name in event_types:
        counts = frame[event_type == name].groupby(key).size()
        result[f"event_{name}_count"] = counts.reindex(result.index, fill_value=0)
    click_count = result.get("event_click_count", pd.Series(0, index=result.index))
    expose_count = result.get("event_expose_count", pd.Series(0, index=result.index))
    labelled_count = click_count + expose_count
    result["event_click_rate"] = np.where(
        labelled_count > 0, click_count / labelled_count, 0.0)
    for name, aggregation in RATE_FEATURES:
        recent = frame
        seconds = aggregation.get("window_seconds")
        if seconds is not None:
            recent = recent[recent["time"] >= snapshot - seconds]
        recent_type = recent.get("type", pd.Series("", index=recent.index)) \
            .fillna("").astype(str)
        numerator = recent[recent_type == aggregation["numerator_type"]] \
            .groupby(key).size().reindex(result.index, fill_value=0)
        denominator = recent[recent_type == aggregation["denominator_type"]] \
            .groupby(key).size().reindex(result.index, fill_value=0)
        result[name] = np.divide(numerator, denominator,
                                 out=np.zeros(len(result), dtype=float),
                                 where=denominator.to_numpy() > 0)
    return result.reset_index()[columns]


def enrich_entity_features(entities, events=None, entity="user", as_of_time=None,
                           event_types=DEFAULT_EVENT_TYPES):
    """Left join behavioural columns onto a user/item table, zero-filling unseen entities."""
    if entities is None:
        return None
    result = entities.copy()
    counterpart = "item" if entity == "user" else "user"
    feature_columns = event_feature_columns(counterpart, event_types)
    if events is not None:
        aggregated = aggregate_event_features(events, entity, as_of_time, event_types)
        # Recomputing a snapshot replaces stale columns rather than creating _x/_y duplicates.
        result = result.drop(columns=[c for c in feature_columns if c in result.columns])
        result = result.merge(aggregated, how="left", left_on="id", right_on=f"{entity}_id")
        result = result.drop(columns=[f"{entity}_id"], errors="ignore")
    # New entities often have no event history. Allocate their zero columns
    # together instead of inserting and converting each constant separately.
    missing = []
    for column in dict.fromkeys(feature_columns):
        if column in result.columns:
            result[column] = pd.to_numeric(result[column], errors="coerce").fillna(0.0)
        else:
            missing.append(column)
    if missing:
        result = result.reindex(columns=[*result.columns, *missing], fill_value=0.0)
    return result
