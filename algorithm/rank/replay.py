"""Decision-time features and chronological learning-to-rank groups for public replays."""

import numpy as np
import pandas as pd

DAY = 86400
FEATURES = (
    "event_count",
    "event_first_time",
    "event_last_time",
    "event_recency_seconds",
    "event_click_count",
    "event_expose_count",
    "event_count_1d",
    "event_count_7d",
    "event_expose_count_5m",
    "event_expose_count_1h",
    "event_expose_count_24h",
    "event_ctr",
    "event_ctr_1d",
    "event_ctr_7d",
)


def _history(t, clicks, now):
    end = t.searchsorted(now, side="left")
    active = end > 0
    last = t[np.maximum(0, end - 1)]

    def counts(seconds):
        start = t.searchsorted(now - seconds, side="left")
        n = end - start
        positives = clicks[end] - clicks[start]
        return n, n - positives, positives

    def rate(positives, impressions):
        return np.divide(positives, impressions, out=np.zeros(len(end)), where=impressions > 0)

    daily, views_day, clicks_day = counts(DAY)
    weekly, views_week, clicks_week = counts(7 * DAY)
    positives = clicks[end]
    views = end - positives
    return np.vstack(
        (
            end,
            active * t[0],
            active * last,
            active * (now - last),
            positives,
            views,
            daily,
            weekly,
            counts(300)[1],
            counts(3600)[1],
            views_day,
            rate(positives, views),
            rate(clicks_day, views_day),
            rate(clicks_week, views_week),
        )
    )


def decision_features(events, rows, entity):
    """Match aggregate_event_features on the prefix strictly before each decision."""
    key = entity + "_id"
    # Inputs are the public adapter's unique, paired expose/click events.
    timeline = events.sort_values("time", kind="stable")
    histories = timeline.groupby(key).indices
    times = timeline.time.to_numpy()
    click = (timeline.type == "click").to_numpy()
    decisions = rows.decision.to_numpy()
    result = np.zeros((len(FEATURES), len(rows)), dtype=np.float64)
    for identifier, positions in rows.groupby(key).indices.items():
        indices = histories.get(identifier)
        if indices is None:
            continue
        t = times[indices]
        clicks = np.r_[0, np.cumsum(click[indices])]
        result[:, positions] = _history(t, clicks, decisions[positions])
    return pd.DataFrame(result.T, columns=FEATURES)


def samples(events, items, cutoff, *, snapshots, horizon, negatives, seed):
    """Group unseen items by user and first request in each non-overlapping label window."""
    if min(negatives, horizon) < 1 or snapshots < 2:
        raise ValueError("need negatives, a positive horizon and at least two snapshots")
    start = cutoff - snapshots * horizon
    if (
        events.empty
        or events.time.min() >= start
        or events.time.max() >= cutoff
        or not pd.api.types.is_integer_dtype(events.time)
        or not events.type.isin(["expose", "click"]).all()
        or events[["time", "user_id", "item_id", "trace_id"]].isna().any().any()
        or events.duplicated(["user_id", "item_id", "trace_id", "type", "time"]).any()
    ):
        raise ValueError("expected unique public replay history strictly before cutoff")
    catalog = pd.Index(items.id)
    if not catalog.is_unique or not events.item_id.isin(catalog).all():
        raise ValueError("inconsistent history and catalog")
    rng = np.random.default_rng(seed)
    first = events.groupby("item_id").time.min().reindex(catalog).to_numpy()
    published = items.pub_time.to_numpy()
    groups = []
    seen_windows = set()
    for user, history in events.groupby("user_id"):
        t = history.time.to_numpy()
        item = catalog.get_indexer(history.item_id)
        clicked = (history.type == "click").to_numpy()
        for window in range(snapshots):
            lower = start + horizon * window
            current = (t >= lower) & (t < lower + horizon)
            if not (current & clicked).any():
                continue
            decision = t[current].min()
            if not (t < decision).any():
                continue
            eligible = (first < decision) & (published < decision)
            eligible[item[t < decision]] = False
            positive = np.unique(item[current & clicked])
            positive = positive[eligible[positive]]
            eligible[positive] = False
            pool = np.flatnonzero(eligible)
            if not len(positive) or not len(pool):
                continue
            negative = rng.choice(pool, min(negatives, len(pool)), replace=False)
            ids = np.r_[positive, negative]
            order = rng.permutation(len(ids))  # no positive-first tie bias
            groups.append(
                (user, decision, window, catalog.to_numpy()[ids[order]], order < len(positive))
            )
            seen_windows.add(window)
    if len(seen_windows) != snapshots:
        raise ValueError("each snapshot must have at least one trainable group")
    sizes = [len(g[3]) for g in groups]
    return pd.DataFrame(
        {
            "group": np.repeat(np.arange(len(groups)), sizes),
            "user_id": np.repeat([g[0] for g in groups], sizes),
            "decision": np.repeat([g[1] for g in groups], sizes),
            "window": np.repeat([g[2] for g in groups], sizes),
            "item_id": np.concatenate([g[3] for g in groups]),
            "label": np.concatenate([g[4] for g in groups]).astype(np.int32),
        }
    )
