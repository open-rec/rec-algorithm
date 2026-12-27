import numpy as np
import pandas as pd
import pytest
from algorithm.feature.event_feature import aggregate_event_features
from algorithm.rank.replay import FEATURES, decision_features, samples


def events():
    return pd.DataFrame(
        [
            ("u", "a", 100, "expose"),
            ("v", "b", 101, "expose"),
            ("v", "c", 101, "expose"),
            ("u", "b", 201, "expose"),
            ("u", "b", 201, "click"),
            ("u", "c", 301, "expose"),
            ("u", "c", 301, "click"),
            ("v", "d", 302, "expose"),
        ],
        columns=["user_id", "item_id", "time", "type"],
    ).assign(trace_id=range(8), scene="s")


@pytest.mark.parametrize("entity", ["user", "item"])
def test_decision_features_match_strict_history_at_each_window_boundary(entity):
    data = events().sample(frac=1, random_state=123)
    key = entity + "_id"
    rows = pd.DataFrame(
        {
            key: (["u"] if entity == "user" else ["b"]) * 7,
            "decision": [100, 201, 202, 501, 3802, 86601, 604802],
        }
    )
    actual = decision_features(data, rows, entity)
    for i, row in rows.iterrows():
        before = data[data.time < row.decision]
        expected = aggregate_event_features(before, entity, row.decision)
        expected = expected[expected[key] == row[key]]
        values = np.zeros(len(FEATURES)) if expected.empty else expected[list(FEATURES)].iloc[0]
        np.testing.assert_allclose(actual.iloc[i], values)


def test_group_labels_are_unseen_decision_time_candidates():
    data = events()
    data.loc[len(data)] = ["v", "e", 120, "expose", 8, "s"]
    catalog = pd.DataFrame({"id": list("abcde"), "pub_time": [1, 2, 3, 4, 5]})
    params = {"snapshots": 2, "horizon": 100, "negatives": 3, "seed": 42}
    rows = samples(data, catalog, 400, **params)
    pd.testing.assert_frame_equal(rows, samples(data, catalog, 400, **params))
    assert rows.groupby("group").decision.first().tolist() == [201, 301]
    assert rows[rows.label == 1].item_id.tolist() == ["b", "c"]
    assert set(rows[rows.window == 1].item_id) == {"c", "e"}
    assert not set(rows.item_id) & {"a", "d"}
    with pytest.raises(ValueError, match="before cutoff"):
        samples(data, catalog, 302, **params)
    with pytest.raises(ValueError, match="unique"):
        samples(pd.concat([data, data]), catalog, 400, **params)


def test_scorer_rejects_regression(tmp_path):
    from algorithm.rank.lightgbm import load_lightgbm_scorer

    lgb = pytest.importorskip("lightgbm")
    booster = lgb.train(
        {"objective": "regression", "verbosity": -1, "num_threads": 1},
        lgb.Dataset(np.array([[0.0], [1.0]]), label=[0, 1]),
        num_boost_round=1,
    )
    path = tmp_path / "unknown.txt"
    booster.save_model(str(path))
    with pytest.raises(ValueError, match="unsupported serving objective"):
        load_lightgbm_scorer(path)


def test_feature_sidecar_hash_is_independent_of_dictionary_order(tmp_path):
    from algorithm.feature.feature_space import FeatureSpace

    selection = {"user": ["user.event_count"], "candidate": ["item.event_count"]}
    frame = pd.DataFrame({"event_count": [1, 2]})
    space = FeatureSpace.for_model("lightgbm", "item", selection).fit(frame, frame)
    space.save(tmp_path / "a.json")
    space.feature_definitions = dict(reversed(list(space.feature_definitions.items())))
    space.save(tmp_path / "b.json")
    assert (tmp_path / "a.json").read_bytes() == (tmp_path / "b.json").read_bytes()
