import numpy as np
import pandas as pd
import pytest

from algorithm.feature.feature_space import HISTORY_AGE, NO_HISTORY, FeatureSpace
from tool.check_default_artifacts import training_recipe


def selection(target="item"):
    names = ("event_first_time", "event_last_time", "event_recency_seconds", "event_count")
    return {"user": ["user." + k for k in names], "candidate": [target + "." + k for k in names]}


@pytest.mark.parametrize("family", ["lr", "fm", "lightgbm"])
@pytest.mark.parametrize("target", ["item", "user"])
def test_relative_time_survives_clock_shift_and_preserves_missingness(family, target):
    frame = pd.DataFrame({
        "event_first_time": [100, 200, 0],
        "event_last_time": [130, 200, 0],
        "event_recency_seconds": [10, 0, 0],
        "event_count": [2, 1, 0],
    })
    space = FeatureSpace.for_model(family, target, selection(target), relative_time=True).fit(frame, frame)
    assert [c.kind for c in space.item_columns[:2]] == [HISTORY_AGE, NO_HISTORY]
    loaded = FeatureSpace.from_dict(space.to_dict())
    shifted = frame.copy()
    shifted.loc[:1, ["event_first_time", "event_last_time"]] += 1_700_000_000
    # Two observed ages of 40 and 0 seconds. Missing age gets the fitted mean
    # and a separate flag, even if the latest event happens right at the clock.
    expected = np.array([[1, 0], [-1, 0], [0, 1]], dtype=float)
    for transform in (loaded.transform_items, loaded.transform_users):
        np.testing.assert_array_equal(transform(frame)[:, :2], expected)
        np.testing.assert_array_equal(transform(frame), transform(shifted))


def test_no_observed_age_is_finite_and_incomplete_encoder_is_rejected():
    frame = pd.DataFrame({"event_count": [0]})
    space = FeatureSpace.for_model("lr", selection=selection(), relative_time=True).fit(frame, frame)
    np.testing.assert_array_equal(space.transform_users(frame)[0], [0, 1, 0, 0])
    payload = space.to_dict()
    payload["version"] = 2
    with pytest.raises(ValueError, match="relative event time"):
        FeatureSpace.from_dict(payload)
    payload = space.to_dict()
    payload["item"][0]["kind"] = "num"
    with pytest.raises(ValueError, match="relative event time"):
        FeatureSpace.from_dict(payload)


@pytest.mark.parametrize("version", [1, 2])
def test_legacy_spaces_and_custom_subsets_keep_their_encoding(version):
    frame = pd.DataFrame({"event_first_time": [100, 400], "event_last_time": [140, 400]})
    absolute = FeatureSpace.for_model("lr", selection=selection(), relative_time=False)
    payload = absolute.fit(frame, frame).to_dict()
    payload["version"] = version
    loaded = FeatureSpace.from_dict(payload)
    np.testing.assert_array_equal(loaded.transform_users(frame)[:, 0], [-1, 1])
    subset = {"user": ["user.event_first_time"], "candidate": ["item.event_last_time"]}
    with pytest.raises(ValueError, match="relative event time requires"):
        FeatureSpace.for_model("lr", selection=subset, relative_time=True)
    custom = FeatureSpace.for_model("lr", selection=subset).fit(frame, frame)
    np.testing.assert_array_equal(custom.transform_items(frame)[:, 0], [-1, 1])


def test_recipe_distinguishes_controls_from_relative_time():
    assert training_recipe(8, 8, .7)["event_time"] == "absolute"
    assert training_recipe(8, 8, .7, "relative") != training_recipe(8, 8, .7)
    with pytest.raises(ValueError, match="event time"):
        training_recipe(8, 8, .7, "typo")


def test_bootstrap_control_removes_only_the_item_first_time():
    from tool.build_default_artifacts import _bootstrap_space

    frame = pd.DataFrame({
        "event_first_time": [10], "event_last_time": [20],
        "event_recency_seconds": [30], "event_count": [2],
    })
    original = _bootstrap_space("lightgbm", "item", frame, frame)
    control = _bootstrap_space("lightgbm", "item", frame, frame, "drop-item-first")
    relative = _bootstrap_space("lightgbm", "item", frame, frame, "relative")
    assert relative.selection == original.selection
    assert control.selection["user"] == original.selection["user"]
    assert control.selection["candidate"] == [
        key for key in original.selection["candidate"] if key != "item.event_first_time"
    ]
    assert relative.dim == original.dim == control.dim + 1
    assert not any(c.kind == HISTORY_AGE for c in original.item_columns)
    assert any(c.kind == HISTORY_AGE for c in relative.item_columns)
