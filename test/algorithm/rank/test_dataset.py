import numpy as np
import pandas as pd
import pytest
import torch

from algorithm.feature.feature_space import FeatureSpace
from algorithm.feature.item_feature import ItemFeature
from algorithm.feature.user_feature import UserFeature
from algorithm.rank.dataset import EventDataSet


@pytest.mark.parametrize("materialized", [False, True])
def test_matrix_matches_torch_rows_including_dynamic_features(materialized):
    users = pd.DataFrame([{"id": "u", "age": 20}])
    items = pd.DataFrame([{"id": "i", "weight": 1}])
    events = pd.DataFrame([
        {"user_id": "u", "item_id": "i", "time": time, "type": kind}
        for time, kind in [(30, "click"), (10, "click"), (20, "expose")]
    ])
    space = FeatureSpace.for_model("lightgbm", selection={
        "user": ["user.age"], "candidate": ["item.weight"], "session": ["session.event_count"],
    })
    aligned = {}
    if materialized:
        aligned = dict(
            sample_users=pd.DataFrame({"id": ["u"] * 3, "age": [30, 10, 20]}),
            sample_items=pd.DataFrame({"id": ["i"] * 3, "weight": [3, 1, 2]}),
            sample_sessions=pd.DataFrame({"event_count": [3, 1, 2]}),
        )
    dataset = EventDataSet(UserFeature(users), ItemFeature(items), events, space, **aligned)
    indices = [1, 0, 2, 1]
    matrix, labels = dataset.matrix(indices)
    assert matrix.dtype == labels.dtype == np.float32
    assert matrix.shape == (4, space.dim)
    assert labels.tolist() == [0, 1, 1, 0]
    for row, idx in zip(matrix, indices):
        user, item, _ = dataset[idx]
        np.testing.assert_array_equal(row, torch.cat((user, item)).numpy())
    if materialized:
        assert matrix[0, -1] != matrix[1, -1]
    empty, labels = dataset.matrix([])
    assert empty.shape == (0, space.dim) and labels.shape == (0,)
