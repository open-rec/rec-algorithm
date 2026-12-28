import pandas as pd
import pytest

from algorithm.feature.item_feature import ItemFeature
from algorithm.feature.user_feature import UserFeature
from algorithm.rank.lr import LRRecModel
from test.support import data_path

items = pd.read_csv(data_path("item.csv"), header=0)
users = pd.read_csv(data_path("user.csv"), header=0)
events = pd.read_csv(data_path("event.csv"), header=0)


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    directory = tmp_path_factory.mktemp("lr")
    inputs = dict(user_feature=UserFeature(users=users, events=events),
                  item_feature=ItemFeature(items=items, events=events), events=events,
                  feature_file=directory / "lr.features.json", model_file=directory / "lr.pth")
    model = LRRecModel(**inputs)
    model.train(epoch_num=10, batch_size=256, learning_rate=0.003)
    model.save()
    return inputs, model


def test_train(trained):
    _, model = trained
    assert model.exists()


def test_inference(trained):
    inputs, model = trained
    restored = LRRecModel(**inputs)
    restored.load()
    reader, candidates = users["id"].iloc[0], items["id"].iloc[:5].tolist()
    scores = restored.score(reader, candidates)
    assert len(scores) == len(candidates)
    assert scores == pytest.approx(model.score(reader, candidates))
