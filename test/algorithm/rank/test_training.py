import pandas as pd
import pytest

from algorithm.rank import training as trainer
from algorithm.rank.training import TrainingRequest


def test_materialized_rows_are_aligned_and_reject_incomplete_samples():
    events = pd.DataFrame(
        [
            {"_sample_id": "later", "time": 20},
            {"_sample_id": "earlier", "time": 10},
        ]
    )
    users = pd.DataFrame(
        [
            {"_sample_id": "earlier", "id": "u", "city": "old"},
            {"_sample_id": "later", "id": "u", "city": "new"},
        ]
    )
    items = pd.DataFrame(
        [
            {"_sample_id": "earlier", "id": "i", "weight": 1},
            {"_sample_id": "later", "id": "i", "weight": 2},
        ]
    )

    aligned_users, aligned_items = trainer._align_materialized_rows(
        events, users, items
    )
    assert aligned_users["city"].tolist() == ["new", "old"]
    assert aligned_items["weight"].tolist() == [2, 1]
    assert (
        trainer._latest_feature_rows(events, aligned_users).iloc[0]["city"]
        == "new"
    )

    with pytest.raises(ValueError, match="do not match"):
        trainer._align_materialized_rows(events, users.iloc[:1], items)


def test_materialized_rows_reject_duplicate_sample_identity():
    events = pd.DataFrame(
        [
            {"_sample_id": "same", "time": 10},
            {"_sample_id": "same", "time": 20},
        ]
    )
    rows = pd.DataFrame(
        [
            {"_sample_id": "same", "id": "u"},
            {"_sample_id": "other", "id": "u"},
        ]
    )
    with pytest.raises(ValueError, match="duplicate"):
        trainer._align_materialized_rows(events, rows, rows)


def test_train_request_requires_auditable_feature_cutoff():
    with pytest.raises(ValueError):
        TrainingRequest(
            scene="home",
            version="20260824-r001",
            business_date="2026-08-24",
            revision="r001",
            dataset_dir="/models/training/home/run",
        )

    request = TrainingRequest(
        scene="home",
        version="20260824-r001",
        business_date="2026-08-24",
        revision="r001",
        dataset_dir="/models/training/home/run",
        feature_cutoff_time=123,
        label_observation_cutoff=456,
        input_label_count=10,
        constructed_label_count=8,
    )
    assert request.feature_cutoff_time == 123
    assert request.constructed_label_count == 8


def test_train_request_accepts_lightgbm():
    request = training_request("/models/training/item/run").model_copy(
        update={"model_type": "lightgbm"}
    )
    assert request.model_type == "lightgbm"


def training_request(dataset):
    return TrainingRequest(
        scene="global",
        version="20260916-r001",
        business_date="2026-09-16",
        revision="r001",
        dataset_dir=str(dataset),
        feature_cutoff_time=123,
        label_observation_cutoff=456,
        input_label_count=10,
    )


def test_failed_training_cleans_staging_without_publishing(tmp_path):
    dataset = tmp_path / "training" / "run"
    dataset.mkdir(parents=True)
    releases = tmp_path / "releases"
    with pytest.raises(FileNotFoundError):
        trainer.train_release(training_request(dataset), releases)
    assert list((releases / "item" / "global").iterdir()) == []
    assert dataset.exists()


def test_existing_release_is_immutable(tmp_path):
    dataset = tmp_path / "training" / "run"
    dataset.mkdir(parents=True)
    releases = tmp_path / "releases"
    release = releases / "item" / "global" / "20260916-r001"
    release.mkdir(parents=True)
    manifest = release / "manifest.json"
    manifest.write_text('{"version": "retained"}')
    with pytest.raises(ValueError, match="already exists"):
        trainer.train_release(training_request(dataset), releases)
    assert manifest.read_text() == '{"version": "retained"}'
    assert dataset.exists()


def test_missing_selected_dynamic_features_cannot_be_silently_zero_filled(tmp_path):
    dataset = tmp_path / "training" / "run"
    dataset.mkdir(parents=True)
    pd.DataFrame([{"_sample_id": "e", "user_id": "u", "item_id": "i",
                   "time": 100, "type": "click"}]).to_json(
                       dataset / "events.jsonl", orient="records", lines=True)
    for name, row in (("users", {"id": "u", "age": 20}),
                      ("items", {"id": "i", "weight": 1})):
        pd.DataFrame([dict(row, _sample_id="e")]).to_json(
            dataset / ("sample_%s.jsonl" % name), orient="records", lines=True)
    request = training_request(dataset).model_copy(update={"feature_selection": {
        "user": ["user.age"], "candidate": ["item.weight"],
        "session": ["session.event_count"],
    }})
    with pytest.raises(ValueError, match="no materialized values: session.event_count"):
        trainer.train_release(request, tmp_path / "releases")


@pytest.mark.parametrize("model_type", ["lr", "fm", "lightgbm"])
def test_bootstrap_only_selects_materialized_seed_features(model_type):
    from tool.build_default_artifacts import _bootstrap_space
    users = pd.DataFrame([{"id": "u", "age": 20}])
    items = pd.DataFrame([{"id": "i", "weight": 1}])
    space = _bootstrap_space(model_type, "item", users, items).fit(users, items)
    assert space.selection == {"user": ["user.age"], "candidate": ["item.weight"]}
    assert space.context_width == 0 and space.session_width == 0
    assert space.transform_candidates(users, items).shape == (1, space.dim)


@pytest.mark.parametrize("partitioned", [False, True])
def test_json_records_preserve_numeric_time_features(tmp_path, partitioned):
    import json
    import numpy as np

    path = tmp_path / "samples.jsonl"
    if partitioned:
        path.mkdir()
        target = path / "part-00000.json"
        (path / "part-empty.json").write_text("")
    else:
        target = path
    target.write_text(json.dumps({
        "id": "001", "time": 1792048287,
        "event_first_time": 1792048000,
        "event_recency_time": 1.7976931348623157e308,
    }) + "\n")
    with np.errstate(over="raise", invalid="raise"):
        rows = trainer._read_records(path)
    assert rows.loc[0, "id"] == "001"
    assert rows.loc[0, "time"] == 1792048287
    assert rows.loc[0, "event_first_time"] == 1792048000
    assert rows.loc[0, "event_recency_time"] == pytest.approx(1.7976931348623157e308)
    assert not pd.api.types.is_datetime64_any_dtype(rows["event_first_time"])


def test_training_initialization_is_seeded_without_advancing_the_callers_rng():
    import torch
    from algorithm.rank.torch_model import seeded_model

    before = torch.get_rng_state()
    first = seeded_model(torch.nn.Linear, 4, 2)
    assert torch.equal(before, torch.get_rng_state())
    torch.rand(13)
    second = seeded_model(torch.nn.Linear, 4, 2)
    assert torch.equal(first.weight, second.weight)
    assert torch.equal(first.bias, second.bias)


def test_lightgbm_release_uses_samples_without_initializing_a_torch_model(tmp_path, monkeypatch):
    pytest.importorskip("lightgbm")
    dataset = tmp_path / "training" / "run"
    dataset.mkdir(parents=True)
    rows = range(10)
    for name, frame in {
        "events": [{"user_id": "u", "item_id": "i", "time": i,
                    "type": "click" if i % 2 else "expose"} for i in rows],
        "sample_users": [{"id": "u", "age": 20 + i} for i in rows],
        "sample_items": [{"id": "i", "weight": i + 1} for i in rows],
    }.items():
        pd.DataFrame(frame).assign(_sample_id=rows).to_json(
            dataset / (name + ".jsonl"), orient="records", lines=True,
        )
    monkeypatch.setattr(trainer, "seeded_model", lambda *a, **kw: pytest.fail("unexpected torch model"))
    request = training_request(dataset).model_copy(update={
        "model_type": "lightgbm", "epochs": 1,
        "feature_selection": {"user": ["user.age"], "candidate": ["item.weight"]},
    })
    manifest = trainer.train_release(request, tmp_path / "releases")
    assert manifest["metrics"]["training_samples"] == 8
    assert manifest["metrics"]["validation_samples"] == 2
    assert manifest["model"] == "lightgbm.txt"
