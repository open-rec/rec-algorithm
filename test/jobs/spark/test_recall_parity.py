import math
import json

import pandas as pd
import pytest

pyspark = pytest.importorskip("pyspark")
from pyspark.sql import SparkSession

from algorithm.recall.hot import Hot
from algorithm.recall.content_i2i import ContentBasedI2I
from algorithm.recall.item_cf_i2i import ItemBasedI2I
from algorithm.recall.user_cf_u2i import UserBasedCF
from jobs.spark.recall.content import content_i2i
from jobs.spark.recall.popularity import hot
from jobs.spark.recall.collaborative import item_cf_i2i, user_cf_u2i
from jobs.spark.common.io import read_items, read_users, resolve_event_history
from jobs.spark.ranking.job import _freeze_feature_history, _user_pair_events
from jobs.spark.ranking.point_in_time import materialize_point_in_time_samples_spark


@pytest.fixture(scope="module")
def spark():
    session = SparkSession.builder.master("local[2]").appName("openrec-parity").getOrCreate()
    yield session
    session.stop()


def events():
    return pd.DataFrame([
        ("e1", "u1", "a", 1, "click", "1", "home"),
        ("e2", "u1", "b", 2, "click", "1", "home"),
        ("e3", "u2", "a", 3, "click", "1", "home"),
        ("e4", "u2", "c", 4, "click", "1", "home"),
        ("e4", "u2", "c", 4, "click", "1", "home"),
    ], columns=["id", "user_id", "item_id", "time", "type", "value", "scene"])


def test_hot_matches_local_formula(spark):
    source = events()
    local = {row.item: row.score for row in Hot(source, 10).recall()}
    distributed = {row.item: row.score for row in hot(spark.createDataFrame(source), 10).collect()}
    assert distributed == local


def test_i2i_matches_local_formula(spark):
    source = events()
    local = ItemBasedI2I(source).dump_i2i(10)
    distributed = {(row.left_item, row.right_item): row.score
                   for row in item_cf_i2i(spark.createDataFrame(source), 10).collect()}
    for left, neighbours in local.items():
        for right, score in neighbours:
            assert math.isclose(distributed[(left, right)], score, rel_tol=1e-12)


def test_user_cf_matches_local_formula(spark):
    source = events()
    local = UserBasedCF(source, recall_size=10).dump_user_recall()
    distributed = {(row.user, row.item): row.score
                   for row in user_cf_u2i(spark.createDataFrame(source), 10).collect()}
    for user, candidates in local.items():
        for item, score in candidates:
            assert math.isclose(distributed[(user, item)], score, rel_tol=1e-12)


def test_content_matches_local_formula(spark):
    source = pd.DataFrame([
        ("a", "home", "movie/action", "hero,space", "space hero"),
        ("b", "home", "movie/action", "hero", "another hero"),
        ("c", "home", "book/history", "ancient", "old world"),
    ], columns=["id", "scene", "category", "tags", "title"])
    local = ContentBasedI2I(source).dump_i2i(10)
    distributed = {(row.left_item, row.right_item): row.score
                   for row in content_i2i(spark.createDataFrame(source), 10).collect()}
    for left, neighbours in local.items():
        for right, score in neighbours:
            assert math.isclose(distributed[(left, right)], score, rel_tol=1e-12)


def test_feature_history_is_strictly_before_every_label(spark):
    source = spark.createDataFrame([
        ("past", 99), ("first-label", 100), ("future", 101),
    ], ["id", "time"])
    labels = source.filter("time >= 100")

    history, cutoff = _freeze_feature_history(source, labels)

    assert cutoff == 100
    assert [(row.id, row.time) for row in history.collect()] == [("past", 99)]


def test_user_pair_labels_are_balanced_and_keep_source_label_time(spark):
    source = spark.createDataFrame([
        ("home", "u1", "a", 10, "click"),
        ("home", "u2", "a", 11, "collect"),
        ("home", "u3", "c", 30, "click"),
    ], ["scene", "user_id", "item_id", "time", "type"])
    users = spark.createDataFrame([("u1",), ("u2",), ("u3",), ("inactive",)], ["id"])

    labels = _user_pair_events(source, users, max_events=20).collect()

    positives = [row for row in labels if row.type == "click"]
    negatives = [row for row in labels if row.type == "expose"]
    assert len(positives) == len(negatives) == 2
    assert {(row.user_id, row.item_id) for row in positives} == {("u1", "u2"), ("u2", "u1")}
    assert {row.item_id for row in negatives} == {"u3"}
    assert {row.time for row in negatives} == {11}
    assert all("inactive" not in (row.user_id, row.item_id) for row in labels)


def test_entity_snapshots_respect_second_cutoff_and_millisecond_mutations(spark, tmp_path):
    item_path = str(tmp_path / "items")
    user_path = str(tmp_path / "users")
    before_item = json.dumps({
        "schemaVersion": 1, "entityType": "item", "operation": "INSERT",
        "occurredAt": 1000000000000, "data": {"id": "i", "scene": "home", "weight": 1},
    })
    after_item = json.dumps({
        "schemaVersion": 1, "entityType": "item", "operation": "UPDATE",
        "occurredAt": 2000000000000, "data": {"id": "i", "scene": "home", "weight": 9},
    })
    before_user = json.dumps({
        "schemaVersion": 1, "entityType": "user", "operation": "INSERT",
        "occurredAt": 1000000000000, "data": {"id": "u", "city": "before"},
    })
    after_user = json.dumps({
        "schemaVersion": 1, "entityType": "user", "operation": "UPDATE",
        "occurredAt": 2000000000000, "data": {"id": "u", "city": "after"},
    })
    spark.createDataFrame([(before_item, "1970-01-01"), (after_item, "1970-01-01")],
                          ["json", "dt"]).write.partitionBy("dt").mode("overwrite").text(item_path)
    spark.createDataFrame([(before_user, "1970-01-01"), (after_user, "1970-01-01")],
                          ["json", "dt"]).write.partitionBy("dt").mode("overwrite").text(user_path)

    items = read_items(spark, date="1970-01-01", cumulative=True,
                       path=item_path, as_of_time=1500000000)
    users = read_users(spark, date="1970-01-01", cumulative=True,
                       path=user_path, as_of_time=1500000000)

    assert items.select("id", "weight").first().asDict() == {"id": "i", "weight": 1.0}
    assert users.select("id", "city").first().asDict() == {"id": "u", "city": "before"}


def test_label_population_uses_fixed_observation_cutoff_and_delete_wins_tie(spark):
    rows = [
        ("e1", "u", "i", "s", "click", "t1", 100, "INSERT", 110, "d1"),
        # Future update must not rewrite the label at observation cutoff 150.
        ("e1", "u", "i", "s", "expose", "t1", 100, "UPDATE", 200, "d2"),
        # A late-arriving old event is invisible because its mutation arrived after the cutoff.
        ("late", "u", "i", "s", "click", "t2", 90, "INSERT", 170, "d2"),
        ("tie", "u", "i", "s", "click", "t3", 120, "INSERT", 140, "d1"),
        ("tie", "u", "i", "s", "click", "t3", 120, "DELETE", 140, "d1"),
    ]
    frame = spark.createDataFrame(rows, ["event_id", "user_id", "item_id", "scene", "type",
                                          "trace_id", "time", "_operation",
                                          "_effective_time", "dt"])
    actual = resolve_event_history(frame, 150).select("event_id", "type").collect()
    assert [row.asDict() for row in actual] == [{"event_id": "e1", "type": "click"}]


@pytest.mark.parametrize("publication,expected_ages", [
    ("missing", [0.0, 0.0]),
    (None, [0.0, 0.0]),
    (50, [50 / 3600, 150 / 3600]),
    (250, [0.0, 0.0]),
])
def test_spark_materializes_aligned_point_in_time_features(spark, publication, expected_ages):
    labels = spark.createDataFrame([
        ("l1", "u", "i", "s", "expose", 100, "x1"),
        ("l2", "u", "i", "s", "click", 200, "x2"),
    ], ["event_id", "user_id", "item_id", "scene", "type", "time", "trace_id"])
    history = spark.createDataFrame([
        ("e1", "legacy1", "u", "i", "s", "click", "1", 50, "h1", "INSERT", 60, 60, "d1"),
        ("e2", "legacy2", "u", "i", "s", "click", "1", 150, "h2", "INSERT", 160, 160, "d1"),
    ], ["event_id", "id", "user_id", "item_id", "scene", "type", "value", "time",
        "trace_id", "_operation", "_mutation_time", "_effective_time", "dt"])
    users = spark.createDataFrame([
        ("u", "old", "INSERT", 10, 10, "d1"),
        ("u", "new", "UPDATE", 150, 150, "d1"),
    ], ["id", "city", "_operation", "_mutation_time", "_effective_time", "dt"])
    items = spark.createDataFrame([
        ("i", "s", 1.0, "INSERT", 10, 10, "d1"),
    ], ["id", "scene", "weight", "_operation", "_mutation_time", "_effective_time", "dt"])
    if publication != "missing":
        from pyspark.sql import functions as F
        items = items.withColumn("pub_time", F.lit(publication).cast("long"))

    out_labels, out_users, out_items = materialize_point_in_time_samples_spark(
        labels, history, users, items)
    assert out_labels.count() == 2
    user_rows = {row._sample_id: row for row in out_users.collect()}
    first, second = user_rows["l1"], user_rows["l2"]
    assert (first.city, first.event_count) == ("old", 1.0)
    assert (second.city, second.event_count) == ("new", 2.0)
    item_rows = sorted(out_items.collect(), key=lambda row: row._sample_id)
    assert [row.event_count for row in item_rows] == [1.0, 2.0]
    assert [row.content_age_hours for row in item_rows] == pytest.approx(expected_ages)


def test_behavior_resolves_latest_mutation_before_event_time_filter(spark):
    from jobs.spark.ranking.point_in_time import _behavior
    labels = spark.createDataFrame([("sample", "u", 100)],
                                   "_sample_id string, user_id string, _label_time long")
    history = spark.createDataFrame([
        ("e", "u", "i", "s", "click", "2", 50, 60, "INSERT", "d", "t"),
        ("e", "u", "i", "s", "click", "2", 150, 80, "UPDATE", "d", "t"),
    ], "event_id string, user_id string, item_id string, scene string, type string, "
       "value string, time long, _effective_time long, _operation string, dt string, trace_id string")
    assert _behavior(labels, history, "user_id", "item_id").count() == 0


def test_event_reader_preserves_new_optional_fields_and_old_typed_tables(spark):
    from jobs.spark.common.io import read_entity, EVENT_FIELDS
    spark.createDataFrame([('{"userId":"u","itemId":"i","sessionId":"s",'
                            '"requestId":"r","position":3}',)], ["json"]).createOrReplaceTempView("audit_events")
    row = read_entity(spark, "audit_events", EVENT_FIELDS).first()
    assert (row.session_id, row.request_id, row.position) == ("s", "r", 3)
    legacy = read_entity(spark, "audit_events", EVENT_FIELDS).drop(
        "session_id", "request_id", "position")
    legacy.createOrReplaceTempView("audit_legacy_events")
    row = read_entity(spark, "audit_legacy_events", EVENT_FIELDS).first()
    assert row.session_id is None and row.position is None


def test_global_labels_without_event_id_keep_distinct_scene_identity(spark):
    labels = spark.createDataFrame([
        ("", "u", "i", scene, "expose", 100, "trace") for scene in ("a", "b")
    ], ["event_id", "user_id", "item_id", "scene", "type", "time", "trace_id"])
    history = spark.createDataFrame([], "event_id string, id string, user_id string, "
        "item_id string, scene string, type string, value string, time long, trace_id string, "
        "_operation string, _mutation_time long, _effective_time long, dt string")
    users = spark.createDataFrame([("u", "INSERT", 1, 1, "d")],
        ["id", "_operation", "_mutation_time", "_effective_time", "dt"])
    items = spark.createDataFrame([("i", "INSERT", 1, 1, "d")],
        ["id", "_operation", "_mutation_time", "_effective_time", "dt"])
    rows, _, _ = materialize_point_in_time_samples_spark(labels, history, users, items)
    actual = rows.select("_sample_id", "scene").collect()
    assert len(actual) == 2
    assert len({row._sample_id for row in actual}) == 2


def test_user_candidate_behavior_uses_candidate_identity(spark):
    from jobs.spark.ranking.point_in_time import _behavior
    labels = spark.createDataFrame([("sample", "source", "candidate", 100)],
        "_sample_id string, user_id string, item_id string, _label_time long")
    history = spark.createDataFrame([
        ("e1", "source", "i", "s", "click", "1", 50, 50, "INSERT", "d", "t1"),
        ("e2", "candidate", "i", "s", "buy", "9", 60, 60, "INSERT", "d", "t2"),
    ], "event_id string, user_id string, item_id string, scene string, type string, "
       "value string, time long, _effective_time long, _operation string, dt string, trace_id string")
    row = _behavior(labels, history, "user_id", "item_id", "item_id").first()
    assert row.event_click_count == 0
    assert row.event_buy_count == 1
    assert row.event_value_sum == 9
    from pyspark.sql import functions as F
    full_labels = labels.withColumn("time", F.col("_label_time")).withColumn(
        "type", F.lit("click")).withColumn("scene", F.lit("s")).withColumn(
        "trace_id", F.lit("label")).drop("_sample_id", "_label_time")
    users = spark.createDataFrame([
        ("source", "INSERT", 0, "d"), ("candidate", "INSERT", 0, "d")
    ], "id string, _operation string, _effective_time long, dt string")
    items = spark.createDataFrame([("i", 30.0, "INSERT", 0, "d")],
        "id string, price double, _operation string, _effective_time long, dt string")
    _, _, candidates = materialize_point_in_time_samples_spark(
        full_labels, history, users, items, target_type="user")
    candidate = candidates.first()
    assert candidate.event_buy_count == 1
    assert candidate.event_click_count == 0
    assert candidate.event_buy_price_mean == 30


def test_mutation_millis_win_before_delete_and_business_time(spark, tmp_path):
    from jobs.spark.common.io import read_events, read_event_history, read_item_history
    from jobs.spark.ranking.point_in_time import _as_of_entities

    second = 1700000000
    partition = tmp_path / "dt=2023-11-14"
    partition.mkdir()
    rows = []
    for key, later in [("tie", 100), ("later", 900)]:
        for suffix, reverse in [("1", False), ("2", True)]:
            identity = key + suffix
            changes = [("DELETE", 100, {}), ("INSERT", later, {"pubTime": second - 5})]
            for operation, millis, fields in reversed(changes) if reverse else changes:
                rows.append(json.dumps(dict(
                    schemaVersion=1, operation=operation, occurredAt=1000 * second + millis,
                    data=dict(id=identity, eventId=identity, time=second - 1, **fields))))
    (partition / "rows").write_text("\n".join(rows))
    source = dict(path=str(tmp_path), date="2023-11-14")
    labels = spark.createDataFrame([(key, second, key) for key in ["tie1", "tie2", "later1", "later2"]],
                                   ["item_id", "_label_time", "_sample_id"])
    for frame, column in [
        (read_items(spark, cumulative=True, **source), "id"),
        (read_events(spark, cumulative=True, **source), "event_id"),
        (resolve_event_history(read_event_history(spark, **source), second), "event_id"),
        (_as_of_entities(labels, read_item_history(spark, **source), "item_id", "it"), "_sample_id"),
    ]:
        assert sorted(row[0] for row in frame.select(column).collect()) == ["later1", "later2"]


def test_embedding_retry_and_multi_scene_failure_preserve_active(spark, monkeypatch):
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock
    from publisher import spark as publisher

    frame = spark.createDataFrame(
        [("a", "i", [1.0]), ("b", "j", [2.0])], ["scene", "item", "vector"])
    client = Mock()
    monkeypatch.setitem(sys.modules, "elasticsearch", SimpleNamespace(Elasticsearch=lambda *a, **kw: client))
    indexes, serving, docs = {}, {}, {}
    es = client.indices
    es.exists_alias.side_effect = lambda name: name in serving
    es.get_alias.side_effect = lambda name: {serving[name]: {}}
    es.exists.side_effect = lambda index: index in indexes
    es.create.side_effect = lambda index, mappings: indexes.update({index: {"mappings": mappings}})
    es.get_mapping.side_effect = lambda index: {index: indexes[index]}
    es.delete.side_effect = lambda index: indexes.pop(index)
    client.count.side_effect = lambda index: {"count": len(docs[index])}

    def activate(actions):
        for action in actions:
            if "add" in action:
                add = action["add"]
                serving[add["alias"]] = add["index"]
        return {"acknowledged": True}

    def write(data, created, *_):
        for row in data.collect():
            docs[created[row.scene]] = [row.vector] if not (row.scene == "b" and fail) else []

    fail = False
    es.update_aliases.side_effect = activate
    writer = Mock(side_effect=write)
    monkeypatch.setattr(publisher, "_write_embeddings", writer)
    assert publisher.publish_embedding(frame, [], revision="r001") == [
        "a-item-seq-emb-index", "b-item-seq-emb-index"]
    active = {name: docs[name] for name in serving.values()}
    assert len(active) == 2
    assert publisher.publish_embedding(frame, [], revision="r001") == [
        "a-item-seq-emb-index", "b-item-seq-emb-index"]
    with pytest.raises(ValueError, match="new revision"):
        publisher.publish_embedding(frame.filter("scene = 'a'"), [], revision="r001")
    assert writer.call_count == 1
    fail = True
    with pytest.raises(RuntimeError, match="documents"):
        publisher.publish_embedding(frame, [], revision="r002")
    assert es.update_aliases.call_count == 1
    assert set(indexes) == set(active)
    assert {name: docs[name] for name in serving.values()} == active
