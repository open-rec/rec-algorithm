import pytest

pyspark = pytest.importorskip("pyspark")
from pyspark.sql import SparkSession


@pytest.fixture
def spark():
    session = SparkSession.builder.master("local[2]").appName("embedding-publish").getOrCreate()
    yield session
    session.stop()


def test_embedding_retry_and_multi_scene_failure_preserve_active(spark, monkeypatch):
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock
    from spark.publisher import embedding as publisher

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
