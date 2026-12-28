"""Spark partition publishers matching rec-server's Redis and Elasticsearch contracts."""

import json
import urllib.error
import urllib.request


def _console_request(console_url, path, payload):
    request = urllib.request.Request(
        console_url.rstrip("/") + path,
        data=json.dumps(payload).encode(),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.loads(response.read().decode())
    except urllib.error.HTTPError as error:
        detail = error.read().decode(errors="replace")
        raise RuntimeError("rec-console returned HTTP %s: %s" % (error.code, detail)) from error


def publish_recall(frame, kind, business_date, revision="r001", hosts=None, user=None,
                   password=None, verify_certs=True, ca_certs=None,
                   console_url="http://rec-console:8095", max_index_versions=2):
    """Write the staging index prepared by rec-console, then ask it to activate the release."""
    hosts = hosts or ["https://elasticsearch:9200"]
    expected_count = frame.count()
    if expected_count <= 0:
        raise ValueError("refusing to publish an empty %s recall table" % kind)
    release = _console_request(console_url, "/api/recall/releases/prepare", {
        "algorithm": kind, "business_date": business_date, "revision": revision,
    })
    index = release["index"]

    def write(rows):
        from elasticsearch import Elasticsearch, helpers
        es = Elasticsearch(hosts, basic_auth=(user, password) if user else None,
                           verify_certs=verify_certs, ca_certs=ca_certs)

        def actions():
            for row in rows:
                if kind == "query-title-emb":
                    yield {"_index": index, "_id": row.item,
                           "_source": {"id": row.item, "vector": list(row.vector)}}
                    continue
                if kind in ("item-search", "user-search"):
                    entity = "user" if kind == "user-search" else "item"
                    value = getattr(row, entity)
                    source = {"scene": row.scene, entity: value, "text": row.text}
                    doc_id = "%s:%s" % (row.scene, value)
                else:
                    source = {"scene": row.scene, "score": float(row.score)}
                if kind in ("item-cf-i2i", "content-i2i"):
                    source.update(left_item=row.left_item, right_item=row.right_item)
                    doc_id = "%s:%s:%s" % (row.scene, row.left_item, row.right_item)
                elif kind == "user-cf-u2i":
                    source.update(user=row.user, item=row.item)
                    doc_id = "%s:%s:%s" % (row.scene, row.user, row.item)
                elif kind in ("user-cf-u2u", "content-u2u", "user-als-u2u"):
                    source.update(left_user=row.left_user, right_user=row.right_user)
                    doc_id = "%s:%s:%s" % (row.scene, row.left_user, row.right_user)
                elif kind not in ("item-search", "user-search"):
                    source["item"] = row.item
                    doc_id = "%s:%s" % (row.scene, row.item)
                    if kind == "new":
                        source["publish_time"] = int(row.publish_time)
                        source["expire_time"] = int(getattr(row, "expire_time", 0) or 0)
                yield {"_index": index, "_id": doc_id, "_source": source}

        try:
            helpers.bulk(es, actions())
        finally:
            es.close()

    if release.get("writable", True):
        frame.repartition("item" if kind == "query-title-emb" else "scene").foreachPartition(write)
    return _console_request(console_url, "/api/recall/releases/activate", {
        "algorithm": kind,
        "index": index,
        "expected_documents": expected_count,
        "max_index_versions": max_index_versions,
    })


def _embedding_signature(row):
    import hashlib
    vector = [float(value) for value in row.vector]
    if not row.scene or not row.item or not vector:
        raise ValueError("scene, item and vector are required")
    payload = json.dumps([row.item, vector], allow_nan=False, separators=(",", ":"))
    checksum = int.from_bytes(hashlib.sha256(payload.encode()).digest(), "big")
    return row.scene, (len(vector), 1, checksum)


def _merge_signatures(left, right):
    if left[0] != right[0]:
        raise ValueError("inconsistent vector dimensions")
    # Commutative so repartitioning and task retries cannot change a release.
    return left[0], left[1] + right[1], (left[2] + right[2]) % (1 << 256)


def _alias_targets(client, alias):
    if not client.indices.exists_alias(name=alias):
        return []
    return sorted(client.indices.get_alias(name=alias).keys())


def _write_embeddings(frame, indexes, hosts, options):
    def write(rows):
        from elasticsearch import Elasticsearch, helpers
        es = Elasticsearch(hosts, **options)
        try:
            actions = ({"_index": indexes[row.scene], "_id": row.item,
                        "_source": {"id": row.item, "vector": [float(v) for v in row.vector]}}
                       for row in rows)
            helpers.bulk(es, actions)
        finally:
            es.close()

    frame.repartition("scene").foreachPartition(write)


def publish_embedding(frame, hosts, user=None, password=None, verify_certs=True,
                      ca_certs=None, index_suffix="item-seq-emb-index",
                      business_date=None, revision="r001", max_index_versions=2):
    """Stage immutable scene indexes. Switch the entire batch only after validation."""
    import hashlib
    import logging
    import re
    from elasticsearch import Elasticsearch

    version = (business_date or "legacy").replace("-", "")
    if not re.fullmatch(r"(?:[0-9]{8}|legacy)", version) or not re.fullmatch(r"r[0-9]{3,}", revision):
        raise ValueError("invalid embedding release")
    options = dict(basic_auth=(user, password) if user else None,
                   verify_certs=verify_certs, ca_certs=ca_certs)
    client = Elasticsearch(hosts, **options)
    created = {}
    switching = False
    data = frame.select("scene", "item", "vector").persist()
    try:
        signatures = dict(data.rdd.map(_embedding_signature).reduceByKey(_merge_signatures).collect())
        if not signatures:
            raise ValueError("refusing to publish an empty embedding table")
        digest = hashlib.sha256(json.dumps(signatures, sort_keys=True).encode()).hexdigest()
        actions = []
        obsolete = {}
        for scene, (dim, expected, _) in sorted(signatures.items()):
            alias = "%s-%s" % (scene, index_suffix)
            if not re.fullmatch(r"[a-z0-9][a-z0-9_.-]*", alias):
                raise ValueError("invalid embedding alias")
            name = "%s-%s-%s" % (alias, version, revision)
            old = _alias_targets(client, alias)
            if client.indices.exists(index=name):
                meta = client.indices.get_mapping(index=name)[name]["mappings"].get("_meta", {})
                if (old != [name] or meta.get("batch") != digest
                        or client.count(index=name)["count"] != expected):
                    raise ValueError("embedding release exists, use a new revision: " + name)
                continue
            previous = list(old)
            if len(old) == 1:
                mapping = client.indices.get_mapping(index=old[0])[old[0]]["mappings"]
                previous.extend(mapping.get("_meta", {}).get("previous", []))
            keep = max(2, max_index_versions) - 1
            obsolete[alias] = previous[keep:]
            client.indices.create(index=name, mappings={
                "_meta": {"batch": digest, "previous": previous[:keep]},
                "properties": {
                    "id": {"type": "keyword"},
                    "vector": {"type": "dense_vector", "dims": dim,
                               "index": True, "similarity": "cosine"},
                },
            })
            created[scene] = name
            for target in old:
                actions.append({"remove": {"index": target, "alias": alias, "must_exist": True}})
            if not old and client.indices.exists(index=alias):
                actions.append({"remove_index": {"index": alias}})
            actions.append({"add": {"index": name, "alias": alias}})
        aliases = ["%s-%s" % (scene, index_suffix) for scene in sorted(signatures)]
        if not created:
            return aliases
        if len(created) != len(signatures):
            raise ValueError("partially active embedding release, use a new revision")
        _write_embeddings(data, created, hosts, options)
        for scene, name in created.items():
            client.indices.add_block(index=name, block="write")
            client.indices.refresh(index=name)
            expected = signatures[scene][1]
            actual = int(client.count(index=name)["count"])
            if actual != expected:
                raise RuntimeError("embedding index %s has %d documents, expected %d" %
                                   (name, actual, expected))
        # A lost acknowledgement may still mean success. Never delete after this point.
        switching = True
        result = client.indices.update_aliases(actions=actions)
        if not result.get("acknowledged") or result.get("errors"):
            raise RuntimeError("embedding alias update needs verification")
        for alias, expired in obsolete.items():
            for index in expired:
                if not re.fullmatch(re.escape(alias) + r"-(?:[0-9]{8}|legacy)-r[0-9]{3,}", index):
                    continue
                if client.indices.exists(index=index) and not client.indices.get_alias(index=index)[index]["aliases"]:
                    client.indices.delete(index=index)
        return aliases
    except Exception:
        if not switching:
            for name in created.values():
                try:
                    client.indices.delete(index=name)
                except Exception:
                    logging.exception("could not clean staging index %s", name)
        raise
    finally:
        data.unpersist()
        client.close()
