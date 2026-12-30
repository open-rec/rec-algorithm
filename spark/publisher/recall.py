"""Write Spark recall partitions to indexes managed by rec-console."""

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
