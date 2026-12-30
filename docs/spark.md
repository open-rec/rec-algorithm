# Spark jobs and publication

[OpenRec Algorithms](../README.md)

Run the examples from the `rec-algorithm` root after [installing the dependencies](development.md#install) for your workload.

## Training image

The distribution workspace selects `OPENREC_TRAINING_DEVICE=cpu`. The CPU build
uses an isolated Python environment at `/opt/conda` and leaves Spark's own Python
packages in place. The original CUDA build stage remains the source default.
The Cluster `--gpu` flag selects GPU inference independently of offline training.

## Execution modes

Local mode remains the fast feedback path: existing classes under `algorithm/` accept pandas
frames and produce `ScoreItem` objects or model artifacts. Spark mode is an execution layer, not a
second algorithm library: it reads the Hive entity contract, applies the same deduplication and
scoring rules, writes versionable Parquet/Hive results, and can publish them to the online stores.

```text
data-processor -> Hive ODS/DWD -> spark -> Hive/Parquet artifacts
                                            -> versioned Elasticsearch recall tables
                                            -> Elasticsearch embeddings
```

Start the HTTP runner with `python -m spark.runner`. The HTTP routes, job parameters and
`openrec-spark-recall` CLI are unchanged. For manual submissions, replace the old
`jobs/spark/` script prefix with `spark/`. The two publishers now live in
`spark.publisher.recall` and `spark.publisher.embedding`.

Run the following from `/opt/openrec` in the runner image. The bundled ZIP contains
the runtime modules and feature definitions needed on the driver and executors.

```shell
spark-submit --master spark://spark-master:7077 \
  --py-files rec-algorithm.zip \
  spark/recall/job.py hot \
  --event-table openrec.event_entity \
  --date 2026-08-18 --output-table openrec.recall_hot --size 2000 --publish

spark-submit --master spark://spark-master:7077 \
  --py-files rec-algorithm.zip \
  spark/recall/job.py item_cf_i2i \
  --event-table openrec.event_entity \
  --date 2026-08-18 --output-table openrec.recall_item_cf_i2i --size 20 --publish

spark-submit --master spark://spark-master:7077 \
  --py-files rec-algorithm.zip \
  spark/recall/job.py item_seq_emb \
  --event-table openrec.event_entity \
  --date 2026-08-18 --output-table openrec.recall_item_seq_emb --vector-size 64 --publish \
  --es-password "$ELASTIC_PASSWORD" --es-ca-certs /path/to/ca.crt
```

Use `new` with `--item-table openrec.item_entity`. Output schemas are stable:

- hot/new: `scene, item, score`
- new also carries `publish_time` and `expire_time` in Unix seconds. Zero expiry is unbounded.
  Daily jobs select enabled items visible at the end of the UTC business day before
  taking the per-scene top K. The serving reader applies expiry again at request time.
  Existing snapshots without an expiry field remain readable.
- item_cf_i2i: `scene, left_item, right_item, score`
- content_i2i: `scene, left_item, right_item, score`
- user_cf_u2i: `scene, user, item, score`
- item_seq_emb: `scene, item, vector`
- text_search: `scene, item, text` or `scene, user, text` (`target_type=user`)
- user_cf_u2u/content_u2u/user_als_u2u: `scene, left_user, right_user, score`; the ALS job
  publishes to `user-als-u2u` for the serving `user_als_u2u` channel

All source and result tables are partitioned by UTC `dt`. `--date` defaults to yesterday, so a
daily scheduler can invoke the same command without calculating a date; passing it explicitly is
recommended for backfills and reproducibility. Source reads use the cumulative warehouse snapshot
through `--date`, not just that day's partition: events are de-duplicated and accumulated, while
items are collapsed to their latest mutation and latest `DELETE` tombstones are excluded. Every
recall algorithm then semi-joins its events with this active item snapshot before scoring, so
deleted items do not consume hot/`item_cf_i2i`/`user_cf_u2i`/`item_seq_emb` resources or get published online.
In cluster mode the runner reads the daily ODS directories directly with `--event-path` and
`--item-path`. This preserves Hive-style partition discovery and reads source data directly from
HDFS without requiring metastore table reads. The runner uses Spark 4.0.4. Result data is written
beneath `--output-path`, remains partitioned by
the requested day, and uses dynamic partition overwrite so rerunning one day does not rewrite other
result partitions. Table-based reads and writes remain available for compatible metastores.

## Publish retrieval indexes

With `--publish`, non-vector algorithms are staged under their serving table names:
`hot`, `new`, `item-cf-i2i`, `content-i2i`, `user-cf-u2i`, `user-cf-u2u`, `content-u2u`, and
`user-als-u2u`. Physical indexes use
`openrec-recall-{tableName}-{YYYYMMDD}-{revision}`. `rec-console` creates the staging index before
Spark writes it, then verifies the document count, atomically moves
`openrec-recall-{tableName}-active`, and removes versions beyond the configured retention after the
switch succeeds. The active version plus one previous physical index are retained by default. Use
`--revision r002` for a rerun that must coexist with r001, and `--max-index-versions` to change the
maximum number of loaded physical indexes. Scene remains a document field and query condition; it
is never part of the physical index name.

Embedding publishes one versioned physical index per scene as
`{scene}-item-seq-emb-index-{YYYYMMDD}-{revision}` and atomically moves the legacy serving name
`{scene}-item-seq-emb-index` as an alias after document-count validation. The previous version is
retained. The sequence publisher seals and counts every scene before a single alias update.
The recall job returns the aliases in this batch as `sequence_aliases`, including on an
identical retry. Airflow checks those aliases against the requested version and revision.
An identical retry checks a batch checksum covering scene, item and vector, and skips all writes.
Use a new revision for changed input or an existing index without a checksum. When a switch
times out, verify aliases before attempting recovery. At least two versions are retained.

For console-managed tables the console creates staging indexes, checks document counts and
controls activation, retention and rollback. In cluster mode Airflow calls the internal `rec-algorithm-runner` service, which owns
the Spark submission command while Airflow remains Docker-socket-free. Enable the
`openrec_daily_recall` DAG for the `02:00 UTC` schedule, or trigger it with
`{"revision":"r002"}` for a corrected daily release.
Each submitted runner job is capped at four Spark cores by default; set `RECALL_SPARK_CORES` for a
different deployment policy. Worker capacity itself is not artificially capped.

Emergency rollback does not rerun Spark or reload documents. POST
`{"algorithm":"item-cf-i2i","target_index":"openrec-recall-item-cf-i2i-20260819-r001"}` to the
internal `rec-console` endpoint `/api/recall/releases/rollback`; it atomically moves only the
active alias. When the target is omitted, the newest retained non-active index is selected.
The same operation is exposed in the Airflow UI as the manual
`openrec_recall_rollback` DAG. Trigger it with the same `algorithm` and optional `target_index`
configuration.

## Spark runtime compatibility

The Spark extra and cluster runner use Spark 4.0.4 / Scala 2.13 with Java 21. The
runner image must match the bigdata-platform master/workers; rebuild it when upgrading
the platform. The separate PyTorch training interpreter and model contracts are unchanged.
