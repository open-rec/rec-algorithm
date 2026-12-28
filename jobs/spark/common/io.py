"""Hive entity readers and stable output schemas for Spark jobs."""

import re

from pyspark.sql import functions as F
from pyspark.sql import Window


EVENT_FIELDS = {
    "id": "string", "event_id": "string", "user_id": "string", "item_id": "string", "trace_id": "string",
    "scene": "string", "type": "string", "value": "string", "time": "long",
    "ext_fields": "string",
    "session_id": "string", "request_id": "string", "position": "int",
}
ITEM_FIELDS = {
    "id": "string", "title": "string", "category": "string",
    "subcategory": "string", "tags": "string",
    "scene": "string", "pub_time": "long", "modify_time": "long", "expire_time": "long",
    "status": "boolean", "weight": "double", "ext_fields": "string",
}
USER_FIELDS = {
    "id": "string", "device_id": "string", "name": "string", "gender": "string",
    "age": "double", "country": "string", "city": "string", "phone": "string",
    "tags": "string", "register_time": "long", "login_time": "long", "ext_fields": "string",
}

JSON_NAMES = {
    "session_id": "sessionId", "request_id": "requestId",
    "event_id": "eventId", "user_id": "userId", "item_id": "itemId", "trace_id": "traceId",
    "pub_time": "pubTime", "modify_time": "modifyTime", "expire_time": "expireTime",
    "device_id": "deviceId", "register_time": "registerTime", "login_time": "loginTime",
    "ext_fields": "extFields",
}


def mutation_order(frame, alias="", history=True):
    """Labels include the whole cutoff second. Break ties by envelope millis, then deletion."""
    prefix = alias + "." if alias else ""
    order = [F.desc(prefix + "_effective_time")] if history else []
    if "_mutation_time" in frame.columns:
        order.append(F.desc(prefix + "_mutation_time"))
    order.append(F.desc(F.upper(F.col(prefix + "_operation")) == "DELETE"))
    if history:
        order.append(F.desc(prefix + "dt"))
    return order


def _epoch_seconds(column):
    """Normalize mutation envelopes (milliseconds) and entity/event fields (seconds)."""
    value = F.col(column) if isinstance(column, str) else column
    return F.when(value >= F.lit(100000000000), (value / F.lit(1000)).cast("long")) \
        .otherwise(value.cast("long"))


def _daily_partition(spark, table, date):
    if not re.match(r"^\d{4}-\d{2}-\d{2}$", date or ""):
        raise ValueError("date must use YYYY-MM-DD")
    if not re.match(r"^[A-Za-z_][A-Za-z0-9_.]*$", table):
        raise ValueError("invalid Hive table name: %s" % table)
    spark.sql("ALTER TABLE %s ADD IF NOT EXISTS PARTITION (dt='%s')" % (table, date))


def _validate_date_and_table(table, date):
    if not re.match(r"^\d{4}-\d{2}-\d{2}$", date or ""):
        raise ValueError("date must use YYYY-MM-DD")
    if not re.match(r"^[A-Za-z_][A-Za-z0-9_.]*$", table):
        raise ValueError("invalid Hive table name: %s" % table)


def read_entity(spark, table, fields, date=None, cumulative=False, keep_partition=False,
                path=None):
    """Read either a typed Hive table or the ODS one-column JSON external table."""
    if path:
        if date and not re.match(r"^\d{4}-\d{2}-\d{2}$", date or ""):
            raise ValueError("date must use YYYY-MM-DD")
        frame = spark.read.option("basePath", path).text(path).withColumnRenamed("value", "json")
        if date:
            if "dt" not in frame.columns:
                raise ValueError("path %s is not partitioned by dt" % path)
            frame = frame.filter(F.col("dt") <= date if cumulative else F.col("dt") == date)
    else:
        if date:
            _validate_date_and_table(table, date)
            if cumulative:
                # Streaming lands immutable dt directories directly in HDFS. Recover all directories
                # before an as-of read so a first daily run also sees partitions from earlier days.
                spark.sql("MSCK REPAIR TABLE %s" % table)
            else:
                _daily_partition(spark, table, date)
        frame = spark.table(table)
    if date and not path:
        if "dt" not in frame.columns:
            raise ValueError("table %s is not partitioned by dt" % table)
        frame = frame.filter(F.col("dt") <= date if cumulative else F.col("dt") == date)
    partition = [F.col("dt")] if keep_partition and "dt" in frame.columns else []
    if keep_partition and not partition:
        partition = [F.lit("").alias("dt")]
    if "json" not in frame.columns:
        if keep_partition:
            for name, default in (("_operation", "INSERT"), ("_mutation_time", 0)):
                value = F.col(name) if name in frame.columns else F.lit(default)
                partition.append(F.coalesce(value, F.lit(default)).alias(name))
        optional = {"session_id", "request_id", "position"}
        for name in optional.intersection(fields) - set(frame.columns):
            frame = frame.withColumn(name, F.lit(None).cast(fields[name]))
        missing = set(fields) - set(frame.columns)
        if missing:
            raise ValueError("table %s misses columns: %s" % (table, sorted(missing)))
        return frame.select(*([F.col(name) for name in fields] + partition))
    payload = F.when(F.get_json_object("json", "$.schemaVersion").isNotNull(),
                     F.get_json_object("json", "$.data")).otherwise(F.col("json"))
    metadata = []
    if keep_partition:
        metadata = [
            F.upper(F.coalesce(F.get_json_object("json", "$.operation"), F.lit("INSERT")))
                .alias("_operation"),
            F.coalesce(F.get_json_object("json", "$.occurredAt").cast("long"), F.lit(0))
                .alias("_mutation_time"),
        ]
    return frame.select(*([
        F.get_json_object(payload, "$.%s" % JSON_NAMES.get(name, name)).cast(dtype).alias(name)
        for name, dtype in fields.items()
    ] + partition + metadata))


def read_events(spark, table="openrec.event_entity", date=None, cumulative=False, path=None):
    frame = read_entity(spark, table, EVENT_FIELDS, date, cumulative, cumulative, path)
    if not cumulative:
        return frame
    return resolve_event_mutations(frame).drop("dt")


def resolve_event_mutations(frame):
    """Keep the latest event per identity, including its partition for daily analytics.

    A trace can span several items and actions. Prefer eventId, then use the
    legacy scoped trace identity shared by cumulative recall.
    """
    fallback = F.sha2(F.concat_ws("|", "user_id", "item_id", "scene", "type",
                                  F.col("time").cast("string")), 256)
    stable_event_id = F.when(F.length(F.trim(F.col("event_id"))) > 0, F.col("event_id"))
    traced = F.when(F.length(F.trim(F.col("trace_id"))) > 0, F.concat_ws(
        "|", "user_id", "item_id", "scene", "type", F.col("time").cast("string"),
        "trace_id"))
    keyed = frame.withColumn("_event_key", F.coalesce(stable_event_id, traced, "id", fallback))
    window = Window.partitionBy("_event_key").orderBy(
        *mutation_order(frame, history=False), F.desc("time"), F.desc("dt"))
    return keyed.withColumn("_row", F.row_number().over(window)).filter(
        "_row = 1 AND upper(_operation) <> 'DELETE'") \
        .drop("_event_key", "_row", "_operation", "_mutation_time")


def read_event_history(spark, table="openrec.event_entity", date=None, path=None,
                       until_time=None):
    """Return event mutation history for label-time last-write-wins resolution."""
    frame = read_entity(spark, table, EVENT_FIELDS, date, True, True, path)
    effective = F.when(F.col("_mutation_time") > 0, _epoch_seconds("_mutation_time")) \
        .otherwise(F.coalesce("time", F.lit(0)))
    frame = frame.withColumn("_effective_time", effective)
    return frame.filter(F.col("_effective_time") <= F.lit(until_time)) \
        if until_time is not None else frame


def resolve_event_history(frame, observation_cutoff):
    """Resolve the event population visible at one immutable observation cutoff."""
    fallback = F.sha2(F.concat_ws("|", "user_id", "item_id", "scene", "type",
                                  F.col("time").cast("string"), "trace_id"), 256)
    stable = F.when(F.length(F.trim(F.col("event_id"))) > 0, F.col("event_id"))
    identities = [stable]
    if "id" in frame.columns:
        identities.append(F.col("id"))
    identities.append(fallback)
    keyed = frame.filter(F.col("_effective_time") <= F.lit(observation_cutoff)) \
        .withColumn("_event_key", F.coalesce(*identities))
    window = Window.partitionBy("_event_key").orderBy(
        *mutation_order(frame))
    return keyed.withColumn("_row", F.row_number().over(window)) \
        .filter("_row = 1 AND upper(_operation) <> 'DELETE'") \
        .drop("_row", "_event_key", "dt", "_operation", "_mutation_time", "_effective_time")


def read_events_as_of(spark, table="openrec.event_entity", date=None, path=None,
                      observation_cutoff=None):
    """Read stable labels/events without allowing later mutations to rewrite the population."""
    if observation_cutoff is None:
        raise ValueError("observation_cutoff is required")
    history = read_event_history(spark, table, date, path, observation_cutoff)
    return resolve_event_history(history, observation_cutoff)


def read_items(spark, table="openrec.item_entity", date=None, cumulative=False, path=None,
               as_of_time=None):
    frame = read_entity(spark, table, ITEM_FIELDS, date, cumulative, cumulative, path)
    if not cumulative:
        return frame
    if as_of_time is not None:
        # Envelopes carry the authoritative mutation time. Legacy bare entities do not, so use the
        # best available business timestamp to avoid selecting a profile version from the future.
        effective_time = F.when(F.col("_mutation_time") > 0,
                                _epoch_seconds("_mutation_time")) \
            .otherwise(F.coalesce("modify_time", "pub_time", F.lit(0)))
        frame = frame.filter(effective_time <= F.lit(as_of_time))
    window = Window.partitionBy("id").orderBy(*mutation_order(frame, history=False),
                                                F.desc_nulls_last("modify_time"),
                                                F.desc_nulls_last("pub_time"), F.desc("dt"))
    return frame.withColumn("_row", F.row_number().over(window)).filter(
        "_row = 1 AND _operation <> 'DELETE'").drop(
        "_row", "dt", "_operation", "_mutation_time")


def read_item_history(spark, table="openrec.item_entity", date=None, path=None,
                      until_time=None):
    """Return mutation history with normalized effective time for per-label as-of selection."""
    frame = read_entity(spark, table, ITEM_FIELDS, date, True, True, path)
    effective = F.when(F.col("_mutation_time") > 0, _epoch_seconds("_mutation_time")) \
        .otherwise(F.coalesce("modify_time", "pub_time", F.lit(0)))
    frame = frame.withColumn("_effective_time", effective)
    return frame.filter(F.col("_effective_time") <= F.lit(until_time)) \
        if until_time is not None else frame


def keep_active_item_events(events, items):
    """Discard interactions whose item is absent from the as-of active item snapshot."""
    active_ids = items.select(F.col("id").alias("_active_item_id")).dropDuplicates()
    return events.join(active_ids, events.item_id == active_ids._active_item_id, "left_semi")


def read_users(spark, table="openrec.user_entity", date=None, cumulative=False, path=None,
               as_of_time=None):
    frame = read_entity(spark, table, USER_FIELDS, date, cumulative, cumulative, path)
    if not cumulative:
        return frame
    if as_of_time is not None:
        effective_time = F.when(F.col("_mutation_time") > 0,
                                _epoch_seconds("_mutation_time")) \
            .otherwise(F.coalesce("login_time", "register_time", F.lit(0)))
        frame = frame.filter(effective_time <= F.lit(as_of_time))
    window = Window.partitionBy("id").orderBy(*mutation_order(frame, history=False),
                                                F.desc_nulls_last("login_time"),
                                                F.desc_nulls_last("register_time"), F.desc("dt"))
    return frame.withColumn("_row", F.row_number().over(window)).filter(
        "_row = 1 AND _operation <> 'DELETE'").drop(
            "_row", "dt", "_operation", "_mutation_time")


def read_user_history(spark, table="openrec.user_entity", date=None, path=None,
                      until_time=None):
    """Return mutation history with normalized effective time for per-label as-of selection."""
    frame = read_entity(spark, table, USER_FIELDS, date, True, True, path)
    effective = F.when(F.col("_mutation_time") > 0, _epoch_seconds("_mutation_time")) \
        .otherwise(F.coalesce("login_time", "register_time", F.lit(0)))
    frame = frame.withColumn("_effective_time", effective)
    return frame.filter(F.col("_effective_time") <= F.lit(until_time)) \
        if until_time is not None else frame


def write_result(frame, table=None, path=None, mode="overwrite", partition_by=("dt",)):
    if not table and not path:
        raise ValueError("one of table or path is required")
    writer = frame.write.mode(mode)
    if partition_by:
        writer = writer.partitionBy(*partition_by)
    if table and path:
        writer = writer.option("path", path)
    if table:
        writer.format("parquet").saveAsTable(table)
    else:
        writer.parquet(path)
