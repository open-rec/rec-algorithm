"""Distributed popularity recall formulas."""

from pyspark.sql import Window, functions as F
from .events import _events


def hot(events, size=1000, event_type="click"):
    counts = _events(events, event_type).groupBy("scene", "item_id").count()
    scene = Window.partitionBy("scene")
    ranked = Window.partitionBy("scene").orderBy(F.desc("count"), F.asc("item_id"))
    return counts.withColumn("score", F.col("count") / F.max("count").over(scene)) \
        .withColumn("rank", F.row_number().over(ranked)).filter(F.col("rank") <= size) \
        .select("scene", F.col("item_id").alias("item"), "score")


def new(items, size=1000, power=31, as_of=None):
    """Rank the active snapshot before applying the per-scene top K."""
    # A disabled, future or expired item must not occupy a slot in the release.
    active = (F.length(F.trim("scene")) > 0) & (F.length(F.trim("id")) > 0) & (F.col("pub_time") >= 0)
    if "status" in items.columns:
        active &= F.col("status").cast("boolean")
    expiry = F.coalesce("expire_time", F.lit(0)) if "expire_time" in items.columns else F.lit(0)
    active &= expiry >= 0
    if as_of is not None:
        active &= (F.col("pub_time") <= as_of) & ((expiry == 0) | (expiry > as_of))
    frame = items.filter(active).withColumn("expire_time", expiry.cast("long")) \
        .dropDuplicates(["scene", "id"]).withColumn("pub_time", F.col("pub_time").cast("double"))
    scene = Window.partitionBy("scene")
    ranked = Window.partitionBy("scene").orderBy(F.desc("pub_time"), F.asc("id"))
    frame = frame.withColumn("oldest", F.min("pub_time").over(scene)) \
        .withColumn("newest", F.max("pub_time").over(scene))
    freshness = F.when(F.col("newest") <= F.col("oldest"), F.lit(1.0)).otherwise(
        (F.col("pub_time") - F.col("oldest")) / (F.col("newest") - F.col("oldest")))
    return frame.withColumn("score", F.pow(freshness, power)) \
        .withColumn("rank", F.row_number().over(ranked)).filter(F.col("rank") <= size) \
        .select("scene", F.col("id").alias("item"), "score",
                F.col("pub_time").cast("long").alias("publish_time"), "expire_time")
