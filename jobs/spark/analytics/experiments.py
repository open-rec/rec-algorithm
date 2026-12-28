"""First-list intention-to-treat analytics. Only two aggregate rows leave Spark."""

from pyspark.sql import functions as F
from pyspark.sql import Window

SCHEMA = """
schema int, kind string, traceId string, requestId string, subject string,
ab_id string, revision int, group_id string, scene string, placement string,
runtime string, graphVersion string, checksum string, loggedAt long,
status string, items array<string>, elapsedMs long, degraded boolean, timedOut boolean
"""


def experiment_report(spark, events, args):
    raw = spark.read.option("basePath", args.experiment_path).text(args.experiment_path)
    facts = (raw.where(F.col("dt").between(args.date_from, args.date_to))
             .select(F.from_json("value", SCHEMA).alias("fact")).select("fact.*")
             .where((F.col("schema") == 1) & (F.col("ab_id") == args.ab_id)
                    & (F.col("revision") == args.revision))
             .dropDuplicates(["traceId", "kind"]))
    order = Window.partitionBy("subject").orderBy("loggedAt", "traceId")
    decisions = (facts.where("kind = 'decision'")
                 .withColumn("rn", F.row_number().over(order))
                 .withColumn("initial", F.first("group_id").over(order)))
    outcomes = facts.where("kind = 'outcome'")
    # A retry never creates a second decision. Keep failures and absent outcomes in the denominator.
    base = (decisions.alias("d").join(outcomes.alias("o"), "traceId", "left")
            .selectExpr("traceId", "d.requestId", "d.subject", "d.scene", "d.group_id", "rn", "initial",
                        "o.status", "o.items", "o.elapsedMs", "o.degraded", "o.timedOut",
                        "o.loggedAt DIV 1000 as returned",
                        """o.status IS NOT NULL AND NOT (d.group_id <=> o.group_id
                           AND d.runtime <=> o.runtime AND d.graphVersion <=> o.graphVersion
                           AND d.checksum <=> o.checksum) AS mismatch""").persist())
    try:
        return aggregate(base, events, args)
    finally:
        base.unpersist()


def aggregate(base, events, args):
    columns = ("users converters requests cards clicked dislikes items p99 missing errors "
               "empty degraded timedOut invalid overlap").split()
    groups = {g: dict.fromkeys(columns, 0) for g in "AB"}
    # Resolve event changes before this join, including ID-only tombstones in a later partition.
    actions = (events.where("length(trim(event_id)) > 0 and type in ('expose','click','dislike')")
               .selectExpr("trace_id AS traceId", "request_id", "sha2(user_id,256) AS actor",
                           "scene AS eventScene", "item_id", "position", "type", "time"))
    joined = base.join(actions, "traceId", "inner").withColumn("valid", F.coalesce(F.expr("""
        NOT mismatch AND status = 'ok' AND subject = actor AND scene = eventScene
        AND requestId = request_id AND position BETWEEN 1 AND size(items)
        AND get(items, position - 1) = item_id"""), F.lit(False)))
    window = Window.partitionBy("traceId", "position")
    exposure = F.expr("valid AND type='expose' AND time BETWEEN returned AND returned + 300")
    matched = (joined.withColumn("seen", F.min(F.when(exposure, F.col("time"))).over(window))
               .withColumn("linked", F.coalesce(exposure | F.expr(
                   "valid AND type <> 'expose' AND time BETWEEN seen AND seen + 1800"), F.lit(False)))
               .persist())
    try:
        for row in (matched.where("linked AND type='expose'").groupBy("group_id")
                    .agg(F.countDistinct("item_id").alias("n")).collect()):
            groups[row.group_id]["items"] = row.n
        totals = (matched.groupBy("traceId").agg(
            F.countDistinct(F.when(F.col("seen").isNotNull(), F.col("position"))).alias("cards"),
            F.countDistinct(F.when(F.expr("linked AND type='click'"), F.col("position"))).alias("clicked"),
            F.countDistinct(F.when(F.expr("linked AND type='dislike'"), F.col("position"))).alias("dislikes"),
            F.sum((~F.col("linked")).cast("int")).alias("rejected")))
        summary = base.join(totals, "traceId", "left").groupBy("group_id").agg(*[
            F.expr(sql).alias(name) for name, sql in {
                "users": "count_if(rn=1)", "requests": "count(*)",
                "converters": "count_if(rn=1 AND clicked > 0)",
                "clicked": "sum(clicked)", "dislikes": "sum(dislikes)", "cards": "sum(cards)",
                "missing": "count_if(status IS NULL)", "overlap": "count_if(initial <> group_id)",
                "invalid": "sum(coalesce(rejected,0)) + count_if(mismatch)",
                "errors": "count_if(status <> 'ok')", "degraded": "count_if(degraded)",
                "timedOut": "count_if(timedOut)", "empty": "count_if(status='ok' AND size(items)=0)",
                "p99": "percentile_approx(elapsedMs, 0.99, 10000)",
            }.items()])
        for row in summary.collect():
            groups[row.group_id].update({k: v or 0 for k, v in row.asDict().items() if k != 'group_id'})
    finally:
        matched.unpersist()
    return {"ab_id": args.ab_id, "revision": args.revision, "groups": groups}
