# Analytics and experiments

[OpenRec Algorithms](../README.md)

## Business metrics

`POST /jobs/analytics` runs the business dashboard aggregation with four Spark cores by default.
It reads the selected daily partitions and resolves mutations before applying the scene filter.
Analytics and cumulative recall prefer a nonblank `eventId`. For legacy events with a trace,
they scope `traceId` to the user, item, scene, action and event time. Without a trace, they use
the row ID or a hash of the event fields. A retry retains its event ID. Different events can
share a trace. The dashboard reports PV/UV CTR, PV/UV CVR, active items and GMV plus daily trends.

## Online experiment reports

`POST /jobs/analytics` accepts `ab_id` and a positive `revision` together with `date_from`
and `date_to`. The Spark job joins the dedicated `OPENREC_EXPERIMENT_PATH` partitions
(default `hdfs://namenode:8020/openrec/hive/experiment`) with resolved event mutations.
Include the day of first enrollment and all feedback and retraction days through the input
watermark. The result contains group aggregates only. Requests without an experiment ID
continue to compute business analytics.
