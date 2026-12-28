# Cluster training

[OpenRec Algorithms](../README.md)

The cluster runner also exposes internal `POST /jobs/rank/train`. Its Spark job reads cumulative
event, item, and user partitions through `date`. Labels are mutation-resolved at the immutable end
of the requested UTC business window, so a later update, delete, or late arrival cannot rewrite a
rerun. Item rank uses click/expose labels from that day. User rank uses a seven-day label window by
default (`user_label_window_days`, range 1-30): shared positive interactions form U2U positives,
while an equal number of deterministic negatives are sampled only from users active in that
window. Generated negatives inherit their source user's label time.

Spark then performs a separate point-in-time join for every label. Entity profiles use the latest
mutation visible at that label time, a latest `DELETE` removes the sample, and behavioural windows
include only interactions strictly before the label. It materializes aligned `events.jsonl`,
`sample_users.jsonl`, and `sample_items.jsonl` directories. The Spark driver invokes
`algorithm.rank.training` in its dedicated Python/PyTorch environment to fit the
FeatureSpace, train, evaluate and atomically write an immutable release. `max_history_rows`
and `max_materialization_seconds` bound the job. The release request records the observation and
feature time bounds, source/constructed/materialized sample counts, history rows, and elapsed
materialization time. Rank submissions default to four total executor cores
(`RANK_SPARK_CORES=4`) and emit a version manifest for the Airflow `openrec_rank_model` registration task.
Activation remains a separate rec-console operation.

The runner also serves `GET /features` and `POST /features/validate` for the
console's global catalog and training selection. Neither these operations nor
training call rank-engine. The online service may be stopped throughout training.

## Training environment

The image contains separate Spark and training Python environments. Spark performs
distributed sample preparation; LR/FM use CPU PyTorch and LightGBM uses its CPU learner in a subprocess on
the offline driver, **not distributed parameter training**. The subprocess failure
fails the Spark job, so Airflow cannot register a failed release. No checkpoint is
published until the evaluation gate passes. Invalid/duplicate sample identities,
empty samples, single-class labels and undefined AUC fail training. Fitted encoders
use only the training time slice. Existing checkpoint and sidecar formats remain
compatible with online inference.

Build arguments `TRAINING_BASE_IMAGE` and `TRAINING_PIP_INDEX_URL` select the
independent PyTorch base and package mirror. Compose exposes these as
`RANK_TRAINING_BASE_IMAGE` and `RANK_TRAINING_PIP_INDEX_URL`; `--local` in example
uses a separate PyTorch 2.8 / CUDA 12.9 training image and the local pip mirror.
The training base must provide `/opt/conda` for copying into Spark; the PyTorch 2.10
serving image uses system Python and cannot be substituted for this stage.
`RANK_TRAINING_PYTHON` selects the trainer interpreter
(default `/opt/conda/bin/python`), `RANK_TRAINING_THREADS=2` limits CPU threads, and
`RANK_RUNNER_CPUS=4` / `RANK_RUNNER_MEMORY=8g` limit the offline runner container.
Training dependencies are in `requirements-training.txt`; torch comes from the
base image. Large training sets still need sufficient driver memory for pandas
and PyTorch after Spark preparation.

## Sample contract

`jobs.spark.ranking.samples.labelled_interactions` performs the large join against the same active item
snapshot, excluding deleted-item samples before deterministic train/validation splitting.
PyTorch/FeatureSpace training remains the model contract so its checkpoint is still
loadable by rank-engine; distributed sample preparation does not introduce an incompatible Spark
ML model format.
