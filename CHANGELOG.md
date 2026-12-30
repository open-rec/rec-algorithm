# Changelog

## 0.2.8 — 2026-12-30

- Run offline CPU training in a separate Python environment on the Spark driver. Keep the interpreter used by Spark workers unchanged.
- Select the CPU or CUDA build stage through `TRAINING_DEVICE`. The starter workspace selects CPU.
- Use CPU PyTorch for algorithm tests and retain the Spark and feature contract checks.

## 0.2.7 — 2026-12-30

- Group recall jobs, ranking samples, analytics and Elasticsearch publication under `spark`. Share snapshot loading and Spark submission helpers.
- Use a single recall catalog for job dispatch, supported algorithms and output tables.
- Share the PyTorch training and scoring code between LR and FM while preserving their separate model architectures.
- Keep feature catalog 19, bootstrap format 21 and the existing runner HTTP contract.

## 0.2.5 — 2026-12-29

- Identify pre-execution Spark capacity conflicts with HTTP 409 and `reason=runner_busy`.
- Compute per-revision experiment reports in Spark from decision, outcome and behavior history.
- Resolve behavior mutations and validate trace, user, scene, item and position before counting exposures or clicks.

## 0.2.3 — 2026-12-28

- Build daily New snapshots using the UTC business cutoff, publication time and expiry. Resolve event mutations before filtering analytics and cumulative recall by scene.
- Use catalog 19 with online support for four temporal features. Bootstrap build 21 records the event-time policy. Relative event time and explicit missing history are opt-in.
- Read fitted feature-space schemas 1, 2 and 3. Preserve each checkpoint and its own fitted feature space together. Regenerate sample artifacts when moving from v0.2.2.
- Support reproducible offline replay training for comparisons of ranking objectives.

## 0.2.2 — 2026-12-27

- Resolve the bootstrap model directory under `openrec/model` and use the feature catalog shipped with the distribution.
- Build the sample CPU artifacts from the pinned data. Existing custom model roots and bootstrap build 19 remain supported.
- Rebuild the Python wheel before deploying Spark jobs. Keep the training and serving feature definitions in sync.

## 0.2.1 — 2026-12-26

- Keep envelope milliseconds when resolving training history. DELETE wins exact ties in cumulative and point-in-time readers.
- Treat non-finite event values as zero during feature materialization.
- Stage immutable sequence vectors, check all scenes and switch their aliases in one request. Use a new revision for changed vectors or older indexes without checksums.
- Return the sequence aliases in each published batch so Airflow can verify the affected scenes.

## 0.2.0 — 2026-10-18

- Reorganize Spark jobs and shared infrastructure while retaining cumulative mutation and feature contracts.
- Introduce bootstrap build 19 with model-family directories, explicit ALS edge/vector names and text_search tables.
- Make language-vector generation opt-in and support scheduled title embedding publication.

## 0.1.0 — 2026-10-05

First coordinated release. See [release notes](https://github.com/open-rec/rec-algorithm/blob/v0.1.0/RELEASE_NOTES.md) for features, compatibility and known limitations.
