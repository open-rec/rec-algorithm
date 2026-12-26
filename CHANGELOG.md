# Changelog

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
