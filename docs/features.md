# Features and snapshots

[OpenRec Algorithms](../README.md)

Run the examples from the `rec-algorithm` root after [installing the dependencies](development.md#install) for your workload.

## Feature catalog and model feature sets

OpenRec maintains the canonical registry in `openrec/model/feature/catalog/feature.catalog.json`.
From the workspace root, run `python3 openrec/model/feature/catalog/publish_catalog.py --check`
to verify the generated copy at `algorithm/feature/definitions/feature.catalog.json`.
Omit `--check` to synchronize the copies after a catalog change.

Ecommerce user features use the item context frozen into each event. For legacy events,
the lookup uses the item version visible at `event.time`. Features include weighted category
and subcategory preferences, per-action price means and deviations, 1/7/30-day click and
buy price means, and recent-to-long-term price ratios. Pandas and
Spark point-in-time materializers and realtime snapshots implement the same formulas.

`lr.feature-set.json` and
`fm.feature-set.json` declare each model family's implemented feature capabilities and default
selection. A training request can select an ordered subset of those supported features. These
files do not replace the canonical catalog; new features require matching offline and online
implementations before being offered for training.

Training fits the selected set against that version's data and writes a self-contained
`lr.features.json`, `fm.features.json`, or `lightgbm.features.json` beside the model. This fitted sidecar includes the
ordered columns, category vocabularies, numeric normalization statistics, catalog/set provenance,
and computed widths. New sidecars persist fingerprints of selected feature definitions;
deployment checks these against the packaged catalog, so unrelated additions do not invalidate
an existing release. Older sidecars retain whole-catalog version/SHA-256 validation. Deployment
uses the fitted checkpoint and encoders without refitting or consulting a live catalog service.
LR/FM/LightGBM can select different subsets even when their default capability sets contain the same features.

## Materialize online features

Create flat user/item snapshots that can be imported into the online `user:*` and `item:*` tables:

```shell
python tool/gen_feature_data.py \
  --user ../openrec/data/test/user.csv \
  --item ../openrec/data/test/item.csv \
  --event ../openrec/data/test/event.csv \
  --output data/feature/test
```

The output keeps all entity columns and adds event count/value statistics, active days, distinct
scene and counterpart counts, first/last time, recency, 1/7/30-day counts, fixed event-type counts
(`click`, `expose`, `buy`, `collect`, `stay`) and click rate. The default snapshot time is the newest
event; production jobs should pass `--as-of-time` explicitly. Use a snapshot before the model label
period to avoid target leakage.

Serve a trained checkpoint with [rank-engine](https://github.com/open-rec/rank-engine); generated
bootstrap artifacts for the deterministic example fixture live in
[model](https://github.com/open-rec/openrec/tree/master/model). Always deploy the fitted sidecar with its checkpoint;
feature dimensions depend on that artifact, not a fixed dataset-wide constant.

## Selected global features

`select_features(model_type, target_type, selection)` validates an ordered subset
of the LR/FM/LightGBM capability declarations. `selection` has required `user` and
`candidate` lists and optional `session`, `context`, and `interaction` lists; candidate features belong to the target entity. Omitting it
keeps the model's default feature set. `FeatureSpace.for_model(..., selection)`
persists the selection and fingerprints of selected definitions alongside fitted
encoders. Definition fingerprints include referenced policies. Adding an unrelated
catalog feature does not change a fitted subset; changing a dependency rejects it.

The Spark rank job accepts `--feature-selection` JSON and `--scene global` for
all-scene training. Neither registration nor selection creates a feature producer:
new features require aligned offline and online implementations before being added
to a model's supported set. Rebuild the wheel and downstream images together.

Item ranking also supports cold-start content features from the canonical item
schema: `title`, `subcategory`, `tags`, and publication-time-derived
`content_age_hours`. Unbounded text uses persisted fixed-width signed BLAKE2b
feature hashing, so training and rank-engine encode unseen text identically
without shipping a vocabulary. Content age is calculated at each label time in
offline point-in-time materialization and at feature refresh time online.

When upgrading a shared model volume, Compose runs `rank-artifact-init` first to
transfer release/training directory ownership from the former online writer to
Spark. The online activation directory is unchanged. If starting the runner with
`--no-deps`, run this initialization service explicitly first.


## Dynamic feature rollout boundaries

The feature catalog describes encoder capabilities. The runner's `/features`
response additionally exposes `training_models`: features actually connected to
its Spark release pipeline. `/features/validate`, `/jobs/rank/train`, and the
Spark command line apply the same `select_training_features` gate. Omitted
selections use user/candidate features; UTC hour/weekday context is opt-in and
is derived from each label timestamp.

Spark currently exports `sample_users.jsonl` and `sample_items.jsonl`, not session
or interaction samples. Session aggregates, user-item interactions, candidate
position/count, device type and subscription/authentication context therefore
cannot be selected through this cluster pipeline yet. Model/experiment support
for these roles remains available with explicitly materialized, sample-aligned
inputs. The trainer rejects absent selected values instead of synthesizing zero
columns. `sessionId`, `requestId`, and `position` survive ODS event reads; legacy
typed event tables may omit these optional columns.

Do not infer request candidate counts from the number of labelled events or use
post-ranking display positions as pre-ranking candidate positions. Connecting
these features requires logging the matching request/candidate context, exporting
point-in-time dynamic sample files, and validating the corresponding online
producer before expanding `training_models`.
