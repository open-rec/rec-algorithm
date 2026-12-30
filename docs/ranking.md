# Ranking models

[OpenRec Algorithms](../README.md)

Run the examples from the `rec-algorithm` root after [installing the dependencies](development.md#install) for your workload.

## Train LR and FM

`LRRecModel` wraps a torch logistic regression over concatenated user and item features.
`FMRecModel` reuses that exact feature vector and training/scoring contract while learning
second-order interactions in a compact latent space.

`algorithm.rank.dataset.EventDataSet` aligns event labels with their feature rows, selects
the validation samples and fits the encoder on the training split. LR and FM use
`algorithm.rank.torch_model.TorchRecModel` for training, scoring and checkpoint loading.
LightGBM reads the same feature order and labels through `EventDataSet.matrix(indices)`.
Both the bootstrap builder and the cluster trainer use this path.

```python
from algorithm.feature.item_feature import ItemFeature
from algorithm.feature.user_feature import UserFeature
from algorithm.rank.lr import LRRecModel

user_feature = UserFeature(users=users, events=events)
item_feature = ItemFeature(items=items, events=events)

lr_model = LRRecModel(user_feature=user_feature, item_feature=item_feature, events=events)
lr_model.train(epoch_num=10, batch_size=256, learning_rate=0.003)
lr_model.save()                    # -> rank/default/lr.pth under the selected model root

lr_model.load()
lr_model.score("user_0", ["item_0", "item_1"])
```

To train FM instead:

```python
from algorithm.rank.fm import FMRecModel

fm_model = FMRecModel(user_feature=user_feature, item_feature=item_feature,
                      events=events, factor_dim=8)
fm_model.train(epoch_num=10, batch_size=256, learning_rate=0.003)
fm_model.save()                    # -> rank/default/fm.pth under the selected model root
```

`CandidateAwareTransformerModel` is the reusable single-objective sequence
ranker. It projects dense candidate/history item vectors, encodes a bounded
history with self-attention, applies candidate-aware attention, and fuses the
result with the existing flattened OpenRec global feature vector. The
`experiments` repository owns its first EB-NeRD training protocol. The cluster
release job and rank-engine lifecycle support the LR/FM/LightGBM tabular models only, so Transformer
serving activation requires a separately versioned deployment contract.

The cluster rank job accepts `model_type=lr|fm|lightgbm` and `factor_dim` (FM only). Its release manifest
records the effective LightGBM tree count (`max(50, epochs * 100)`) because the shared
`epochs` control is translated to boosting rounds. Cluster LightGBM uses binary click/expose
classification over independent point-in-time samples; the separate LambdaRank wrapper is intended
for datasets that provide contiguous impression/query groups. The release manifest keeps the model
type, latent width, feature-set identity, fitted input dimension and sidecar checksum so rec-console
can validate and atomically deploy or roll back each supported type.

Labels come from the event type: `click` is 1 and an unclicked `expose` is 0. When an impression has
both events, its expose remains available to behavioural aggregation but is not a negative label.
For User rank, validation reserves the newest examples independently within each label so tied
synthetic-negative timestamps cannot leave the holdout single-class and make AUC undefined.

Features used are deliberately a subset — country, city, gender, age and tags for users; category,
scene and weight for items — plus the event snapshot statistics described below. Raw ids, names and titles are excluded because one-hot encoding them
explodes the tensor size. The categorical input dimension still depends on the training vocabulary,
so `FeatureSpace` is saved beside every checkpoint and must be loaded by `rank-engine`.

### Event time encoding

Bootstrap build 21 records the event-time policy in the training recipe. New fitted feature
spaces use schema 3. The loader also reads schemas 1 and 2 with their original numeric
transforms. Deploy the matching rec-algorithm wheel to rank-engine before publishing a new
checkpoint. Catalog 19 promotes four temporal features to online use and changes their definition versions. Rebuild sample models and verify the fitted feature references before deployment.

- `absolute` remains the default for compatibility and for comparisons across time windows.
- `relative` uses the same source columns. For each user and candidate, the
  `event_first_time` slot encodes history age in seconds, computed as
  `event_last_time - event_first_time + event_recency_seconds`. Recency already encodes the
  elapsed time since the last event, so the raw last-time slot carries `event_no_history`
  (1 when `event_count` is zero). Missing age uses the fitted mean. An observed age of zero
  remains distinct. The sidecar records both encoder kinds. The formula works at the
  bootstrap snapshot and at each Spark label time without reading a wall clock.
- `drop-item-first` is a bootstrap control that removes only `item.event_first_time` from the
  candidate selection. It leaves the other timestamp inputs unchanged.

Pass `--event-time relative` to `python -m tool.build_default_artifacts` or set
`"event_time": "relative"` on a Spark rank job request. For a custom selection using
relative timestamps, include first time, last time, recency and count together on each
affected role. The encoder rejects incomplete dependencies. Keep comparison bundles
in separate directories and use the same mode with `tool.check_default_artifacts --check-training`.

## Reproducible training and historical snapshots

CPU bootstrap and offline rank training use seed 42 for model initialization, shuffled
training batches and LightGBM. Bootstrap manifests record the seed and training settings.
For historical evaluation, set `OPENREC_REPLAY_EPOCH_SECONDS` to the outer holdout cutoff.
Supply only events strictly before this timestamp. Fitting still uses the inner time split.
The serving feature CSVs use the whole pre-holdout history at the outer cutoff.
Use `tool.check_default_artifacts --check-training` with matching training arguments and
environment to check reuse. Compare file digests on the same runtime, excluding manifests
that record wall-clock creation times.

## Multi-window ranking on a public replay

Pass `--freshness` to `tool.train_replay_rank` to add four catalog v19 item
features for news. Age, average tied freshness rank, distance to the freshest
article and the 24-hour flag are computed within each decision group. Serving
uses the ordered candidate IDs, publication timestamps and request clock.
Generic distributed training lacks complete candidate groups and continues
to reject these fields. Select this option only for the replay trainer.

Use a verified historical bootstrap as the parent and a new output directory.
The public adapters supply one scene with unique expose and click events. The
trainer takes no outer holdout data. For a six-hour news horizon use
`--horizon 21600`. The default horizon is one day.

```bash
python -m tool.train_replay_rank --data "$split/train" --parent "$bundle" --output "$work/pit"
```

In each of six consecutive windows, the decision is the user's first recorded
request in that window. Both entity vectors exclude all events at or after the
decision. The label covers clicks from the decision through the end of the
window. Eligible items were already published, had prior traffic and were
unseen by this user. Each group contains its positives and up to 96 uniformly
sampled alternatives. The outer public projection fixes the catalog, so inner
training is conditional on that catalog. Fit the relative-time encoder and
model on five windows. Use the last window for validation and LambdaRank
early stopping at NDCG@10. Both objectives use identical encoded rows.

The `binary` and `lambdarank` subdirectories preserve the parent's serving
features, recall tables and other rankers. Only item LightGBM is replaced.
Its feature cutoff records the last fitting decision. The bundle records
the decision range and validation boundary under `training.replay_rank`.
These are experimental bundles for explicit evaluation. Keep the startup
artifact root separate. Their sampled AUC describes a different prediction
task from the bootstrap impression AUC.
