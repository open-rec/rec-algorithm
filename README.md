# OpenRec Algorithms

[![CI](https://github.com/open-rec/rec-algorithm/actions/workflows/ci.yml/badge.svg)](https://github.com/open-rec/rec-algorithm/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.10.0-EE4C2C?logo=pytorch&logoColor=white)
![Spark](https://img.shields.io/badge/Spark-4.0.4-E25A1C?logo=apachespark&logoColor=white)

Generate retrieval tables, compute features and train ranking models for OpenRec.
Run locally with pandas, gensim and PyTorch or prepare data on a cluster with Hive and Spark.
The two paths share retrieval formulas and output schemas.

The batch jobs produce bootstrap data and stage new indexes for
[rec-console](https://github.com/open-rec/rec-console). The Python package also supplies
the fitted feature encoders and model definitions used by [rank-engine](https://github.com/open-rec/rank-engine).

## Data structure

Start with the [CSV schemas](docs/data.md) for users, items and events.
For a first local run, [install the package and copy the sample data](docs/development.md#install).

| Guide | What you can do |
|---|---|
| [Development](docs/development.md) | Install extras, build the wheel, generate fixtures and run tests. |
| [Data structure](docs/data.md) | Check the item, user and event schemas before importing data. |
| [Retrieval and serving tables](docs/recall.md) | Choose a recall strategy and locate its serving alias. |
| [Text and vector retrieval](docs/embeddings.md) | Configure encoders, generate title vectors and publish an embedding index. |
| [Spark jobs and publication](docs/spark.md) | Prepare daily snapshots, stage indexes, activate them and roll back. |
| [Features and snapshots](docs/features.md) | Select catalog features and materialize online values for both targets. |
| [Ranking models](docs/ranking.md) | Train locally, choose an event clock and reproduce a historical run. |
| [Cluster training](docs/training.md) | Prepare point-in-time samples, fit an encoder and configure the training image. |
| [Analytics and experiments](docs/analytics.md) | Compute business metrics and group A/B outcomes by revision. |

[Extend a Spark job](jobs/spark) · [Feature catalog](https://github.com/open-rec/openrec/tree/master/model/feature/catalog)

[OpenRec quick start](https://github.com/open-rec/openrec#quick-start) · [Release notes](RELEASE_NOTES.md) · [Changelog](CHANGELOG.md) · [Q&A](https://github.com/open-rec/openrec/discussions/categories/q-a)
