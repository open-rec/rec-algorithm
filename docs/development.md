# Development

[OpenRec Algorithms](../README.md)

Run commands in the `rec-algorithm` directory alongside the [distribution checkout](https://github.com/open-rec/openrec#quick-start).

## Install

```shell
pip install -r requirements.txt
pip install -e .
```

Install only what the selected execution mode needs:

```shell
pip install -e .                 # local library development
pip install -e ".[spark]"       # Hive/Spark jobs
pip install -e ".[publish]"     # Redis/Elasticsearch publishing
pip install -e ".[cluster]"     # complete distributed runtime
```

For local tests, copy the fixture into the gitignored data directory:

```shell
mkdir -p data/test
cp ../openrec/data/test/*.csv data/test/     # if you have the example repo checked out
```

`data/` holds CSV datasets. Local model helpers save to `OPENREC_MODEL_HOME/rank/{scene}`
when configured. Otherwise the root is `OPENREC_MODEL_ROOT`, the distribution's
`openrec/model` when present, or `rec-algorithm/model`. Each root uses `rank/{scene}`. The default scene is `default`; directories
are created on demand. Runtime cluster releases use a separate artifact volume.

The wheel contains the `algorithm`, `spark`, and `tool` packages. Its version comes from
[`VERSION`](../VERSION). Each build uses a fresh temporary directory to prevent deleted modules
from reappearing in the next wheel.

```shell
python -m pip install setuptools wheel
bash package.sh                              # -> dist/rec_algorithm-<version>-*.whl
```

## Layout

| Path | Contents |
|---|---|
| `algorithm/recall/` | Item and user recall strategies: CF, BM25 sparse text, content similarity, hot/new, sequence embedding, and ALS-based U2U |
| `algorithm/rank/` | LR/FM/LightGBM rank models and a candidate-aware Transformer building block |
| `algorithm/feature/` | feature encoders for users and items |
| `algorithm/meta/` | table and column definitions — the source of truth for CSV headers |
| `algorithm/structure/` | `ScoreItem`, JSON helpers |
| `tool/` | dataset generation and recall dumping scripts |
| `test/` | tests grouped by package, including `test/spark/publisher/` |
| `spark/` | recall, ranking and analytics jobs, HTTP runner and shared Spark utilities. See the [extension guide](../spark/README.md) |
| `spark/publisher/` | console-managed recall tables in `recall.py` and sequence embedding indexes in `embedding.py` |
| `conf/` | cluster configuration examples |

## Generate data

Generate deterministic raw inputs, then build the deployable model bundle:

```shell
python tool/gen_test_data.py --output ../openrec/data/test --seed 42
python -m tool.build_default_artifacts \
  --data ../openrec/data/test --model-root ../openrec/model
```

`gen_test_data.py` creates an impression funnel with expose, stay, click, collect and buy events.
The conversion probability depends on user interests, item metadata, popularity and position, so
rank and recall receive learnable rather than independent random signals. The artifact builder emits
feature snapshots, fitted LR/FM/LightGBM feature spaces, model artifacts, all recall tables and a hash
manifest. `tool/gen_recall_data.py` remains available as a standalone CLI when only recall is needed.

## Test

Run tests from the repository root. Shared helpers resolve the deterministic fixture under
`data/test`; copy it from `../openrec/data/test` as described in the install section when it is not
already present:

```shell
pytest -q test
pytest -q test/algorithm/recall/test_item_cf_i2i.py
pytest -q test/algorithm/rank/test_lr.py::test_train
pytest -q test/spark/test_runner.py
pytest -q test/spark/publisher test/test_packaging.py
```

For the smallest recall-contract check, the merge test uses fixed sequences and needs neither Spark
nor external services:

```shell
pytest -q test/algorithm/recall/test_item_cf_i2i_merge.py
```
