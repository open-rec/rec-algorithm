# OpenRec Algorithms v0.2.7

- Group recall jobs, ranking samples, analytics and Elasticsearch publication under `spark`. Share snapshot loading and Spark submission helpers.
- Use a single recall catalog for job dispatch, supported algorithms and output tables.
- Share the PyTorch training and scoring code between LR and FM while preserving their separate model architectures.
- Keep feature catalog 19, bootstrap format 21 and the existing runner HTTP contract.

## Upgrade and rollback

Rebuild the wheel and the Spark runner image together. Direct Python
callers of the former jobs and publisher packages should use the modules
under [spark](https://github.com/open-rec/rec-algorithm/tree/v0.2.7/spark).
The runner starts with `python3 -m spark.runner`.

Keep published index versions and model artifacts during the upgrade. For
rollback, stop active submissions and restore the previous runner image and
matching Python package.
