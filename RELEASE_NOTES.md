# OpenRec Algorithms v0.2.8

- Run offline CPU training in a separate Python environment on the Spark driver. Keep the interpreter used by Spark workers unchanged.
- Select the CPU or CUDA build stage through `TRAINING_DEVICE`. The starter workspace selects CPU.
- Use CPU PyTorch for algorithm tests and retain the Spark and feature contract checks.

## Upgrade and rollback

Use the matching Spark base image and runner image together. The feature catalog remains at version 19 and the model bundle format at 21. For rollback, restore the previous runner and its training image. Existing model snapshots remain compatible.
