# rec-algorithm v0.2.2

Part of the OpenRec v0.2.2 source distribution.

- Resolve the bootstrap model directory under `openrec/model` and use the feature catalog shipped with the distribution.
- Build the sample CPU artifacts from the pinned data. Existing custom model roots and bootstrap build 19 remain supported.
- Rebuild the Python wheel before deploying Spark jobs. Keep the training and serving feature definitions in sync.

Use the [pinned component set](https://github.com/open-rec/openrec/blob/v0.2.2/release/openrec.json)
and the [upgrade and rollback guide](https://github.com/open-rec/openrec/blob/v0.2.2/RELEASE_NOTES.md).
See the [changelog](https://github.com/open-rec/rec-algorithm/blob/v0.2.2/CHANGELOG.md).
