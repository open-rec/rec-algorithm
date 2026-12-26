# rec-algorithm v0.2.1

Released on 2026-12-26 as part of the OpenRec v0.2.1 source distribution.

- Keep envelope milliseconds when resolving training history. DELETE wins exact ties in cumulative and point-in-time readers.
- Treat non-finite event values as zero during feature materialization.
- Stage immutable sequence vectors, check all scenes and switch their aliases in one request. Use a new revision for changed vectors or older indexes without checksums.
- Return the sequence aliases in each published batch so Airflow can verify the affected scenes.

Use the commits in the [OpenRec v0.2.1 manifest](https://github.com/open-rec/openrec/blob/v0.2.1/release/openrec.json).
To roll back, restore the compatible v0.2.0 component set and its saved state.
See the [changelog](https://github.com/open-rec/rec-algorithm/blob/v0.2.1/CHANGELOG.md).
