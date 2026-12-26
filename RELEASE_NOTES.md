# rec-algorithm v0.2.1

Source release candidate for OpenRec, prepared 2026-12-26.

- Keep envelope milliseconds when resolving training history. DELETE wins exact ties in cumulative and point-in-time readers.
- Treat non-finite event values as zero during feature materialization.
- Stage immutable sequence vectors, check all scenes and switch their aliases in one request. Use a new revision for changed vectors or older indexes without checksums.

Use the matching commits in the OpenRec distribution manifest. For rollback restore the
compatible v0.2.0 component set and its saved state. See [earlier changes](CHANGELOG.md).
