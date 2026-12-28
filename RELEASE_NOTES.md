# rec-algorithm v0.2.3

Part of the OpenRec v0.2.3 source distribution.

- Build daily New snapshots using the UTC business cutoff, publication time and expiry. Resolve event mutations before filtering analytics and cumulative recall by scene.
- Use catalog 19 with online support for four temporal features. Bootstrap build 21 records the event-time policy. Relative event time and explicit missing history are opt-in.
- Read fitted feature-space schemas 1, 2 and 3. Preserve each checkpoint and its own fitted feature space together. Regenerate sample artifacts when moving from v0.2.2.
- Support reproducible offline replay training for comparisons of ranking objectives.

See the [component guide](README.md) for setup and configuration.
