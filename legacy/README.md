# Legacy v1 checkpoints

`run-a-v1.npz` was written by an older engine build. It stores only the
parameter vector, the optimizer step and one epsilon number; the companion
JSON records the run configuration that was used to produce it.

`truncated-v1.npz` is a deliberately truncated copy used to check that a bad
file is rejected without touching live state.
