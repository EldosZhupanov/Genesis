# Foundation selection001: analytical evidence, not a learning experiment

Frozen calculator source commit `eabd91c35b8e21e03417e09a0ac5b618442d88f7`;
source SHA256 and environment in `metadata.json`. Base before this taskb9ffc32.

Replay from the repository root, into a new directory:

```bash
.venv/bin/python tools/foundation_costs.py --output /tmp/foundation-replay-001
.venv/bin/python -m pytest -q tests/test_foundation_costs.py
```

No optimizer, forward pass, training data, checkpoint or GPU kernel is used.
Twelve prospective designs are counted via integer formulas and torch meta
parameter shapes. `estimates.json` and `official_counts.json` are deterministic;
metadata elapsed time/platform details need not be byte-identical across replays.
The measured0.127431096s interval covers count/meta work after imports; it is not
paper-fetch time, total tool time or model speed. Seeds are inapplicable.

`hardware.json` records inspection only: nvidia-smi queried device availability. The analytical run executed no model;
the separate regression suite includes five existing CUDA smoke tests without
optimizer updates. All model FLOPs/memory values are **estimates with stated assumptions**.
Activation storage is a heuristic planning proxy; no measured GPU-hours/tok/s.

Independent reviewer replayed the frozen calculator in a separate temporary
directory: both numerical JSON files byte-identical, interval0.120695059s.
This is independent agent arithmetic review, not external human replication.
Detailed review/protection/test evidence accompanies the final handoff.
