# EXP-003 — Q1 graph/data design

No neural training. [PROTOCOL_DRAFT](PROTOCOL_DRAFT.md) describes the limited
GO gate and a possible future learning protocol; it is not an executed training
preregistration. Source of truth for this capability: [graph_design.py](graph_design.py).

Requires the existing Python3.12 environment, NumPy2.5.4, NetworkX3.6.1; NetworkX
already appears in requirements-lock.txt and is declared in the `design` extra.
No new dependency installation or checkpoint edits are needed.

```bash
.venv/bin/python -m pytest -q experiments/EXP-003/tests
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 timeout 120s \
  .venv/bin/python experiments/EXP-003/graph_design.py \
  --output /tmp/exp003-design-replay
```

Choose a new output directory. `design.json` records graphs, minimality search,
spectra, cycles, distances, data/check hashes, oracle/relabeling checks and planned
compute. `metadata.json` records actual source commit/hashes/environment/elapsed
interval. Repeating the command at the same source/versions/seed yields the same
design.json; clock metadata and paths differ. No model import in this CLI.

Audited corpora are generated in memory and identified by hashes, avoiding large
duplicate fixtures in Git. Reconstruct with `training_data` and `evaluation_data`.
They are already exposed DESIGN FIXTURES, not a sealed future evaluation corpus.
The 2000-case lookup suite contains both seen/unseen query strata; select primary
cells with `unseen_cells`, never call the whole suite unseen. The shared eval
object is identical for both arms by construction. Overwrites are separate OOD
diagnostics. Whole-replicate relabelings are fixed across all cycles/splits.

The protected inventory includes frozen EXP-001/002 and the previous prior-art
audit. No files in those experiments, models or existing checkpoints are changed.
