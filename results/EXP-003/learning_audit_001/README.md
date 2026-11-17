# CPU-only Q1 verification001

Standalone audit_learning.py frozen in commitf1a57b1. Independent serialized-token
parser, recomputed qualification/primary/conditionalbounds, source and305prior
hashes, CPU inference on all final suites. No optimizer or GPU. PASS with zero
argmax mismatches over5024queries per arm; CPU predictions retained separately.
AUDIT.json records exact command, script hash and measured wall11.864555575s.
metadata.json hashes outputs and identifies source commit. For replay choose a
new output path; see results/EXP-003/learning_001/README.md. This is verification,
not a second model initialization or independent experimental training replicate.
