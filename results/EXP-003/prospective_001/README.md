# Prospective Q1 corpus — 001

Generated before optimization by the new learning_pilot.py prepare stage; see
experiments/EXP-003/LEARNING_README.md and PROTOCOL_FROZEN.md. Exact seeds,
fixed token permutation, compressed data/config hashes and counts are in seal.json.
development.json.gz contains qualification, controls, training and exploratory ID
validation. sealed_final.json.gz is a procedural holdout (not access-controlled).
Only mechanical oracle validation/reviewer oracle-derived metric rehearsal was
performed before freeze; no trained model evaluated final. Semantic templates are
already known; independent noise does not make this an independent graph family.
Final controls may correlate/overlap; they are not model replications.

Decode standard-library gzip+JSON. Input digests are SHA256 of canonical token
arrays, whole-file seals hash the compressed bytes. gzip output is deterministic
(mtime=0). Source commit is the Git commit that first freezes these files alongside
the protocol; GPU metadata later records that commit and exact source hashes.
