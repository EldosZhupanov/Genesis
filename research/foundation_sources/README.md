# Primary-source snapshot index

Accessed2026-11-17. Only small configuration files and manifests are retained.
No model weights, training datasets, tokenizer files or third-party executable
source are vendored. Downloaded source was read as text, never imported.

- `manifest.json`: seven complete paper HTML versions/URLs/SHA256/official links.
- `hf_manifest.json`: six exact HF repository revisions, card/config hashes,
  file inventories and API safetensors counts (packed/export conventions vary).
- `github_manifest.json`: eleven pinned official repository revisions,
  README/license URLs and hashes.
- `code_manifest.json`: relevant constructor/kernel/script URLs and hashes.
- `license_manifest.json`: pinned Qwen/K3 license hashes and unversioned NVIDIA
  agreement access/hash; other repository licenses are in github_manifest.
- `*_config.json`: byte-identical small configs from those pinned revisions.
- `PROTECTED.json`:358 preexisting tracked file hashes; live NOW/status/log were
  excluded intentionally. No existing frozen evidence may be changed.
- `PRECALC_REVIEW.json`: independent agent review before CPU/meta calculation.

Re-fetch with an ordinary HTTPS GET at the exact manifest URL and compare SHA256.
No authentication or remote-code execution is needed for the inspected files.
The Git SHA and local source SHA of our calculator accompany retained results.
No claim is made that a moving `main` URL remains equivalent to these snapshots.

Parameter reconstruction: OLMo/KimiLinear/DeepSeek are independently recomputed
from static constructor shapes, then checked against HF metadata. Nemotron's
main+MTP identity was independently derived by the reviewer. Qwen's partial
split leaves an unresolved MTP/export remainder. K3 packed weights were not
reconstructed. Metadata count equality is weaker than loading and checking every
weight tensor; this review does not claim the latter.
