# Model contract

- Candidate = (model, quant, ctx, runtime, RAG config) from data/registry/candidates.yaml (not created yet).
- Every artefact: pinned HF revision, SHA-256, licence row in data/registry/licences.yaml.
- Budgets (proposed, owner to confirm): TTFT p50 <= 4 s / p95 <= 8 s at 2k prompt, sustained decode >= 8 tok/s after 10 min, RSS <= 40% of RAM.
- Max download size per tier: OPEN. Weights hosting: OPEN.
