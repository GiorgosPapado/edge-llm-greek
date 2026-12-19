# Model contract

- Candidate = (model, quant, ctx, runtime, RAG config) from data/registry/candidates.yaml (created in P3).
- Every artefact: pinned HF revision, SHA-256, licence row in data/registry/licences.yaml.
- Budgets (proposed, owner to confirm, Q2): TTFT p50 <= 4 s / p95 <= 8 s at 2k prompt, sustained decode >= 8 tok/s after 10 min, RSS <= 40% of RAM.
- Max download size per tier: OPEN (Q7). Weights hosting: OPEN (Q7).
