# edge-llm project invariants

- Clean-room: design ideas come from `efficient-inference` (see docs/PROVENANCE.md), code is written fresh. No file is copied.
- No model weights, tokenizer dumps or confidential data in git. `.gitignore` blocks weights. Private or third-party documents never enter this repo; the document corpus is public Greek sources only. Real farmer questions and expert answers stay in the gitignored `data/private/` and are never committed.
- Reporting rules (docs/REPORTING.md): every number carries its metadata block; desktop numbers are labelled "desktop proxy, not a phone measurement"; no claim without a committed results file; vendor numbers are labelled vendor-reported.
- Licence register: nothing is `verified` unless someone read the official text and filled `verified_on`, `source_url`, `verifier`. Planning facts are leads, not facts.
- `make test` needs no weights, network or phone. Real-model tests carry the `model` marker and skip with a reason.
- Every HF download pins `revision=`; every subprocess has a timeout.
- Greek + English + Greeklish cases in every text test.
