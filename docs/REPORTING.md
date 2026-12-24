# Reporting rules

Enforced by edge_llm.common.report.write_results (a report missing any metadata field is not written).

- `git_sha` in a result file names a commit of the private history from before this repository was published. It records which run was which; it does not resolve here.
- Every number carries device, SoC, OS, runtime + version, model + revision + quant, ctx, threads, prompt length, run count, date, git sha, source results file.
- Desktop runs are labelled 'desktop proxy, not a phone measurement'. Fake-backend runs are labelled 'STUB BACKEND, not a measurement'.
- No claim without a committed results file. Vendor numbers are labelled vendor-reported and never mixed into our tables.
- Single-seed, single-device, proxy warnings sit next to the number.
- Dev-split numbers are optimistic; the test split is touched only via the ledger.
