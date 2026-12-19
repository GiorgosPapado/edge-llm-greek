# Provenance

Design ideas reused, code written fresh (clean-room).

| edge_llm piece | Design from | Note |
|---|---|---|
| common/stats.py, report.py | efficient-inference ort_common stats/report | percentile, latency stats, report with caveats; re-implemented, extended with bootstrap CI and mandatory metadata |
| licences/register.py | plan only | new |
| bench/* | efficient-inference measurement conventions | new |

No private golden set or confidential file name is used.
