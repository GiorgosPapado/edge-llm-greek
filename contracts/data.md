# Data contract

- Eval sources: public Greek documents only, one licence per source in data/eval/sources.yaml.
- Real farmer questions and expert answers live only in `data/private/`, which is gitignored (decided 2026-12-03). They are anonymised before saving. Only the schema, tooling and aggregate scores are committed; never the questions or answers themselves.
- Private or third-party data (documents, golden sets, file names) never enters this repo and is never derived from.
- Splits are document-grouped; the test split is touched only through the ledger (P1/P3).
- Eval data owner and expert review budget: OPEN (Q4).
- Calibration / held-out text (compression plan, phases C1-C3): public Greek Wikipedia only (data/eval/sources.yaml `src-elwiki-20231101`, register row `corpus-greek-wikipedia-elwiki-20231101`, licence UNVERIFIED, CC BY-SA 3.0 / GFDL reported). Use: imatrix calibration and held-out perplexity, never SFT text. Text stays in data/corpora/ (git-ignored); only document ids, hashes and counts are committed. Calibration and held-out are disjoint by document id and exact text hash, but come from ONE shard in the same distribution: an imatrix has an in-distribution advantage, absolute perplexity is likely contaminated, only within-model deltas are meaningful, and no agri held-out set exists. Any imatrix variant row in the licence register must carry `derived_from` to both the base model row and the corpus row.
