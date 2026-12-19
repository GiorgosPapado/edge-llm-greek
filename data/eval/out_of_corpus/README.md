# Out-of-corpus questions (INVENTED)

`questions.jsonl`: 128 invented questions that the 64 synthetic passages (`data/eval/synthetic_retrieval/passages.jsonl`)
must NOT answer. Used to calibrate the not-found gate (`tools/gate_calibration.py`, `results/rag/gate_calibration.md`).

- 32 base questions x 4 script variants: `el` (accented Greek), `el_informal` (phone typing: no tonos, final sigma as
  sigma, no punctuation), `en`, `greeklish`.
- Kinds: 13 `off_domain` (geography, sport, cooking, tech, history, maths), 13 `near_domain` (agronomy topics that no
  passage covers: kiwi, peach, rice, tobacco, mushrooms, pigs, fish farming, saffron, rabbits, garlic, wheat rust,
  pistachio, hydroponics; hard negatives), 6 `chitchat` ("γεια σου", "τι κάνεις;", ...).
- `ooc-001-el_informal` is the real S25 test-build query, verbatim: `ποια η πρωτευουσα τησ γαλλιασ`.
- `topic_group` is the cluster for splitting and bootstrap: the four variants of one base question always share it,
  so they never straddle the dev/test split.
- `script_origin`: `rule` = generated (informal Greek by `informalise`, Greeklish by `tools/make_greeklish_fixtures.render`),
  `hand` = written by hand (Greek, English, chitchat Greeklish).

## How it was written, and what it is worth

Written by one author (a coding agent) at the same time as, and with knowledge of, the synthetic passages. INVENTED data:
not real farmer questions, optimistic (real out-of-corpus questions are messier and closer to the corpus). Do not
treat any number from it as evidence about real use. Real questions and expert answers belong in the gitignored
`data/private/` and never here.

Near-domain items were checked against their top-4 retrieved passages (`near_domain_top4_review` in
`results/rag/gate_calibration.json`); the reviewer is the same author, recorded in `reviewed_by`. An independent
agronomist check is still open.

Regenerate with `python tools/make_eval_variants.py` (`--check` verifies the committed files are current); do not edit
the JSONL by hand.
