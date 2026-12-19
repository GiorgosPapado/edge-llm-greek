"""Harness tests on the fake backend / canned llama-bench output. No model, binary or network is used."""
import json

import pytest

from edge_llm.bench.backends.fake import FakeBackend
from edge_llm.bench.backends.litertlm import LiteRTLMBackend
from edge_llm.bench.backends.llamacpp import LlamaCppBackend, LlamaCppConfig, parse_bench_json
from edge_llm.bench.metrics import decode_tps, measure_once, prefill_tps, ttft_seconds
from edge_llm.bench.protocol import Backend, BackendError, DecodeResult, PrefillResult
from edge_llm.bench.runner import protocol_warnings, run_bench
from edge_llm.cli import main
from edge_llm.text.fertility import count_words, fertility_report, load_hf_tokenizer, tokens_per_word


def test_metric_arithmetic():
    """TTFT = prefill + first token; tok/s = tokens / seconds; bad inputs raise."""
    p, one, d = PrefillResult(200, 0.5), DecodeResult(1, 0.1), DecodeResult(128, 6.4)
    assert prefill_tps(p) == 400 and decode_tps(d) == 20
    assert ttft_seconds(p, one) == pytest.approx(0.6)
    with pytest.raises(ValueError):
        ttft_seconds(p, d)
    with pytest.raises(ValueError):
        decode_tps(DecodeResult(5, 0))


def test_fake_backend_follows_protocol_and_is_deterministic():
    """FakeBackend satisfies Backend; same seed gives identical samples; zero jitter gives exact numbers."""
    assert isinstance(FakeBackend(), Backend)
    a = measure_once(FakeBackend(seed=1), 256, 32)
    assert a == measure_once(FakeBackend(seed=1), 256, 32)
    exact = measure_once(FakeBackend(prefill_tps=500, decode_tps=25, jitter=0), 1000, 50)
    assert exact["prefill_tps"] == pytest.approx(500) and exact["decode_tps"] == pytest.approx(25)
    assert exact["ttft_s"] == pytest.approx(2.0 + 1 / 25)


def test_run_bench_counts_and_closes_backends():
    """launches x repeats samples per prompt length; every backend is closed; warmup is not recorded."""
    made = []

    def factory():
        made.append(FakeBackend(seed=len(made)))
        return made[-1]

    res = run_bench(factory, [64, 128], gen_tokens=8, warmup=2, repeats=5, launches=3)
    assert len(made) == 3 and all(b.closed for b in made)
    assert res["per_prompt_length"]["64"]["decode_tps"]["n"] == 15
    assert res["peak_rss_mb"] == 512.0 and res["warnings"] == []
    assert res["per_prompt_length"]["64"]["g2_cv_le_10pct"] is True


def test_run_bench_flags_unstable_launches_and_short_protocol():
    """Launches with very different speed fail the G2 CV check; short protocols emit warnings."""
    speeds = iter([10.0, 20.0, 40.0])
    res = run_bench(lambda: FakeBackend(decode_tps=next(speeds), jitter=0), [64], 8, 2, 5, 3)
    assert res["per_prompt_length"]["64"]["g2_cv_le_10pct"] is False
    assert len(protocol_warnings(0, 1, 1)) == 3
    with pytest.raises(ValueError):
        run_bench(FakeBackend, [], 8)


def bench_json(entries):
    """Canned llama-bench style output with a banner line before the JSON."""
    return "banner line\n" + json.dumps(entries)


def test_parse_bench_json():
    """Picks the right entry, tolerates a banner, errors on missing/garbage output."""
    out = bench_json([{"n_prompt": 256, "n_gen": 0, "avg_ts": 100.0}, {"n_prompt": 0, "n_gen": 16, "avg_ts": 8.0}])
    assert parse_bench_json(out, 256, 0) == 100.0 and parse_bench_json(out, 0, 16) == 8.0
    for bad in (out, "no json", "[oops"):
        with pytest.raises(BackendError):
            parse_bench_json(bad, 1, 1)


def test_llamacpp_backend_with_injected_runner(tmp_path):
    """Command line, seconds derivation, RSS tracking and the pinned-release refusal, without a binary."""
    exe, model = tmp_path / "llama-bench.exe", tmp_path / "m.gguf"
    exe.write_text("x")
    model.write_text("x")
    calls = []

    def runner(cmd, timeout):
        calls.append((cmd, timeout))
        n_p, n_g = int(cmd[cmd.index("-p") + 1]), int(cmd[cmd.index("-n") + 1])
        return bench_json([{"n_prompt": n_p, "n_gen": n_g, "avg_ts": 50.0}]), 3 * 1024**2

    cfg = LlamaCppConfig(exe, model, "b0000-test", threads=4, timeout_s=12)
    be = LlamaCppBackend(cfg, runner)
    assert isinstance(be, Backend) and be.load() == 0.0
    p = be.prefill(500)
    assert p.seconds == pytest.approx(10.0) and be.decode(25).seconds == pytest.approx(0.5)
    cmd, timeout = calls[0]
    assert timeout == 12 and "-t" in cmd and cmd[cmd.index("-t") + 1] == "4" and cmd[cmd.index("-o") + 1] == "json"
    assert be.rss_bytes() == 3 * 1024**2
    for bad in ("", "PLACEHOLDER-tag"):
        with pytest.raises(BackendError):
            LlamaCppBackend(LlamaCppConfig(exe, model, bad), runner)
    with pytest.raises(BackendError):
        LlamaCppBackend(LlamaCppConfig(tmp_path / "nope", model, "b1"), runner).load()


def test_litertlm_is_a_stub():
    """The LiteRT-LM backend refuses to run."""
    with pytest.raises(NotImplementedError):
        LiteRTLMBackend()


def toy_tok(text):
    """Toy tokenizer: one token per 3 characters."""
    return [text[i : i + 3] for i in range(0, len(text), 3)]


def test_fertility_arithmetic_greek_english_greeklish():
    """Word counts and ratios are exact for the toy tokenizer; Greek (2-byte) words are not special-cased."""
    assert count_words("Το ελαιόλαδο, ΟΚ!") == 3 and count_words("kalimera kosme") == 2
    texts = ["abc def", "abcdef"]  # 3 + 2 tokens over 3 words
    assert tokens_per_word(toy_tok, texts) == pytest.approx((3 + 2) / 3)
    pairs = [{"el": "αβγδεζ ηθ", "en": "abc def"}]
    rep = fertility_report(toy_tok, pairs, ctx=100)
    assert rep["el_tokens_per_word"] == pytest.approx(3 / 2) and rep["en_tokens_per_word"] == pytest.approx(3 / 2)
    assert rep["effective_el_words_in_ctx"] == pytest.approx(100 / 1.5)
    with pytest.raises(ValueError):
        tokens_per_word(toy_tok, ["!!!"])


def test_hf_tokenizer_requires_pinned_revision():
    """Branch names and placeholders are rejected before any import or network call."""
    for rev in ("", "main", "PLACEHOLDER"):
        with pytest.raises(ValueError):
            load_hf_tokenizer("some/repo", rev)


def test_smoke_writes_labelled_stub_reports(tmp_path):
    """`smoke` writes only stub-labelled reports to the chosen dir and exits 0."""
    assert main(["smoke", "--out", str(tmp_path)]) == 0
    reports = sorted(tmp_path.glob("*.json"))
    assert len(reports) == 2
    for r in reports:
        data = json.loads(r.read_text(encoding="utf-8"))
        assert data["metadata"]["measurement_kind"] == "stub_backend" and "not a measurement" in data["label"]


def test_bench_desktop_missing_model_exits_2(tmp_path):
    """Missing GGUF is a clean error, not a crash."""
    args = ["bench-desktop", "--model", str(tmp_path / "none.gguf"), "--llama-bench", "x", "--release", "b1"]
    assert main(args) == 2
