"""Pins compress/ppl.py: parsers for llama-perplexity output (recorded b13024 fixtures plus malformed text),
bits-per-character with Greek / English / Greeklish character counting, scored-span counting, RAM estimate.

Pure: no weights, binaries or network. Run: pytest tests/unit/test_ppl_parse.py
Known-answer numbers are the recorded fixtures (Qwen3-0.6B BF16 vs Q4_K_M, 4 chunks): they pin the parser, not quality.
"""

import math
import unicodedata
from pathlib import Path

import pytest

from edge_llm.compress import ppl as P

FX = Path(__file__).resolve().parents[1] / "fixtures" / "ppl"


def _fx(stem: str) -> str:
    """stdout and stderr of a recorded run, joined (stderr first, as the tool prints the header there)."""
    return (
        (FX / f"{stem}.err.txt").read_text(encoding="utf-8")
        + "\n"
        + (FX / f"{stem}.out.txt").read_text(encoding="utf-8")
    )


def test_parse_perplexity_fixture():
    run = P.parse_perplexity(_fx("perplexity_4chunks"))
    assert (run.n_chunks, run.ctx) == (4, 512)
    assert run.ppl == pytest.approx(4.4453)
    assert run.ppl_stderr == pytest.approx(0.24265)
    assert run.running_ppl == pytest.approx([4.7140, 4.9851, 4.9471, 4.4453])
    assert run.scored_tokens == 4 * 255, "second half of each 512 window, minus the last target"


def test_parse_perplexity_order_independent():
    err = (FX / "perplexity_4chunks.err.txt").read_text(encoding="utf-8")
    out = (FX / "perplexity_4chunks.out.txt").read_text(encoding="utf-8")
    assert P.parse_perplexity(out + err).ppl == P.parse_perplexity(err + out).ppl


@pytest.mark.parametrize(
    "mutate",
    [
        lambda t: "",
        lambda t: "Hello from some other tool\n",
        lambda t: t.replace("Final estimate", "Final guess"),
        lambda t: t.replace("[4]4.4453,", ""),
        lambda t: t.replace("[4]4.4453,", "[4]9.9999,"),
        lambda t: t.replace("PPL = 4.4453", "PPL = nan"),
    ],
    ids=["empty", "other-tool", "no-final", "missing-chunk", "disagree", "nan"],
)
def test_parse_perplexity_malformed(mutate):
    with pytest.raises(P.PplParseError):
        P.parse_perplexity(mutate(_fx("perplexity_4chunks")))


def test_parse_kld_fixture():
    k = P.parse_kld(_fx("kld_4chunks"))
    assert (k.n_chunks, k.ctx, k.scored_tokens) == (4, 512, 1020)
    assert k.ppl_q == pytest.approx(4.908540) and k.ppl_base == pytest.approx(4.445256)
    assert k.kld_mean == pytest.approx(0.132445) and k.kld_mean_stderr == pytest.approx(0.007678)
    assert k.kld_p99 == pytest.approx(1.127973)
    assert k.kld_percentiles["99.9"] == pytest.approx(2.653455)
    assert k.kld_percentiles["0.1"] == pytest.approx(0.000013)
    assert (k.kld_median, k.kld_max, k.kld_min) == pytest.approx((0.060125, 2.803322, 0.000001))
    assert k.same_top_p_pct == pytest.approx(81.863) and k.same_top_p_stderr_pct == pytest.approx(1.207)
    assert k.dp_mean_pct == pytest.approx(-2.879) and k.dp_rms_pct == pytest.approx(13.505)
    assert k.ln_ppl_ratio == pytest.approx(math.log(k.ppl_q / k.ppl_base), abs=1e-4)


def test_parse_kld_survives_mangled_plus_minus():
    text = _fx("kld_4chunks").replace("±", "��")
    assert P.parse_kld(text).same_top_p_pct == pytest.approx(81.863)


@pytest.mark.parametrize("mangled", ["�", "��", "Î”"], ids=["one-fffd", "two-fffd", "cp1252"])
def test_parse_kld_survives_mangled_delta(mangled):
    text = _fx("kld_4chunks").replace("Δ", mangled)
    assert "Δ" not in text
    k = P.parse_kld(text)
    assert (k.dp_mean_pct, k.dp_rms_pct) == pytest.approx((-2.879, 13.505))


def test_scored_char_count_refuses_a_negative_span():
    ctx = 8
    offsets = [(i, i + 1) for i in range(ctx)]
    offsets[7] = (0, 0)  # last scored token ends before the first scored token starts
    with pytest.raises(ValueError, match="before it starts"):
        P.scored_char_count(offsets, 1, ctx)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda t: t.replace("99.0%   KLD:", "99.0%   XXX:"),
        lambda t: t.replace("Same top p:", "Same top q:"),
        lambda t: t.split("====== KL divergence")[0],
        lambda t: _fx("perplexity_4chunks"),
    ],
    ids=["no-p99", "no-same-top", "truncated", "wrong-mode"],
)
def test_parse_kld_malformed(mutate):
    with pytest.raises(P.PplParseError):
        P.parse_kld(mutate(_fx("kld_4chunks")))


# Greek (NFC and NFD with combining accents), English, Greeklish
@pytest.mark.parametrize(
    ("text", "chars"),
    [
        ("Ελλάδα", 6),
        (unicodedata.normalize("NFD", "Ελλάδα"), 7),
        ("Greece", 6),
        ("Ellada", 6),
        ("Η Ελλάδα, Greece / Ellada", 25),
        ("", 0),
    ],
)
def test_count_chars_code_points(text, chars):
    assert P.count_chars(text) == chars
    assert chars <= len(text.encode("utf-8"))


def test_bits_per_char_known_answer():
    # ppl 4 over 100 tokens = 200 bits; 50 chars -> 4 bits/char
    assert P.bits_per_char(4.0, 100, 50) == pytest.approx(4.0)
    # Greek is 2 bytes per letter in UTF-8 but one character: chars, not bytes, are the denominator
    greek, greeklish = "Ελλάδα", "Ellada"
    assert P.bits_per_char(2.0, 6, P.count_chars(greek)) == pytest.approx(
        P.bits_per_char(2.0, 6, P.count_chars(greeklish))
    )
    assert P.bits_per_char(2.0, 6, len(greek.encode())) < P.bits_per_char(2.0, 6, P.count_chars(greek))


@pytest.mark.parametrize("args", [(0.0, 10, 10), (2.0, 0, 10), (2.0, 10, 0), (-1.0, 10, 10)])
def test_bits_per_char_rejects_bad_input(args):
    with pytest.raises(ValueError):
        P.bits_per_char(*args)


def test_scored_char_count_spans_second_half_of_each_window():
    ctx, n = 8, 2  # scored window positions 5, 6, 7
    offsets = [(i * 2, i * 2 + 2) for i in range(ctx * n)]  # 2 characters per token
    assert P.scored_tokens_per_chunk(ctx) == 3
    assert P.scored_char_count(offsets, n, ctx) == n * 3 * 2
    with pytest.raises(ValueError):
        P.scored_char_count(offsets, 3, ctx)


def test_scored_char_count_split_multibyte_char_counted_once():
    ctx = 8
    offsets = [(i, i + 1) for i in range(ctx)]
    offsets[6] = offsets[7] = (6, 7)  # two byte-level tokens of one character 'ά'
    assert P.scored_char_count(offsets, 1, ctx) == 7 - 5


def test_ram_estimate_uses_file_size_and_grows_with_ctx():
    size = 484_219_840
    a = P.ram_estimate_gb("q4", size, n_layers=28, n_kv_heads=8, head_dim=128, ctx=2048)
    b = P.ram_estimate_gb("q4", size, n_layers=28, n_kv_heads=8, head_dim=128, ctx=4096)
    kv_2k = 2 * 28 * 8 * 128 * 2048 * 2 / 1e9
    assert a == pytest.approx(size / 1e9 + kv_2k + 0.5)
    assert b > a
