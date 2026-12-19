"""Chat-template golden fixture: well-formedness, GGUF header reader (synthetic bytes), opt-in network re-check."""

from __future__ import annotations

import hashlib
import json
import os
import struct
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import check_chat_templates as cct  # noqa: E402

GOLDEN = ROOT / "tests" / "fixtures" / "templates" / "golden.json"
CONTROL = ("<|im_end|>", "<end_of_turn>", "<|eot_id|>", "<|im_start|>", "<|turn>", "<turn|>")


def _s(text: str) -> bytes:
    b = text.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _kv(key: str, vtype: int, payload: bytes) -> bytes:
    return _s(key) + struct.pack("<I", vtype) + payload


def _gguf(template: str | None, version: int = 3) -> bytes:
    kvs = [
        _kv("general.name", 8, _s("x")),
        _kv("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, 3) + _s("α") + _s("b") + _s("<|im_end|>")),
        _kv("tokenizer.ggml.scores", 9, struct.pack("<IQ", 6, 3) + struct.pack("<3f", 0, 1, 2)),
        _kv("general.flag", 7, b"\x01"),
    ]
    if template is not None:
        kvs.append(_kv(cct.TEMPLATE_KEY, 8, _s(template)))
    return b"GGUF" + struct.pack("<IQQ", version, 0, len(kvs)) + b"".join(kvs)


def _fetch_from(data: bytes):
    return lambda start, length: data[start : start + length]


@pytest.fixture(scope="module")
def golden() -> dict:
    return json.loads(GOLDEN.read_text(encoding="utf-8"))


def test_fixture_is_well_formed(golden):
    registry = {cct.model_id(m): m for m in cct.load_models()}
    assert {e["model_id"] for e in golden["models"]} == set(registry)
    assert golden["system"] == cct.system_message()
    fetched = [e["model_id"] for e in golden["models"] if e["status"] == "fetched"]
    assert fetched, "golden fixture has no fetched model: every template would pass unchecked"
    for e in golden["models"]:
        m = registry[e["model_id"]]
        assert e["revision"] == m["revision"] and e["repo"] == m["repo"] and e["file"] == m["file"]
        assert e["status"] in ("fetched",) or e["status"].startswith("NOT VERIFIED"), e["status"]
        if e["status"] != "fetched":
            continue
        assert len(e["template_sha256"]) == 64 and e["template_chars"] > 100
        names = {c["name"] for c in golden["cases"]}
        assert {k.split("/")[0] for k in e["renders"]} == names
        for key, text in e["renders"].items():
            assert isinstance(text, str), f"{e['model_id']} {key}: {text}"
            assert text.endswith(("\n", ">")) and "ΠΛΑΙΣΙΟ" in text


def test_fixture_covers_greek_english_greeklish_and_control_tokens(golden):
    names = {c["name"] for c in golden["cases"]}
    assert {"greek", "english", "greeklish", "control_tokens"} <= names
    raw = next(c for c in golden["cases"] if c["name"] == "control_tokens")
    assert all(tok in raw["question_raw"] for tok in CONTROL)
    assert not any(tok in raw["question"] for tok in CONTROL)
    for e in golden["models"]:
        for key, text in e["renders"].items():
            if key.startswith("control_tokens/"):
                # the rendered turn markers come from the template only: the question part carries none of ours
                assert raw["question"] in text


def test_no_template_text_in_fixture(golden):
    blob = GOLDEN.read_text(encoding="utf-8")
    assert "{%" not in blob and "raise_exception" not in blob


def test_reader_finds_template_after_arrays():
    tpl = "{{ messages }} Ελληνικά"
    got, fetched = cct.read_template(_fetch_from(_gguf(tpl)))
    assert got == tpl and fetched > 0


def test_reader_without_template_and_bad_input():
    assert cct.read_template(_fetch_from(_gguf(None)))[0] is None
    with pytest.raises(cct.GgufError):
        cct.read_template(_fetch_from(b"NOPE" + b"\0" * 64))
    with pytest.raises(cct.GgufError):
        cct.read_template(_fetch_from(_gguf("x", version=1)))


def test_reader_spans_block_boundaries(monkeypatch):
    monkeypatch.setattr(cct, "BLOCK", 16)
    tpl = "t" * 200
    assert cct.read_template(_fetch_from(_gguf(tpl)))[0] == tpl


def test_render_is_sandboxed_and_rejects_bad_template():
    pytest.importorskip("jinja2")
    out = cct.render("{{ bos_token }}{% for m in messages %}{{ m['role'] }}|{% endfor %}", [{"role": "user"}])
    assert out == "user|"
    with pytest.raises(Exception):  # noqa: B017, PT011  (sandbox: unsafe attribute access is refused)
        cct.render("{{ ''.__class__.__mro__ }}", [])


@pytest.mark.network
@pytest.mark.skipif(
    os.environ.get("EDGE_LLM_NETWORK") != "1",
    reason="network test: set EDGE_LLM_NETWORK=1 (reads ~10 MB per model via HTTP Range)",
)
def test_real_headers_match_fixture(golden):
    by_id = {e["model_id"]: e for e in golden["models"]}
    for m in cct.load_models():
        template, _ = cct.fetch_template(m)
        e = by_id[cct.model_id(m)]
        assert template is not None
        assert hashlib.sha256(template.encode("utf-8")).hexdigest() == e["template_sha256"], cct.model_id(m)
        assert len(template) == e["template_chars"]
        if pytest.importorskip("jinja2"):
            case = golden["cases"][0]
            msgs = [
                {"role": "system", "content": cct.system_message()},
                {"role": "user", "content": cct.user_message(case["question"])},
            ]
            ((vname, kw),) = cct.variants(e["family"])
            assert cct.render(template, msgs, **kw) == e["renders"][f"{case['name']}/{vname}"]
