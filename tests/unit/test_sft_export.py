"""A4: SFT export (merge, GGUF, quantise, verify, register). Pure helpers and the CLI guards: no weights, no network.

Greek, English and Greeklish strings appear in the tokenizer-parity probes. A model-marked test checks a real export
when `runs/sft_export/<run_id>/manifest.json` exists and is skipped otherwise.
Run: python -m pytest tests/unit/test_sft_export.py
"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml

from edge_llm.compress.ladder import ArtefactRecord, FileHash, Manifest
from edge_llm.compress.registry import load_compression_registry
from edge_llm.compress.task_eval_run import rungs_from_manifest
from edge_llm.licences.register import LicenceRow, load_register, render_markdown
from edge_llm.train import export as ex

ROOT = Path(__file__).resolve().parents[2]
REG = load_compression_registry(ROOT / "data/registry/compression.yaml")
BASE = next(m for m in REG.base_models if m.id == "qwen3-1.7b")
RUN_ID = "qwen3-1.7b-r16-lr0.0002-s0-1c146b00"
LABEL = "qwen3-1.7b+sft-1c146b00"
SHA = "a" * 64


def meta(**kw):
    base = {
        "run_id": RUN_ID,
        "base_model": "qwen3-1.7b",
        "base_revision": BASE.revision,
        "dataset_sha256": "d" * 64,
        "answers_sha256": "e" * 64,
        "answers_review_status": "spot-checked",
        "unreviewed": False,
    }
    return base | kw


def write_adapter(root: Path, **kw) -> Path:
    d = root / "sft" / RUN_ID / "adapter"
    d.mkdir(parents=True)
    (d / "adapter_config.json").write_text("{}", encoding="utf-8")
    (d / "adapter_model.safetensors").write_bytes(b"fake-weights")
    (d / "adapter_meta.json").write_text(json.dumps(meta(**kw)), encoding="utf-8")
    return d


def records(imatrix=True):
    def rec(quant, imat="none"):
        return ArtefactRecord(
            name=f"{LABEL}-{quant}.gguf",
            quant=quant,
            imatrix_id=imat,
            sha256=SHA,
            size_bytes=1000 if quant == "BF16" else 400,
            commands=[["llama-quantize", quant]],
            imatrix_sha256=SHA if imat != "none" else None,
            imatrix_source="calibration text" if imat != "none" else None,
        )

    out = [rec("BF16"), rec("Q8_0"), rec("Q4_K_M")]
    return out + ([rec("Q4_K_M", "greek")] if imatrix else [])


def manifest(recs, sft=None):
    files = [
        FileHash(name="model.safetensors", sha256=SHA, size_bytes=5),
        FileHash(name="config.json", sha256=SHA, size_bytes=5),
    ]
    return Manifest(
        model_id=LABEL,
        base_hf_repo=BASE.hf_repo,
        base_revision=BASE.revision,
        licence_register_id=BASE.licence_register_id,
        llamacpp_tag="b13024",
        llamacpp_commit="2ed8d09",
        llamacpp_commit_source="x",
        convert_script_source="x",
        tool_builds={"llama-quantize": "x"},
        model_files=files,
        revision_check="why",
        convert_script_sha256=SHA,
        llamacpp_source_check="x",
        tool_sha256={"llama-quantize": SHA},
        converter_env={"python": "3.12"},
        created="2026-12-17T00:00:00+00:00",
        artefacts=recs,
        sft_source=sft,
    )


# ---------------------------------------------------------------- guards


def test_revision_check_accepts_the_pinned_revision():
    ex.check_base_revision(meta(), BASE)


@pytest.mark.parametrize("bad", ["0" * 40, "main", ""])
def test_revision_check_refuses_other_revisions(bad):
    with pytest.raises(ex.ExportError, match="differs from the registry's pinned"):
        ex.check_base_revision(meta(base_revision=bad), BASE)


def test_revision_check_refuses_other_model():
    with pytest.raises(ex.ExportError, match="not the registry model"):
        ex.check_base_revision(meta(base_model="qwen3-0.6b"), BASE)


def test_read_adapter_meta_needs_files_and_fields(tmp_path):
    with pytest.raises(ex.ExportError, match="needs adapter_config.json"):
        ex.read_adapter_meta(tmp_path)
    d = write_adapter(tmp_path)
    assert ex.read_adapter_meta(d)["unreviewed"] is False
    (d / "adapter_meta.json").write_text(json.dumps({"run_id": "x"}), encoding="utf-8")
    with pytest.raises(ex.ExportError, match="lacks"):
        ex.read_adapter_meta(d)


def test_check_under_refuses_outside_runs(tmp_path):
    ex.check_under(tmp_path / "runs" / "a", tmp_path / "runs")
    with pytest.raises(ex.ExportError, match="outside"):
        ex.check_under(tmp_path / "other", tmp_path / "runs")


def test_adapter_sha_is_stable_and_changes_with_content(tmp_path):
    d = write_adapter(tmp_path)
    a, files = ex.adapter_dir_sha256(d)
    assert a == ex.adapter_dir_sha256(d)[0] and set(files) == {
        "adapter_config.json",
        "adapter_model.safetensors",
        "adapter_meta.json",
    }
    (d / "adapter_model.safetensors").write_bytes(b"other")
    assert ex.adapter_dir_sha256(d)[0] != a


# ---------------------------------------------------------------- plan and commands


def test_label_and_plan():
    assert ex.export_label("qwen3-1.7b", RUN_ID) == LABEL
    names = [a.filename for a in ex.plan_export(LABEL)]
    assert names == [
        f"{LABEL}-BF16.gguf",
        f"{LABEL}-Q8_0.gguf",
        f"{LABEL}-Q4_K_M.gguf",
        f"{LABEL}-Q4_K_M-imat-greek.gguf",
    ]


def test_commands_are_cpu_with_explicit_threads():
    imat = ex.imatrix_command(Path("imat"), Path("m.gguf"), Path("t.txt"), Path("o.dat"), 6, 512, 10)
    assert imat[imat.index("-ngl") + 1] == "0" and imat[-2:] == ["-t", "6"] and "--chunks" in imat
    q = ex.quantize_command(Path("q"), Path("a"), Path("b"), "Q4_K_M", 6, imatrix=Path("i.dat"))
    assert q == ["q", "--imatrix", "i.dat", "a", "b", "Q4_K_M", "6"]
    load = ex.load_check_command(Path("c"), Path("m.gguf"), "Γεια σου", 6)
    assert "Γεια σου" in load and load[load.index("--device") + 1] == "none" and load[-2:] == ["-t", "6"]
    assert load[load.index("-ngl") + 1] == "0"


# ---------------------------------------------------------------- manifest format


def test_manifest_round_trips_and_rungs_label(tmp_path):
    sft = ex.sft_source_block(
        meta(unreviewed=True),
        SHA,
        {"a": SHA},
        [FileHash(name="model.safetensors", sha256=SHA, size_bytes=5)],
        {"ok": True},
        True,
    )
    man = manifest(records(), sft)
    man.validate_complete()
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(man.model_dump(), indent=2, ensure_ascii=False), encoding="utf-8")
    back = Manifest.model_validate_json(path.read_text(encoding="utf-8"))
    assert (
        back == man and back.sft_source["unreviewed"] is True and back.sft_source["imatrix_recomputed_on_merged_model"]
    )
    labels = [r.key.label for r in rungs_from_manifest(back, tmp_path)]
    assert labels == [f"{LABEL}/BF16", f"{LABEL}/Q8_0", f"{LABEL}/Q4_K_M", f"{LABEL}/Q4_K_M+imat-greek"]


def test_ladder_manifest_without_sft_source_still_loads():
    assert manifest(records(False)).sft_source is None


def test_imatrix_variant_without_hash_is_invalid():
    recs = records()
    recs[-1].imatrix_sha256 = None
    with pytest.raises(ValueError, match="imatrix"):
        manifest(recs).validate_complete()


def test_size_table():
    rows = ex.size_table(records())
    assert [r["quant"] for r in rows] == ["BF16", "Q8_0", "Q4_K_M", "Q4_K_M"]
    assert rows[1]["share_of_bf16"] == 0.4 and rows[0]["sha256"] == SHA


# ---------------------------------------------------------------- licence rows


def test_licence_rows_are_unverified_and_not_shippable():
    rows = ex.licence_rows(LABEL, RUN_ID, records(), unreviewed=True)
    assert len(rows) == 5  # merged checkpoint + 4 GGUFs
    parsed = [LicenceRow(**r) for r in rows]
    assert all(
        r.status == "unverified" and not r.ship_candidate and r.derived_from == ex.BASE_LICENCE_ROW for r in parsed
    )
    assert all(ex.SFT_CORPUS_ROW in r.training_data for r in parsed)
    imat = [r for r in parsed if "imat" in r.id]
    assert len(imat) == 1 and "CC BY-SA" in imat[0].notes and ex.IMATRIX_CORPUS_ROW in imat[0].training_data
    assert all("UNREVIEWED" in r.notes for r in parsed) and len({r.id for r in parsed}) == 5
    assert all("UNREVIEWED" not in r["notes"] for r in ex.licence_rows(LABEL, RUN_ID, records(), unreviewed=False))


@pytest.mark.parametrize("eol", ["\n", "\r\n"])
def test_append_licence_rows_keeps_eol_and_is_idempotent(tmp_path, eol):
    reg = tmp_path / "licences.yaml"
    base = {"id": "base", "name": "Βάση", "kind": "llm", "licence_id": "x (reported)"}
    reg.write_bytes(
        (
            "rows:"
            + eol
            + "  - id: base"
            + eol
            + "    name: Βάση"
            + eol
            + "    kind: llm"
            + eol
            + "    licence_id: x (reported)"
            + eol
        ).encode()
    )
    rows = [{**base, "id": "own", "derived_from": "base", "training_data": "invented"}]
    assert ex.append_licence_rows(reg, rows) == ["own"]
    raw = reg.read_bytes()
    assert raw.count(b"\r\n") == (raw.count(b"\n") if eol == "\r\n" else 0)
    assert [r.id for r in load_register(reg)] == ["base", "own"]
    assert ex.append_licence_rows(reg, rows) == [] and reg.read_bytes() == raw


def test_real_register_accepts_the_new_rows(tmp_path):
    reg = tmp_path / "licences.yaml"
    reg.write_bytes((ROOT / "data/registry/licences.yaml").read_bytes())
    before = len(load_register(reg))
    ex.append_licence_rows(reg, ex.licence_rows("qwen3-1.7b+sft-ffffffff", RUN_ID, records(), unreviewed=False))
    rows = load_register(reg)
    assert len(rows) == before + 5 and all(not r.ship_candidate for r in rows if r.id.startswith("sft-"))


def test_render_register_keeps_crlf_and_lf(tmp_path):
    reg = tmp_path / "r.yaml"
    reg.write_text(
        yaml.safe_dump({"rows": [{"id": "a", "name": "A", "kind": "llm", "licence_id": "x"}]}), encoding="utf-8"
    )
    for existing, want_crlf in ((b"old\r\n", True), (b"old\n", False), (None, False)):
        out = tmp_path / "out.md"
        if existing is not None:
            out.write_bytes(existing)
        assert ex.render_register(reg, out, load_register, render_markdown) == 1
        raw = out.read_bytes()
        assert (raw.count(b"\r\n") == raw.count(b"\n")) is want_crlf and b"| a |" in raw


# ---------------------------------------------------------------- tokenizer parity (fakes)


class FakeTok:
    """Whitespace tokenizer with a fixed vocab; `shift` makes one word map to another id (a drifted tokenizer)."""

    def __init__(self, shift=0, special=("<|im_end|>",)):
        self.vocab = {w: i for i, w in enumerate("a b c d e f g h".split())} | {"<|im_end|>": 100 + shift}
        self.all_special_tokens = list(special)

    def get_vocab(self):
        return self.vocab

    def encode(self, text, add_special_tokens=False):
        return [sum(map(ord, w)) % 97 for w in text.split()]


def test_parity_ok_for_greek_english_greeklish():
    rep = ex.require_parity(ex.tokenizer_parity(FakeTok(), FakeTok()))
    assert rep["ok"] and {p["script"] for p in rep["probes"]} == {"el", "en", "greeklish"} and rep["n_probes"] == 6
    assert all(p["equal"] for p in rep["probes"])


def test_parity_detects_vocab_special_and_id_drift():
    assert not ex.tokenizer_parity(FakeTok(), FakeTok(shift=1))["vocab_equal"]
    assert not ex.tokenizer_parity(FakeTok(), FakeTok(special=("<|eot|>",)))["special_tokens_equal"]

    class Drift(FakeTok):
        def encode(self, text, add_special_tokens=False):
            return [*super().encode(text), 1] if "Pote" in text else super().encode(text)

    rep = ex.tokenizer_parity(FakeTok(), Drift())
    assert rep["mismatched"] and rep["mismatched"][0].startswith("greeklish")
    with pytest.raises(ex.ExportError, match="parity failed"):
        ex.require_parity(rep)


def test_probes_cover_three_scripts():
    assert set(ex.PROBES) == {"el", "en", "greeklish"} and all(len(v) >= 2 for v in ex.PROBES.values())
    assert any(ch in "αεηιο" for ch in ex.PROBES["el"][0]) and ex.PROBES["greeklish"][0].isascii()


# ---------------------------------------------------------------- merged files and tokenizer copy


def test_copy_base_tokenizer_and_merged_hashes(tmp_path):
    base, merged = tmp_path / "base", tmp_path / "merged"
    base.mkdir()
    merged.mkdir()
    (base / "tokenizer.json").write_text('{"Ελιά": 1}', encoding="utf-8")
    (base / "vocab.json").write_text("{}", encoding="utf-8")
    (merged / "tokenizer.json").write_text("drifted", encoding="utf-8")
    hashes = ex.copy_base_tokenizer(base, merged)
    assert (
        set(hashes) == {"tokenizer.json", "vocab.json"}
        and (merged / "tokenizer.json").read_text(encoding="utf-8") == '{"Ελιά": 1}'
    )
    with pytest.raises(Exception, match="needs"):
        ex.merged_file_hashes(merged)
    (merged / "model.safetensors").write_bytes(b"w")
    (merged / "config.json").write_text("{}", encoding="utf-8")
    assert {f.name for f in ex.merged_file_hashes(merged)} == {
        "model.safetensors",
        "config.json",
        "tokenizer.json",
        "vocab.json",
    }
    with pytest.raises(ex.ExportError, match="no tokenizer"):
        ex.copy_base_tokenizer(tmp_path / "empty", merged)


# ---------------------------------------------------------------- CLI guards


def load_tool():
    spec = importlib.util.spec_from_file_location("sft_export_under_test", ROOT / "tools" / "sft_export.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def cli(tmp_path, *extra):
    run_dir = tmp_path / "sft" / RUN_ID
    return ["--run-dir", str(run_dir), "--runs-root", str(tmp_path), "--threads", "2", *extra]


def test_cli_dry_run_prints_plan_and_writes_nothing(tmp_path, capsys):
    write_adapter(tmp_path)
    assert load_tool().main(cli(tmp_path, "--dry-run")) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["label"] == LABEL and len(plan["artefacts"]) == 4 and plan["unreviewed"] is False
    assert not (tmp_path / "sft_export").exists()


def test_cli_refuses_a_revision_that_is_not_the_pin(tmp_path):
    write_adapter(tmp_path, base_revision="1" * 40)
    with pytest.raises(SystemExit, match="refused.*differs"):
        load_tool().main(cli(tmp_path))
    assert not (tmp_path / "sft_export").exists()


def test_cli_refuses_run_dir_outside_runs_root(tmp_path):
    write_adapter(tmp_path)
    args = ["--run-dir", str(tmp_path / "sft" / RUN_ID), "--runs-root", str(tmp_path / "elsewhere"), "--threads", "2"]
    with pytest.raises(SystemExit, match="refused.*outside"):
        load_tool().main(args)


def test_cli_requires_explicit_threads(tmp_path):
    with pytest.raises(SystemExit):
        load_tool().main(["--run-dir", str(tmp_path)])


# ---------------------------------------------------------------- GGUF token parity (ids injected)

HELD = ["Η ελιά χρειάζεται νερό.", "", "Olive trees need water.", "H elia xreiazetai nero.", "  "]


def fake_hf(text):
    return [sum(map(ord, w)) % 97 for w in text.split()]


def test_parity_texts_cover_scripts_chatml_and_joined_lines():
    rows = ex.parity_texts(HELD)
    names = [r["name"] for r in rows]
    assert names[:6] == [f"probe-{s}-{i}" for s in ("el", "en", "greeklish") for i in (0, 1)]
    chat = next(r for r in rows if r["name"] == "probe-chatml")
    assert chat["parse_special"] and "<|im_start|>" in chat["text"]
    joined = rows[-1]
    assert joined["name"] == "heldout-first-3-lines" and joined["text"].count("\n") == 2  # blanks dropped
    assert not joined["parse_special"]
    assert len(ex.parity_texts(["x"] * 2500)[-1]["text"].split("\n")) == ex.HELDOUT_LINES
    assert ex.parity_texts([])[-1]["name"] == "probe-chatml"


def test_gguf_parity_equal_and_flags_passed():
    seen = []

    def gguf(text, parse_special):
        seen.append(parse_special)
        return fake_hf(text)

    rep = ex.gguf_token_parity(fake_hf, gguf, ex.parity_texts(HELD))
    assert rep["ok"] and rep["first_mismatch"] is None and rep["n_texts"] == 8
    assert seen.count(True) == 1 and all(t["equal"] for t in rep["texts"])


def test_gguf_parity_first_mismatch_by_text_and_offset():
    def gguf(text, parse_special):
        ids = fake_hf(text)
        if "Pote" in text:  # greeklish probe 0, text index 4: one id differs at offset 2
            ids[2] += 1
        if "\n" in text and "<|im_start|>" not in text:  # held-out join: shorter by one token
            ids = ids[:-1]
        return ids

    rep = ex.gguf_token_parity(fake_hf, gguf, ex.parity_texts(HELD))
    assert not rep["ok"] and rep["first_mismatch"] == {"text_index": 4, "name": "probe-greeklish-0", "token_offset": 2}
    last = rep["texts"][-1]
    assert not last["equal"] and last["mismatch"]["gguf_id"] is None  # length-only difference: offset = shorter length
    assert last["mismatch"]["token_offset"] == last["n_gguf"]


# ---------------------------------------------------------------- disk guard


class Usage:
    def __init__(self, free, total=300 * 10**9):
        self.free, self.total, self.used = free, total, total - free


def report(path, free, win=None, resolver=lambda p: p):
    return ex.disk_report(path, disk_usage=lambda p: Usage(free), resolver=resolver, win_free=lambda p: win)


def test_threshold_is_derived_from_the_plan():
    assert ex.DEFAULT_MIN_FREE_GB == round((3.5 + 3.5 + 1.9 + 2 * 1.1) * 1.5, 1) < 25.0


def test_nearest_existing_ancestor_for_a_missing_leaf(tmp_path):
    leaf = tmp_path / "sft_export" / "run-x"
    assert ex.nearest_existing(leaf) == tmp_path.resolve() or ex.nearest_existing(leaf) == tmp_path
    rep = ex.disk_report(leaf)
    assert Path(rep["measured"]) == ex.nearest_existing(leaf) and rep["usage_measured"]["total"] > 0


def test_junction_to_another_volume_is_measured_at_the_target_and_reported(tmp_path):
    (tmp_path / "bulk").mkdir()
    runs, bulk = str(tmp_path / "runs"), str(tmp_path / "bulk")

    def resolver(p):  # runs/ is a junction to bulk/ (standing in for another volume)
        return bulk + p[len(runs) :] if p.startswith(runs) else p

    seen = []
    leaf = tmp_path / "runs" / "sft_export" / "r1"
    rep = ex.disk_report(leaf, disk_usage=lambda p: seen.append(p) or Usage(5 * 10**9), resolver=resolver,
                         win_free=lambda p: None)  # fmt: skip
    assert Path(rep["measured"]) == tmp_path / "bulk"  # leaf and sft_export missing: nearest existing ancestor
    assert seen[0] == rep["measured"] and rep["reparse_hops"][0]["path"].endswith("r1")
    assert any(h["path"] == runs and h["resolves_to"] == bulk for h in rep["reparse_hops"])


def test_guard_message_names_path_volume_caller_and_total_free():
    rep = report(Path("runs/sft_export/r1"), 19_500_000_000, win=(19_500_000_000, 300 * 10**9, 298 * 10**9))
    assert rep["quota_limited"] and rep["caller_free_bytes"] == 19_500_000_000
    with pytest.raises(ex.ExportError) as e:
        ex.check_free_space(Path("runs/sft_export/r1"), 25.0, report_fn=lambda p: rep)
    msg = str(e.value)
    assert "19.5 GB" in msg and "18.2 GiB" in msg and "298.0 GB" in msg and "quota" in msg and "--min-free-gb 25" in msg
    assert rep["measured"] in msg and rep["volume_root"] in msg


def test_guard_passes_and_returns_the_report_when_enough_space():
    rep = report(Path("runs/x"), 100 * 10**9)
    assert ex.check_free_space(Path("runs/x"), ex.DEFAULT_MIN_FREE_GB, report_fn=lambda p: rep) is rep


def test_quant_ladder_guard_keeps_its_systemexit(tmp_path):
    spec = importlib.util.spec_from_file_location("quant_ladder_guard", ROOT / "tools" / "quant_ladder.py")
    sys.path.insert(0, str(ROOT / "tools"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    with pytest.raises(SystemExit, match="min-free-gb"):
        mod.check_free_space(tmp_path / "missing" / "leaf", 1e9)


def test_cli_disk_report_is_read_only_and_needs_no_threads(tmp_path, capsys):
    (tmp_path / "sft_export" / RUN_ID).mkdir(parents=True)
    (tmp_path / "sft_export" / RUN_ID / "manifest.json").write_text("{}", encoding="utf-8")
    assert load_tool().main(["--disk-report", "--all-exports", "--runs-root", str(tmp_path)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["reports"][0]["usage_measured"]["total"] > 0 and out["min_free_gb_default"] == ex.DEFAULT_MIN_FREE_GB
    assert sorted(p.name for p in (tmp_path / "sft_export" / RUN_ID).iterdir()) == ["manifest.json"]


# ---------------------------------------------------------------- real export (opt-in)


@pytest.mark.model
def test_real_export_manifest_if_present():
    path = ROOT / "runs" / ex.EXPORT_DIRNAME / RUN_ID / "manifest.json"
    if not path.is_file():
        pytest.skip(f"no real export at {path.relative_to(ROOT)} (run tools/sft_export.py first)")
    man = Manifest.model_validate_json(path.read_text(encoding="utf-8"))
    man.validate_complete()
    assert man.sft_source["tokenizer_parity"]["ok"] and man.sft_source["imatrix_recomputed_on_merged_model"]
    for rung in rungs_from_manifest(man, path.parent):
        assert rung.path.is_file() and rung.path.stat().st_size == rung.size_bytes
