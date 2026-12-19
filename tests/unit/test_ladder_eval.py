"""Pins tools/ladder_eval.py helpers that need no weights or binaries: command lines, held-out file check by hash
(rename-safe, never data/private), verdict wording, results-file metadata and caveats.

Pure: writes only to tmp_path. Run: pytest tests/unit/test_ladder_eval.py
"""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from edge_llm.common.report import report_paths

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def tool():
    spec = importlib.util.spec_from_file_location("ladder_eval_under_test", ROOT / "tools/ladder_eval.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_perplexity_cmd_modes(tool):
    plain = tool.perplexity_cmd("pp", Path("m.gguf"), Path("t.txt"), 99)
    assert plain[:9] == ["pp", "-m", "m.gguf", "-f", "t.txt", "-c", "512", "-ngl", "99"]
    assert "--chunks" not in plain and "--kl-divergence" not in plain
    base = tool.perplexity_cmd("pp", Path("m"), Path("t"), 0, 79, base=Path("b.bin"))
    assert base[-4:] == ["--chunks", "79", "--kl-divergence-base", "b.bin"]
    kld = tool.perplexity_cmd("pp", Path("m"), Path("t"), 0, 79, base=Path("b.bin"), kld=True)
    assert kld[-1] == "--kl-divergence" and "--kl-divergence-base" in kld


def _splits(tmp_path, name, text):
    (tmp_path / name).write_bytes(text.encode("utf-8"))  # bytes: write_text would turn \n into \r\n on Windows
    return {"split_text_sha256": {"heldout_x.txt": hashlib.sha256(text.encode("utf-8")).hexdigest()}}


@pytest.mark.parametrize("text", ["Η Ελλάδα είναι χώρα.\n", "Greece is a country.\n", "Ellada einai hora.\n"])
def test_heldout_text_accepts_matching_hash(tool, tmp_path, text):
    manifest = _splits(tmp_path, "heldout_x.txt", text)
    assert tool.heldout_text(tmp_path, "heldout_x", manifest) == tmp_path / "heldout_x.txt"


def test_heldout_text_refuses_changed_unknown_and_missing(tool, tmp_path):
    manifest = _splits(tmp_path, "heldout_x.txt", "Ελλάδα\n")
    (tmp_path / "heldout_x.txt").write_text("Ελλάδα, changed\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="SHA-256"):
        tool.heldout_text(tmp_path, "heldout_x", manifest)
    with pytest.raises(SystemExit, match="not in the split manifest"):
        tool.heldout_text(tmp_path, "heldout_general", manifest)
    (tmp_path / "heldout_x.txt").unlink()
    with pytest.raises(SystemExit, match="not found"):
        tool.heldout_text(tmp_path, "heldout_x", manifest)


@pytest.mark.parametrize(("rel", "agree"), [(0.0005, True), (-0.0099, True), (0.02, False), (-0.05, False)])
def test_verdict_wording(tool, rel, agree):
    v = tool.verdict(rel)
    assert v.startswith("AGREE") == agree
    assert "benign" not in v.lower() and "verified" not in v.lower().replace("not verified", "")


def _row(kld=True):
    row = {"name": "a.gguf", "size_bytes": 484_219_840, "ppl": 4.5, "ppl_stderr": 0.1, "bits_per_char": 1.9,
           "ram_gb_ctx2k": 1.6, "ram_gb_ctx4k": 1.8}  # fmt: skip
    return row | ({"kld_mean": 0.13, "kld_p99": 1.1, "same_top_p_pct": 81.0} if kld else {})


def test_table_marks_reference_and_names_missing(tool):
    models = {"m": {"rows": [_row(False), _row()], "missing_note": "m-Q2_K.gguf"}}
    md = tool.table_md(models)
    assert "reference" in md and "0.1300" in md and "m-Q2_K.gguf" in md


def test_results_files_carry_metadata_label_and_caveats(tool, tmp_path):
    meta = {k: "x" for k in ("device", "soc", "os", "runtime", "runtime_version", "model", "model_revision", "quant",
                             "ctx", "threads", "prompt_length", "run_count", "date", "git_sha")}  # fmt: skip
    meta["measurement_kind"] = "desktop_proxy"
    tool.write_with_table(tmp_path / "r", {"models": {}}, meta, tool.CAVEATS, "TABLE-HERE\n")
    payload = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    assert payload["label"] == "desktop proxy, not a phone measurement"
    assert any("ONE Wikipedia shard" in c for c in payload["caveats"])
    assert any("not the 2.5 chars/token proxy" in c for c in payload["caveats"])
    md = (tmp_path / "r.md").read_text(encoding="utf-8")
    assert md.index("## Caveats") < md.index("## Metadata") < md.index("TABLE-HERE") < md.index("## Results")
    incomplete = {k: v for k, v in meta.items() if k != "git_sha"}
    with pytest.raises(ValueError, match="git_sha"):
        tool.write_with_table(tmp_path / "bad", {}, incomplete, [], "")
    assert not (tmp_path / "bad.json").exists(), "nothing may be written without the full metadata block"


def test_new_modules_never_touch_private_data():
    for rel in ("tools/ladder_eval.py", "src/edge_llm/compress/ppl.py"):
        assert "data/private" not in (ROOT / rel).read_text(encoding="utf-8"), f"{rel} mentions data/private"


def test_work_dir_must_be_under_runs(tool, tmp_path):
    with pytest.raises(SystemExit, match="runs/"):
        tool.main(["--intrinsic", "--manifest", "m.json", "--llama-dir", ".", "--work-dir", str(tmp_path)])


class _Interrupted(BaseException):
    """Stands in for KeyboardInterrupt (a BaseException that is not an Exception)."""


def _fixture_text(*names):
    return "".join((ROOT / "tests/fixtures/ppl" / n).read_text(encoding="utf-8") for n in names)


PROV = {"tool_version": 2, "git_sha": "abc1234", "perplexity_sha256": "b" * 64, "compute_device": "CPU (-ngl 0)"}


def _fake_env(tool, tmp_path, monkeypatch, fail_tag=None, failure=None, base_payload=b"x" * 10, prov=None,
              real_planned=False):  # fmt: skip
    """Fake every external piece of evaluate_model. Returns (work dir, list of the run_tool tags called).

    The kldbase run writes a partial logits file (`base_payload`), then raises `failure` when `fail_tag` is a prefix
    of its tag. `prov` is the provenance the run reports; `real_planned` keeps the real registry ladder."""
    ppl_text = _fixture_text("perplexity_4chunks.err.txt", "perplexity_4chunks.out.txt")
    kld_text = _fixture_text("kld_4chunks.err.txt", "kld_4chunks.out.txt")
    calls: list[str] = []
    ids = list(range(2048))

    def fake_run_tool(cmd, timeout_s, log_dir, tag):
        calls.append(tag)
        if "--kl-divergence-base" in cmd and "--kl-divergence" not in cmd:
            Path(cmd[cmd.index("--kl-divergence-base") + 1]).write_bytes(base_payload)
        if fail_tag and tag.startswith(fail_tag):
            raise failure
        return "", kld_text if tag.startswith("kld-") else ppl_text, 0.1

    monkeypatch.setattr(tool, "run_tool", fake_run_tool)
    monkeypatch.setattr(tool, "verify_artefacts", lambda man, d: None)
    monkeypatch.setattr(tool, "llama_exe", lambda d, n: "llama-perplexity")
    monkeypatch.setattr(tool, "hf_tokens", lambda d, t: (ids, [(i, i + 1) for i in ids]))
    monkeypatch.setattr(tool, "llama_token_ids", lambda *a: ids)
    monkeypatch.setattr(tool, "vocab_size", lambda d: 10)
    monkeypatch.setattr(tool, "kv_geometry", lambda d: {"n_layers": 1, "n_kv_heads": 1, "head_dim": 1})
    monkeypatch.setattr(tool, "rope_freq_base", lambda p: 1000000.0)
    if not real_planned:
        monkeypatch.setattr(tool, "_planned_names", lambda man: [])
    monkeypatch.setattr(tool, "run_provenance", lambda exe, ngl: dict(prov or PROV))
    text = tmp_path / "heldout.txt"
    text.write_text("x", encoding="utf-8")
    return tmp_path / "work", calls


def _evaluate_with(tool, tmp_path, monkeypatch, base_failure, commit="abc"):
    work, calls = _fake_env(tool, tmp_path, monkeypatch, "kldbase", base_failure)
    man, args = _fake_manifest_args(tmp_path, work, commit)
    try:
        tool.evaluate_model(args, man, {"split_text_sha256": {"heldout.txt": "0" * 64}}, tmp_path / "heldout.txt")
    finally:
        assert not list(work.glob("*.bin")), "BF16 logits file must be removed when the base run does not finish"


def _fake_manifest_args(tmp_path, work, commit="abc", rev="rev", extra=False, model_id="m"):
    from types import SimpleNamespace

    def art(q, sha):
        return SimpleNamespace(name=f"{model_id}-{q}.gguf", quant=q, imatrix_id="none", size_bytes=1, sha256=sha)

    arts = [art("BF16", "0" * 64), art("Q8_0", "1" * 64)] + ([art("Q4_K_M", "3" * 64)] if extra else [])
    man = SimpleNamespace(artefacts=arts, model_id=model_id, llamacpp_commit=commit, base_revision=rev)
    args = SimpleNamespace(
        manifest=tmp_path / "manifest.json",
        work_dir=work,
        llama_dir=tmp_path,
        model_dir=tmp_path,
        ngl=0,
        ppl_chunks=4,
        kld_tokens=500,
        min_free_gb=0.0,
        keep_logits=False,
    )
    return man, args


@pytest.mark.parametrize("failure", [SystemExit("timeout"), _Interrupted()], ids=["failed-or-timeout", "interrupted"])
def test_base_logits_removed_when_the_base_run_fails(tool, tmp_path, monkeypatch, failure):
    with pytest.raises(type(failure)):
        _evaluate_with(tool, tmp_path, monkeypatch, failure)


def _run_eval(tool, tmp_path, monkeypatch, commit="abc", fail_tag=None, failure=None, extra=False, ngl=0,
              kld_tokens=500, rev="rev", model_id="m", **env):  # fmt: skip
    work, calls = _fake_env(tool, tmp_path, monkeypatch, fail_tag, failure, **env)
    man, args = _fake_manifest_args(tmp_path, work, commit, rev, extra, model_id)
    args.ngl, args.kld_tokens = ngl, kld_tokens
    entry = tool.evaluate_model(args, man, {"split_text_sha256": {"heldout.txt": "0" * 64}}, tmp_path / "heldout.txt")
    return entry, calls


def test_resume_skips_recorded_work_and_gives_same_rows(tool, tmp_path, monkeypatch):
    first, calls1 = _run_eval(tool, tmp_path, monkeypatch)
    assert calls1 == ["ppl-m-BF16.gguf", "ppl-m-Q8_0.gguf", "kldbase-m", "kld-m-Q8_0.gguf"]
    assert (tmp_path / "work/ladder_results_m.json").is_file()
    second, calls2 = _run_eval(tool, tmp_path, monkeypatch)
    assert calls2 == [], f"a finished evaluation must not run any subprocess again: {calls2}"
    assert second["rows"] == first["rows"] and second["bf16_logits_file_bytes"] == 10


def test_resume_after_a_failed_kld_run_repeats_only_the_kld_part(tool, tmp_path, monkeypatch):
    with pytest.raises(SystemExit):
        _run_eval(tool, tmp_path, monkeypatch, fail_tag="kld-", failure=SystemExit("timeout"))
    _, calls = _run_eval(tool, tmp_path, monkeypatch)
    assert calls == ["kldbase-m", "kld-m-Q8_0.gguf"], f"perplexity results were recorded and must be reused: {calls}"


@pytest.mark.parametrize("commit", ["def", "Ελλάδα-ghi", "Greece-jkl", "Ellada-mno"])
def test_changed_manifest_invalidates_recorded_results(tool, tmp_path, monkeypatch, commit):
    _run_eval(tool, tmp_path, monkeypatch)
    _, calls = _run_eval(tool, tmp_path, monkeypatch, commit=commit)
    assert calls[:2] == ["ppl-m-BF16.gguf", "ppl-m-Q8_0.gguf"], f"changed manifest must re-run everything: {calls}"


def test_result_key_depends_on_artefact_files_and_settings(tool, tmp_path):
    man, args = _fake_manifest_args(tmp_path, tmp_path / "w")
    ref, q8 = man.artefacts
    base = tool.result_key(man, q8, ref, args, "t")
    assert tool.result_key(man, q8, ref, args, "t") == base
    assert tool.result_key(man, q8, ref, args, "other-text") != base
    args.ppl_chunks = 5
    assert tool.result_key(man, q8, ref, args, "t") != base
    args.ppl_chunks = 4
    q8.sha256 = "2" * 64
    assert tool.result_key(man, q8, ref, args, "t") != base


@pytest.mark.parametrize("rev", ["rev2", "Ελλάδα-αναθεώρηση", "Greece-rev", "Ellada-anatheorisi"])
def test_result_key_changes_with_reference_ngl_kld_tokens_base_revision_and_provenance(tool, tmp_path, rev):
    man, args = _fake_manifest_args(tmp_path, tmp_path / "w")
    ref, q8 = man.artefacts
    base = tool.result_key(man, q8, ref, args, "t", dict(PROV))
    assert tool.result_key(man, q8, ref, args, "t", dict(PROV)) == base
    ref.sha256 = "9" * 64
    assert tool.result_key(man, q8, ref, args, "t", dict(PROV)) != base
    ref.sha256 = "0" * 64
    args.ngl = 99
    assert tool.result_key(man, q8, ref, args, "t", dict(PROV)) != base
    args.ngl = 0
    args.kld_tokens = 501
    assert tool.result_key(man, q8, ref, args, "t", dict(PROV)) != base
    args.kld_tokens = 500
    man.base_revision = rev
    assert tool.result_key(man, q8, ref, args, "t", dict(PROV)) != base
    man.base_revision = "rev"
    for field, value in (("git_sha", "abc1234-dirty"), ("perplexity_sha256", "c" * 64),
                         ("compute_device", "NVIDIA GeForce RTX 3060"), ("tool_version", 1)):  # fmt: skip
        assert tool.result_key(man, q8, ref, args, "t", PROV | {field: value}) != base, field


def test_unreadable_record_is_ignored_not_fatal(tool, tmp_path):
    p = tmp_path / "rec.json"
    p.write_text("{not json", encoding="utf-8")
    assert tool.load_cache(p)["entries"] == {}


def test_cache_cannot_be_reused_across_provenance(tool, tmp_path, monkeypatch):
    _run_eval(tool, tmp_path, monkeypatch)
    for changed in ({"git_sha": "abc1234-dirty"}, {"perplexity_sha256": "c" * 64},
                    {"compute_device": "NVIDIA GeForce RTX 3060"}):  # fmt: skip
        _, calls = _run_eval(tool, tmp_path, monkeypatch, prov=PROV | changed)
        assert calls[:2] == ["ppl-m-BF16.gguf", "ppl-m-Q8_0.gguf"], f"{changed}: recorded results were reused"


def test_entries_record_their_provenance_and_the_model_entry_carries_it(tool, tmp_path, monkeypatch):
    entry, _ = _run_eval(tool, tmp_path, monkeypatch)
    rec = json.loads((tmp_path / "work/ladder_results_m.json").read_text(encoding="utf-8"))
    assert entry["provenance"] == PROV
    assert all(e["provenance"] == PROV for e in rec["entries"].values())
    assert entry["kld_base_sha256"] == hashlib.sha256(b"x" * 10).hexdigest()


def _corrupt(tmp_path, edit):
    path = tmp_path / "work/ladder_results_m.json"
    rec = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps(edit(rec)), encoding="utf-8")


@pytest.mark.parametrize(
    "edit",
    [lambda r: [], lambda r: r | {"entries": []}, lambda r: r | {"entries": {"m-Q8_0.gguf": "x"}},
     lambda r: r | {"ppl_fields": ["ppl"]}, lambda r: r | {"version": 1},
     lambda r: r["entries"]["m-Q8_0.gguf"].update(ppl={"ppl": 1.0}) or r,  # fields missing: TypeError
     lambda r: r["entries"]["m-Q8_0.gguf"].update(ppl=dict(r["entries"]["m-Q8_0.gguf"]["ppl"], extra=1)) or r,
     lambda r: r["entries"]["m-Q8_0.gguf"].update(ppl=dict(r["entries"]["m-Q8_0.gguf"]["ppl"], ppl="Ελλάδα")) or r,
     lambda r: r["entries"]["m-Q8_0.gguf"].update(kld={"kld_mean": 1}) or r],
    ids=["list", "entries-list", "entry-str", "other-fields", "old-version", "ppl-missing", "ppl-extra", "ppl-type",
         "kld-missing"],
)  # fmt: skip
def test_malformed_but_valid_json_record_is_recomputed_not_fatal(tool, tmp_path, monkeypatch, edit):
    first, _ = _run_eval(tool, tmp_path, monkeypatch)
    _corrupt(tmp_path, edit)
    second, calls = _run_eval(tool, tmp_path, monkeypatch)
    assert calls, "the damaged part must be recomputed"
    assert second["rows"] == first["rows"]


def test_kld_from_a_regenerated_different_base_is_recomputed_not_mixed(tool, tmp_path, monkeypatch):
    with pytest.raises(SystemExit):  # Q4_K_M's KLD fails after Q8_0's was recorded against base "x"
        _run_eval(tool, tmp_path, monkeypatch, extra=True, fail_tag="kld-m-Q4_K_M", failure=SystemExit("timeout"))
    first_sha = hashlib.sha256(b"x" * 10).hexdigest()
    entry, calls = _run_eval(tool, tmp_path, monkeypatch, extra=True, base_payload=b"y" * 10)
    assert calls == ["kldbase-m", "kld-m-Q8_0.gguf", "kld-m-Q4_K_M.gguf"], calls  # Q8_0 recomputed too
    new_sha = hashlib.sha256(b"y" * 10).hexdigest()
    assert {r["kld_base_sha256"] for r in entry["rows"] if "kld_mean" in r} == {new_sha} != {first_sha}
    assert entry["kld_base_sha256"] == new_sha and entry["bf16_logits_file_bytes"] == 10
    assert not list((tmp_path / "work").glob("*.bin"))
    again, calls = _run_eval(tool, tmp_path, monkeypatch, extra=True, base_payload=b"z" * 10)
    assert calls == [] and again["kld_base_sha256"] == new_sha, "a consistent record needs no new base"


def test_records_of_two_different_bases_are_all_recomputed(tool, tmp_path, monkeypatch):
    _run_eval(tool, tmp_path, monkeypatch, extra=True)
    _corrupt(tmp_path, lambda r: r["entries"]["m-Q8_0.gguf"]["kld"].update(kld_base_sha256="f" * 64) or r)
    _, calls = _run_eval(tool, tmp_path, monkeypatch, extra=True)
    assert calls == ["kldbase-m", "kld-m-Q8_0.gguf", "kld-m-Q4_K_M.gguf"], calls


def test_changed_kld_tokens_or_ngl_re_runs_the_kld_part(tool, tmp_path, monkeypatch):
    _run_eval(tool, tmp_path, monkeypatch)
    _, calls = _run_eval(tool, tmp_path, monkeypatch, kld_tokens=900)
    assert "kldbase-m" in calls and "ppl-m-BF16.gguf" in calls


def test_allow_partial_names_the_missing_artefact_with_the_real_registry_ladder(tool, tmp_path, monkeypatch):
    # model id of the committed registry, only BF16 + Q8_0 in the manifest: the other rungs must be named
    entry, _ = _run_eval(tool, tmp_path, monkeypatch, model_id="qwen3-0.6b", real_planned=True)
    assert [r["name"] for r in entry["rows"]] == ["qwen3-0.6b-BF16.gguf", "qwen3-0.6b-Q8_0.gguf"]
    assert "qwen3-0.6b-Q4_K_M.gguf" in entry["missing_note"] and "Q8_0" not in entry["missing_note"]
    assert "none of the planned" not in entry["missing_note"]


def test_save_cache_uses_a_per_process_temp_name_and_leaves_none_behind(tool, tmp_path):
    p = tmp_path / "w" / "rec.json"
    tool.save_cache(p, {"entries": {"Ελλάδα": {}, "Ellada": {}}})
    assert json.loads(p.read_text(encoding="utf-8"))["entries"].keys() == {"Ελλάδα", "Ellada"}
    assert list(p.parent.iterdir()) == [p]


def _manifest_json(names):
    arte = [{"name": n, "quant": "BF16" if "BF16" in n else "Q8_0", "sha256": "0" * 64, "size_bytes": 1,
             "commands": []} for n in names]  # fmt: skip
    return json.dumps(
        {
            "model_id": "m",
            "base_hf_repo": "r/m",
            "base_revision": "rev",
            "licence_register_id": "x",
            "created": "2026-12-12",
            "llamacpp_tag": "b1",
            "llamacpp_commit": "abc",
            "llamacpp_commit_source": "s",
            "convert_script_source": "s",
            "tool_builds": {},
            "artefacts": arte,
        }
    )


def test_missing_artefact_is_an_error_unless_partial_is_allowed(tool, tmp_path, capsys):
    (tmp_path / "manifest.json").write_text(_manifest_json(["m-BF16.gguf", "m-Q8_0.gguf"]), encoding="utf-8")
    (tmp_path / "m-BF16.gguf").write_bytes(b"x")
    with pytest.raises(SystemExit, match=r"m-Q8_0\.gguf.*--allow-partial"):
        tool.load_manifest(tmp_path / "manifest.json")
    man = tool.load_manifest(tmp_path / "manifest.json", allow_partial=True)
    assert [a.name for a in man.artefacts] == ["m-BF16.gguf"]
    assert "skipping m-Q8_0.gguf" in capsys.readouterr().out
    (tmp_path / "m-Q8_0.gguf").write_bytes(b"x")
    assert len(tool.load_manifest(tmp_path / "manifest.json").artefacts) == 2


@pytest.mark.parametrize(
    ("ngl", "llama_dir", "gpus", "fails"),
    [(99, "runs/llama.cpp/b1-cuda/bin", [], True), (99, "runs/llama.cpp/b1-cuda/bin", [(0, "RTX 3060")], False),
     (0, "runs/llama.cpp/b1-cuda/bin", [], False), (99, "runs/llama.cpp/b1-cpu/bin", [], False),
     (-1, "runs/llama.cpp/b1-cpu/bin", [], True)],
)  # fmt: skip
def test_device_validation_is_actionable_and_cpu_keeps_working(tool, ngl, llama_dir, gpus, fails):
    from types import SimpleNamespace

    args = SimpleNamespace(ngl=ngl, llama_dir=Path(llama_dir))
    if fails:
        with pytest.raises(SystemExit, match=r"--ngl"):
            tool.validate_device(args, gpus)
    else:
        tool.validate_device(args, gpus)


def test_gpu_list_parses_nvidia_smi_and_survives_its_absence(tool, monkeypatch):
    from types import SimpleNamespace

    out = SimpleNamespace(returncode=0, stdout="0, NVIDIA GeForce RTX 3060\n")
    monkeypatch.setattr(tool.subprocess, "run", lambda *a, **k: out)
    assert tool.list_gpus() == [(0, "NVIDIA GeForce RTX 3060")]

    def missing(*a, **k):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(tool.subprocess, "run", missing)
    assert tool.list_gpus() == []


@pytest.mark.parametrize("text", ["Η Ελλάδα είναι χώρα.", "Greece is a country.", "Ellada einai hora."])
def test_sanity_results_keep_the_llama_half_when_transformers_fails(tool, text):
    llama = {"cuda_ngl": {"ppl": 5.0}, "cpu_ngl0": {"ppl": 5.01}}
    base = {"slice": {"source": text}, "llama_perplexity_bf16_gguf": llama}
    oom = {"fp32": {"error": "out of memory loading or running transformers fp32"}}
    out = tool.sanity_results(base, llama, oom)
    assert out["llama_perplexity_bf16_gguf"] == llama and out["slice"]["source"] == text
    assert out["verdict_vs_hf_fp32"].startswith("NOT AVAILABLE: out of memory")
    assert out["verdict_vs_hf_bf16"] == "NOT AVAILABLE: not run yet"
    assert "llama_cuda_vs_llama_cpu" in out["relative_difference"]
    done = tool.sanity_results(base, llama, {"fp32": {"ppl": 5.0}, "bf16": {"ppl": 5.02}})
    assert done["verdict_vs_hf_fp32"].startswith("AGREE") and done["verdict_vs_hf_bf16"].startswith("AGREE")


def test_hf_ppl_guarded_turns_oom_into_an_error_entry_only(tool, monkeypatch):
    def oom(*a):
        raise RuntimeError("CUDA out of memory. Tried to allocate 1 GiB")

    monkeypatch.setattr(tool, "hf_ppl", oom)
    res = tool.hf_ppl_guarded(Path("m"), [1], 1, "fp32", "cuda")
    assert "out of memory" in res["error"] and "llama.cpp results are unaffected" in res["error"]

    def cpu_oom(*a):
        raise RuntimeError("[enforce fail at alloc_cpu.cpp:117] DefaultCPUAllocator: not enough memory: you tried")

    monkeypatch.setattr(tool, "hf_ppl", cpu_oom)
    assert "error" in tool.hf_ppl_guarded(Path("m"), [1], 1, "bf16", "cpu")

    def other(*a):
        raise RuntimeError("shape mismatch")

    monkeypatch.setattr(tool, "hf_ppl", other)
    with pytest.raises(RuntimeError, match="shape mismatch"):
        tool.hf_ppl_guarded(Path("m"), [1], 1, "fp32")


def test_logits_disk_guard_uses_chunks_vocab_and_margin(tool, tmp_path):
    need = tool.check_logits_disk(tmp_path, 2, 1000, 0.0)
    assert need == 2 * 255 * 1000 * 2
    with pytest.raises(SystemExit, match="not writing"):
        tool.check_logits_disk(tmp_path, 10**7, 151936, 0.0)


def test_run_tool_timeout_writes_partial_logs(tool, tmp_path, monkeypatch):
    import subprocess

    def boom(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, 1, output="γεια partial".encode(), stderr=b"warn")

    monkeypatch.setattr(tool.subprocess, "run", boom)
    with pytest.raises(SystemExit, match="timeout"):
        tool.run_tool(["x"], 1, tmp_path / "logs", "t")
    assert (tmp_path / "logs/t.out.log").read_text(encoding="utf-8") == "γεια partial"
    assert (tmp_path / "logs/t.err.log").read_text(encoding="utf-8") == "warn"


def test_metadata_names_the_device_that_computed(tool):
    from types import SimpleNamespace

    args = SimpleNamespace(ngl=0, llama_dir=Path("runs/llama.cpp/b13024-cuda/bin"))
    assert "CPU compute (-ngl 0)" in tool.compute_note(args)
    assert "CUDA build" in "CUDA build binary; " + tool.compute_note(args)
    args.ngl = 99
    assert "-ngl 99" in tool.compute_note(args) and "CPU" not in tool.compute_note(args)
    both = tool.compute_note(args, both=True)
    assert "-ngl 99" in both and "-ngl 0" in both and "both were run" in both


def test_device_resolver_respects_ngl_zero_and_missing_gpu(tool):
    from types import SimpleNamespace

    gpu = [(0, "RTX 3060")]
    assert tool.resolve_device(SimpleNamespace(ngl=99), gpu) == "cuda"
    assert tool.resolve_device(SimpleNamespace(ngl=0), gpu) == "cpu"
    assert tool.resolve_device(SimpleNamespace(ngl=99), []) == "cpu"


def _sanity_env(tool, tmp_path, monkeypatch, ngl, gpus):
    """bf16_sanity with every external piece faked. Returns (args, list of (dtype, dev) seen by the HF half)."""
    from types import SimpleNamespace

    ppl_text = _fixture_text("perplexity_4chunks.err.txt", "perplexity_4chunks.out.txt")
    held = tmp_path / "heldout_x.txt"
    held.write_text("Η Ελλάδα\nGreece\nEllada\n", encoding="utf-8")
    (tmp_path / "config.json").write_text(json.dumps({"rope_theta": 1000000.0}), encoding="utf-8")
    splits = tmp_path / "splits.manifest.json"
    splits.write_text(
        json.dumps({"source_id": "s", "split_text_sha256": {"heldout_x.txt": "0" * 64}}), encoding="utf-8"
    )
    ids = list(range(2048))
    man, _ = _fake_manifest_args(tmp_path, tmp_path / "work")
    man.llamacpp_tag, man.base_hf_repo, man.revision_verified = "b1", "r/m", False
    args = SimpleNamespace(manifest=tmp_path / "manifest.json", work_dir=tmp_path / "work", llama_dir=tmp_path,
                           model_dir=tmp_path, ngl=ngl, allow_partial=False, splits_dir=tmp_path,
                           heldout_key="heldout_x", sanity_out=tmp_path / "out" / "bf16_sanity_qwen3-0.6b")  # fmt: skip
    monkeypatch.setattr(tool, "SPLITS_MANIFEST", splits)
    monkeypatch.setattr(tool, "heldout_text", lambda *a: held)
    monkeypatch.setattr(tool, "load_manifest", lambda *a: man)
    monkeypatch.setattr(tool, "verify_artefacts", lambda *a: None)
    monkeypatch.setattr(tool, "hf_tokens", lambda d, t: (ids, [(i, i + 1) for i in ids]))
    monkeypatch.setattr(tool, "llama_token_ids", lambda *a: ids)
    monkeypatch.setattr(tool, "llama_exe", lambda d, n: "llama-perplexity")
    monkeypatch.setattr(tool, "run_tool", lambda *a: ("", ppl_text, 0.1))
    monkeypatch.setattr(tool, "rope_freq_base", lambda p: 1000000.0)
    monkeypatch.setattr(tool, "list_gpus", lambda: gpus)
    seen: list = []
    return args, seen


def test_bf16_sanity_writes_the_llama_half_before_transformers_and_uses_the_resolved_device(
    tool, tmp_path, monkeypatch
):
    args, seen = _sanity_env(tool, tmp_path, monkeypatch, ngl=0, gpus=[(0, "RTX 3060")])
    out = report_paths(args.sanity_out)[0]
    assert out.name == "bf16_sanity_qwen3-0.6b.json"

    def fake_hf(model_dir, ids, n_chunks, dtype, dev):
        written = json.loads(out.read_text(encoding="utf-8"))["results"]  # must already be on disk
        seen.append((dtype, dev, sorted(written["transformers"]), "llama_perplexity_bf16_gguf" in written))
        return {"ppl": 5.0, "scored_tokens": 1, "chunks": n_chunks, "device": dev, "dtype": dtype}

    monkeypatch.setattr(tool, "hf_ppl_guarded", fake_hf)
    assert tool.bf16_sanity(args) == 0
    assert seen == [("fp32", "cpu", [], True), ("bf16", "cpu", ["fp32"], True)], "--ngl 0 means CPU for HF too"


def test_bf16_sanity_keeps_the_llama_half_when_transformers_is_out_of_memory(tool, tmp_path, monkeypatch):
    args, _ = _sanity_env(tool, tmp_path, monkeypatch, ngl=99, gpus=[(0, "RTX 3060")])
    monkeypatch.setattr(tool, "hf_ppl_guarded", lambda *a: {"error": "out of memory"})
    assert tool.bf16_sanity(args) == 1
    res = json.loads(report_paths(args.sanity_out)[0].read_text(encoding="utf-8"))["results"]
    assert "llama_perplexity_bf16_gguf" in res and res["verdict_vs_hf_fp32"].startswith("NOT AVAILABLE")


def _intrinsic_env(tool, tmp_path, monkeypatch, model_id, prov, rev="rev", commit="c0"):
    """intrinsic() with the evaluation faked: one model entry carrying `prov`. Returns args."""
    from types import SimpleNamespace

    splits = tmp_path / "splits.manifest.json"
    splits.write_text(json.dumps({"source_id": "s", "split_text_sha256": {"h.txt": "0" * 64}}), encoding="utf-8")
    entry = {"model_id": model_id, "heldout_tokens_total": 1, "ppl_scored_tokens": 255, "ppl_chunks": 1,
             "kld_scored_tokens": 255, "kld_chunks": 1, "provenance": prov, "missing_note": "none",
             "heldout_file": "h.txt", "base_revision": rev, "llamacpp_commit": commit,
             "rows": [_row(False) | {"imatrix_id": "none", "quant": "BF16"}]}  # fmt: skip
    meta = {k: "x" for k in ("device", "soc", "os", "runtime", "runtime_version", "model", "model_revision", "quant",
                             "ctx", "threads", "prompt_length", "run_count", "date", "git_sha")}  # fmt: skip
    meta |= {"base_revision": rev, "llamacpp_commit": commit, "llamacpp_tag": "b1"}
    meta["measurement_kind"] = "desktop_proxy"
    monkeypatch.setattr(tool, "SPLITS_MANIFEST", splits)
    monkeypatch.setattr(tool, "heldout_text", lambda *a: tmp_path / "h.txt")
    monkeypatch.setattr(tool, "load_manifest", lambda *a: SimpleNamespace(model_id=model_id))
    monkeypatch.setattr(tool, "evaluate_model", lambda *a: entry)
    monkeypatch.setattr(tool, "metadata", lambda *a, **k: dict(meta))
    return SimpleNamespace(
        manifest=tmp_path / "m.json", splits_dir=tmp_path, heldout_key="h", allow_partial=False, model_dir=tmp_path,
        out=tmp_path / "out" / "ladder-qwen3-0.6b", allow_mixed_provenance=False,
    )  # fmt: skip


@pytest.mark.parametrize(("first", "second"), [("qwen3-0.6b", "qwen3-1.7b"), ("Ελλάδα-m", "Ellada-m")])
def test_intrinsic_refuses_to_mix_provenance_and_marks_it_when_allowed(tool, tmp_path, monkeypatch, first, second):
    args = _intrinsic_env(tool, tmp_path, monkeypatch, first, PROV)
    assert tool.intrinsic(args) == 0
    one = json.loads(report_paths(args.out)[0].read_text(encoding="utf-8"))
    assert one["metadata"]["git_sha"] == PROV["git_sha"]  # the rows' code version, not the tree at write time
    other = PROV | {"git_sha": "def5678", "compute_device": "NVIDIA GeForce RTX 3060"}
    args = _intrinsic_env(tool, tmp_path, monkeypatch, second, other)
    with pytest.raises(SystemExit, match="not produced by the same") as e:
        tool.intrinsic(args)
    assert first in str(e.value) and "def5678" in str(e.value)
    assert json.loads(report_paths(args.out)[0].read_text(encoding="utf-8")) == one, "nothing may be written"
    args.allow_mixed_provenance = True
    assert tool.intrinsic(args) == 0
    meta = json.loads(report_paths(args.out)[0].read_text(encoding="utf-8"))["metadata"]
    assert sorted(p.name for p in args.out.parent.iterdir()) == ["ladder-qwen3-0.6b.json", "ladder-qwen3-0.6b.md"]
    assert meta["git_sha"].startswith("mixed") and meta["device"].startswith("mixed")
    assert set(meta["provenance_per_model"]) == {first, second}


@pytest.mark.parametrize(("first", "second"), [("qwen3-0.6b", "qwen3-1.7b"), ("Ελλάδα-m", "Ellada-m")])
def test_per_model_revisions_are_never_taken_from_the_last_model(tool, tmp_path, monkeypatch, first, second):
    args = _intrinsic_env(tool, tmp_path, monkeypatch, first, PROV, rev="rev-A", commit="c0")
    assert tool.intrinsic(args) == 0
    one = json.loads(report_paths(args.out)[0].read_text(encoding="utf-8"))["metadata"]
    assert one["model_revision"] == one["base_revision"] == "rev-A", "one model keeps the plain value"
    args = _intrinsic_env(tool, tmp_path, monkeypatch, second, PROV, rev="rev-B", commit="c0")
    assert tool.intrinsic(args) == 0
    meta = json.loads(report_paths(args.out)[0].read_text(encoding="utf-8"))["metadata"]
    assert meta["model_revision"] == meta["base_revision"] == tool.MIXED
    assert meta["llamacpp_commit"] == "c0", "models that agree keep the plain value"
    args = _intrinsic_env(tool, tmp_path, monkeypatch, second, PROV, rev="rev-B", commit="c1")
    assert tool.intrinsic(args) == 0
    meta = json.loads(report_paths(args.out)[0].read_text(encoding="utf-8"))["metadata"]
    assert meta["llamacpp_commit"] == meta["runtime_version"] == tool.MIXED


def test_per_model_quant_and_prompt_length_go_mixed_only_when_they_differ(tool):
    row = {"quant": "Q8_0", "imatrix_id": "none"}
    a = {"base_revision": "r", "llamacpp_commit": "c", "heldout_file": "h.txt", "heldout_tokens_total": 1,
         "ppl_scored_tokens": 2, "kld_scored_tokens": 3, "rows": [row]}  # fmt: skip
    meta = {"base_revision": "r", "llamacpp_commit": "c", "quant": "Q8_0", "prompt_length": "p"}
    same = tool.per_model_meta({"a": a, "b": dict(a)}, meta)
    assert same["quant"] == "Q8_0" and same["prompt_length"] == tool._entry_note(a)
    b = a | {"ppl_scored_tokens": 9, "rows": [row | {"quant": "Q4_K_M", "imatrix_id": "greek"}]}
    out = tool.per_model_meta({"a": a, "b": b}, meta)
    assert out["quant"] == out["prompt_length"] == tool.MIXED


def test_imatrix_rows_are_marked_and_new_caveats_present(tool):
    models = {"m": {"rows": [_row(False), _row() | {"imatrix_id": "greek"}], "missing_note": "none"}}
    md = tool.table_md(models)
    assert md.count("[imatrix*]") == 2 and "leading windows" in md and "first windows" not in md
    text = " ".join(tool.CAVEATS + tool.SANITY_CAVEATS)
    for needle in ("upper bound", "p999", "stderr", "estimates", "8.7k"):
        assert needle in text
    assert "50x" not in text and "not yet evaluated" not in text


def test_old_results_file_without_provenance_counts_as_different(tool):
    models = {"a": {"provenance": PROV}, "b": {}}
    with pytest.raises(SystemExit, match="no provenance recorded"):
        tool.check_provenance(models, False)
    tool.check_provenance(models, True)
    tool.check_provenance({"a": {"provenance": PROV}, "b": {"provenance": dict(PROV)}}, False)


def _four_rung_manifest(tool, tmp_path):
    from edge_llm.compress.ladder import Manifest

    data = json.loads(_manifest_json(["m-BF16.gguf", "m-Q8_0.gguf"]))
    data["artefacts"] += [
        {"name": "m-Q4_K_M.gguf", "quant": "Q4_K_M", "sha256": "0" * 64, "size_bytes": 1, "commands": []},
        {"name": "m-Q4_K_M-imat-greek.gguf", "quant": "Q4_K_M", "imatrix_id": "greek", "sha256": "0" * 64,
         "size_bytes": 1, "commands": [], "imatrix_sha256": "a" * 64, "imatrix_source": "greek wikipedia"},
    ]  # fmt: skip
    return Manifest.model_validate(data)


def test_only_selects_rungs_by_label_and_keeps_the_bf16_reference(tool, tmp_path):
    man = _four_rung_manifest(tool, tmp_path)
    assert tool.select_artefacts(man, None) is man and tool.select_artefacts(man, []) is man
    both = tool.select_artefacts(man, ["Q8_0", "Q4_K_M+imat-greek"])
    assert [a.name for a in both.artefacts] == ["m-BF16.gguf", "m-Q8_0.gguf", "m-Q4_K_M-imat-greek.gguf"]
    plain = tool.select_artefacts(man, ["Q4_K_M"])  # the plain Q4_K_M is not the imatrix variant
    assert [a.name for a in plain.artefacts] == ["m-BF16.gguf", "m-Q4_K_M.gguf"]
    assert [a.name for a in tool.select_artefacts(man, ["BF16"]).artefacts] == ["m-BF16.gguf"]
    assert len(man.artefacts) == 4  # the original is not changed


def test_only_refuses_an_unknown_label(tool, tmp_path):
    man = _four_rung_manifest(tool, tmp_path)
    with pytest.raises(SystemExit, match=r"unknown rung.*Q2_K.*Q4_K_M\+imat-greek"):
        tool.select_artefacts(man, ["Q8_0", "Q2_K"])


def test_only_is_a_repeatable_cli_option(tool):
    src = (ROOT / "tools/ladder_eval.py").read_text(encoding="utf-8")
    assert '"--only"' in src and 'action="append"' in src.split('"--only"', 1)[1][:80]
