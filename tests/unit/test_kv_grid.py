"""compress/kv_grid.py and tools/kv_grid.py: plan, command lines, llama.cpp KV log parser, resume cache, tables.

Pure: fixture log text in the exact format of llama.cpp b13024 (src/llama-kv-cache.cpp, src/llama-context.cpp),
no GPU, model or network. Text cases run on Greek, English and Greeklish. Run: pytest tests/unit/test_kv_grid.py
"""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from edge_llm.compress import kv_grid as K
from edge_llm.compress import ppl as P

ROOT = Path(__file__).resolve().parents[2]
PPL_FIXTURE = ROOT / "tests/fixtures/ppl"
# Path with Greek characters (a Windows home folder) to prove the parser is not confused by non-ASCII log text.
GREEK_PATH = "D:\\Μοντέλα\\qwen3-0.6b-Q4_K_M.gguf"


def log_text(kv: str, mib_k: float, cells: int = 4096, layers: int = 28, fa: str = "enabled") -> str:
    total = mib_k * 2
    return "\n".join([
        f"0.00.512.001 I llama_model_loader: loaded {GREEK_PATH}",
        f"0.01.020.777 I llama_context: flash_attn            = {fa}",
        "0.01.030.001 I llama_kv_cache:      CUDA0 KV buffer size = " + f"{total:8.2f} MiB",
        f"0.01.030.002 I llama_kv_cache: size = {total:7.2f} MiB ({cells:6d} cells, {layers:3d} layers,  1/1 seqs), "
        f"K ({kv}): {mib_k:7.2f} MiB, V ({kv}): {mib_k:7.2f} MiB",
    ])  # fmt: skip


F16_LOG = log_text("f16", 224.0)
Q8_LOG = log_text("q8_0", 119.0)
SWA_LOG = "\n".join([
    "llama_kv_cache:      CUDA0 KV buffer size =    96.00 MiB",
    "llama_kv_cache: size =   96.00 MiB (  4096 cells,   4 layers,  1/1 seqs), "
    "K (q4_0):   27.00 MiB, V (q4_0):   27.00 MiB",
    "llama_kv_cache:      CUDA0 KV buffer size =    24.00 MiB",
    "llama_kv_cache: size =   24.00 MiB (  1024 cells,  20 layers,  1/1 seqs), "
    "K (q4_0):   12.00 MiB, V (q4_0):   12.00 MiB",
])  # fmt: skip


@pytest.fixture(scope="module")
def tool():
    spec = importlib.util.spec_from_file_location("kv_grid_tool_under_test", ROOT / "tools/kv_grid.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ log parser


def test_parse_kv_log_f16_and_q8():
    log = K.parse_kv_log(F16_LOG)
    assert log.buffer_mib == 448.0 and log.cells == 4096
    assert log.types == ({"f16"}, {"f16"}) and log.flash_attn == "enabled"
    q8 = K.parse_kv_log(Q8_LOG).as_dict()
    assert q8["buffer_mib"] == 238.0 and q8["k_types"] == ["q8_0"] and q8["k_mib"] == 119.0


def test_parse_kv_log_sums_sliding_window_caches():
    log = K.parse_kv_log(SWA_LOG)
    assert log.buffer_mib == 120.0 and len(log.caches) == 2 and log.cells == 4096
    assert log.flash_attn is None  # not logged: no claim made


def test_parse_kv_log_rejects_other_text():
    with pytest.raises(K.KvGridError, match="KV buffer"):
        K.parse_kv_log("Final estimate: PPL = 4.4453 +/- 0.24265")


def test_parse_kv_log_real_ppl_fixture_has_no_kv_lines():
    """The recorded perplexity log fixture carries no KV lines: the parser must refuse, never invent a size."""
    text = (PPL_FIXTURE / "perplexity_4chunks.err.txt").read_text(encoding="utf-8")
    with pytest.raises(K.KvGridError):
        K.parse_kv_log(text)


def test_verify_log_matches_accepts_the_requested_type():
    K.verify_log_matches(K.parse_kv_log(Q8_LOG), K.Cell("ppl", "m", "a", "q8_0", 4096))


def test_verify_log_catches_silently_ignored_flag():
    with pytest.raises(K.KvGridError, match="asked for K/V q4_0"):
        K.verify_log_matches(K.parse_kv_log(F16_LOG), K.Cell("ppl", "m", "a", "q4_0", 4096))


def test_verify_log_requires_flash_attention_enabled():
    log = K.parse_kv_log(log_text("q8_0", 119.0, fa="disabled"))
    with pytest.raises(K.KvGridError, match="flash attention"):
        K.verify_log_matches(log, K.Cell("ppl", "m", "a", "q8_0", 4096))


def test_verify_log_catches_inconsistent_buffer():
    bad = Q8_LOG.replace("238.00 MiB", "999.00 MiB", 1)
    with pytest.raises(K.KvGridError, match="disagrees"):
        K.verify_log_matches(K.parse_kv_log(bad), K.Cell("ppl", "m", "a", "q8_0", 4096))


def test_estimate_matches_the_measured_f16_buffer():
    # qwen3-0.6b geometry: 28 layers, 8 KV heads, head_dim 128, 4096 cells -> 448 MiB in f16 (the fixture above)
    assert K.kv_estimate_mib(28, 8, 128, 4096, "f16") == pytest.approx(448.0)
    assert K.kv_estimate_mib(28, 8, 128, 4096, "q8_0") == pytest.approx(448.0 * 8.5 / 16)
    assert K.ram_estimate_with_kv("a", 1_000_000_000, {"n_layers": 28, "n_kv_heads": 8, "head_dim": 128}, 4096,
                                  "q4_0") < K.ram_estimate_with_kv("a", 1_000_000_000,
                                  {"n_layers": 28, "n_kv_heads": 8, "head_dim": 128}, 4096, "f16")  # fmt: skip


# ------------------------------------------------------------------ plan and commands


def test_plan_cells_counts_and_task_ctx():
    cells = K.plan_cells("qwen3-0.6b", ["a.gguf", "b.gguf"], ["f16", "q8_0", "q4_0"], [512, 2048, 4096])
    assert sum(c.kind == "ppl" for c in cells) == 18
    task = [c for c in cells if c.kind == "task"]
    assert len(task) == 6 and {c.ctx for c in task} == {4096}
    assert all(c.flash_attn for c in cells)
    assert len({c.cell_id for c in cells}) == len(cells)


def test_plan_cells_without_task():
    assert not [c for c in K.plan_cells("m", ["a"], ["f16"], [512], task=False) if c.kind == "task"]


def test_plan_rejects_duplicates_and_unknown_types():
    with pytest.raises(K.KvGridError, match="duplicate"):
        K.plan_cells("m", ["a", "a"], ["f16"], [512])
    with pytest.raises(K.KvGridError, match="unsupported KV type"):
        K.plan_cells("m", ["a"], ["q5_1"], [512])


def test_flash_attention_off_is_refused_for_every_type():
    for kv in ("f16", "q8_0", "q4_0"):
        with pytest.raises(K.KvGridError):
            K.validate_cell(K.Cell("ppl", "m", "a", kv, 512, flash_attn=False))


def test_chunks_cover_the_same_text_at_every_ctx():
    assert [K.chunks_for_ctx(76800, c) for c in (512, 2048, 4096)] == [150, 37, 18]
    assert K.chunks_for_ctx(100, 4096) == 1
    with pytest.raises(K.KvGridError):
        K.chunks_for_ctx(0, 512)


def test_perplexity_cmd_has_flash_attention_kv_types_device_and_chunks():
    cell = K.Cell("ppl", "m", "a", "q4_0", 2048)
    cmd = K.perplexity_cmd("pp", Path("m.gguf"), Path("t.txt"), cell, 99, "CUDA0", 37)
    assert cmd[cmd.index("-fa") + 1] == "on"
    assert cmd[cmd.index("-ctk") + 1] == cmd[cmd.index("-ctv") + 1] == "q4_0"
    assert cmd[cmd.index("-c") + 1] == "2048" and cmd[cmd.index("--chunks") + 1] == "37"
    assert cmd[cmd.index("--device") + 1] == "CUDA0"
    assert cmd[cmd.index("-lv") + 1] == "4"
    cpu = K.perplexity_cmd("pp", Path("m.gguf"), Path("t.txt"), cell, 0, None, 37)
    assert cpu[cpu.index("--device") + 1] == "none"


def test_server_extra_args():
    # verbosity 4: b13024 prints the KV buffer lines (which the report parses) only from that level up
    assert K.server_extra_args(K.Cell("task", "m", "a", "q8_0", 4096)) == [
        "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-lv", "4",
    ]  # fmt: skip


# ------------------------------------------------------------------ resume cache


def prov(**kw):
    return {"code_version": "abc1234", "perplexity_sha256": "p", "device": "GPU X", "ngl": 99,
            "llamacpp_commit": "c"} | kw  # fmt: skip


def test_cell_key_depends_on_every_input():
    cell = K.Cell("ppl", "m", "a", "q8_0", 2048)
    base = K.cell_key(cell, "sha", prov(), {"chunks": 37})
    assert base == K.cell_key(cell, "sha", prov(), {"chunks": 37})
    assert base != K.cell_key(K.Cell("ppl", "m", "a", "q8_0", 4096), "sha", prov(), {"chunks": 37})
    assert base != K.cell_key(K.Cell("ppl", "m", "a", "q4_0", 2048), "sha", prov(), {"chunks": 37})
    assert base != K.cell_key(cell, "other", prov(), {"chunks": 37})
    assert base != K.cell_key(cell, "sha", prov(code_version="abc1234-dirty"), {"chunks": 37})
    assert base != K.cell_key(cell, "sha", prov(device="GPU Y"), {"chunks": 37})
    assert base != K.cell_key(cell, "sha", prov(perplexity_sha256="q"), {"chunks": 37})
    assert base != K.cell_key(cell, "sha", prov(llamacpp_commit="d"), {"chunks": 37})
    assert base != K.cell_key(cell, "sha", prov(), {"chunks": 18})


def test_cache_roundtrip_atomic_and_stale_key(tmp_path):
    path = tmp_path / "sub" / "kv_grid_results.json"
    cache = K.load_cache(path)
    assert cache["entries"] == {}
    K.record_value(path, cache, "cell1", "k1", {"x": 1})
    assert not list(path.parent.glob("*.tmp"))
    again = K.load_cache(path)
    assert K.cached_value(again, "cell1", "k1") == {"x": 1}
    assert K.cached_value(again, "cell1", "other-key") is None
    assert K.cached_value(again, "missing", "k1") is None


def test_cache_ignores_unreadable_old_version_and_malformed_entries(tmp_path):
    path = tmp_path / "r.json"
    path.write_text("{not json", encoding="utf-8")
    assert K.load_cache(path)["entries"] == {}
    path.write_text(json.dumps({"version": 0, "ppl_fields": K.ppl_fields(), "entries": {"a": {"key": "k"}}}),
                    encoding="utf-8")  # fmt: skip
    assert K.load_cache(path)["entries"] == {}
    good = {"version": K.CACHE_VERSION, "ppl_fields": K.ppl_fields(),
            "entries": {"ok": {"key": "k", "value": {}}, "bad": 5, "nokey": {"value": {}}}}  # fmt: skip
    path.write_text(json.dumps(good), encoding="utf-8")
    assert set(K.load_cache(path)["entries"]) == {"ok"}


def test_ppl_from_record_roundtrip_and_malformed():
    out = (PPL_FIXTURE / "perplexity_4chunks.out.txt").read_text(encoding="utf-8")
    err = (PPL_FIXTURE / "perplexity_4chunks.err.txt").read_text(encoding="utf-8")
    run = P.parse_perplexity(err + "\n" + out)
    from dataclasses import asdict

    again = K.ppl_from_record({"ppl_run": asdict(run)})
    assert again == run
    assert K.ppl_from_record(None) is None
    assert K.ppl_from_record({"ppl_run": {"ppl": "x"}}) is None
    assert K.ppl_from_record({"ppl_run": asdict(run) | {"n_chunks": 0}}) is None


def test_code_version_unknown_without_git(tmp_path):
    assert K.code_version(tmp_path) == "unknown"


# ------------------------------------------------------------------ tables


def _ppl_row(kv: str, ppl: float) -> dict:
    return {"model_id": "m", "artefact": "a", "kv_type": kv, "ctx": 512, "ppl": ppl, "ppl_stderr": 0.1,
            "scored_tokens": 100, "kv": {"buffer_mib": 12.0, "cells": 2048}, "kv_estimate_mib": 12.0,
            "ram_estimate_gb": 1.0, "flash_attn": "on"}  # fmt: skip


def test_ppl_table_has_delta_against_f16_and_flash_column():
    md = K.ppl_table_md([_ppl_row("f16", 10.0), _ppl_row("q4_0", 10.5)])
    assert "+5.00%" in md and "| on |" in md and "| f16 |" in md


def test_caveats_label_desktop_only_and_llamadart_unknown():
    text = " ".join(K.grid_caveats())
    assert "llamadart KV-type support unknown" in text and "flash attention" in text.lower()


def test_task_table_marks_reference_and_floor():
    row = {"model_id": "m", "artefact": "a", "kv_type": "f16", "n_jobs": 100,
           "summary": {"answerable": {"false_refusal": 0.1, "key_fact_coverage": 0.5, "greek_ratio": 0.95}},
           "floor": {"passed": True}, "contrast_vs_f16": {}, "kv": {"buffer_mib": 448.0},
           "flash_attn": "on"}  # fmt: skip
    md = K.task_table_md([row])
    assert "reference" in md and "pass" in md


# ------------------------------------------------------------------ driver


def test_pick_artefact(tool):
    arts = [SimpleNamespace(name="q8", quant="Q8_0", imatrix_id="none"),
            SimpleNamespace(name="q4i", quant="Q4_K_M", imatrix_id="greek")]  # fmt: skip
    man = SimpleNamespace(model_id="m", artefacts=arts)
    assert tool.pick_artefact(man, "Q8_0").name == "q8"
    assert tool.pick_artefact(man, "Q4_K_M+imat-greek").name == "q4i"
    with pytest.raises(SystemExit, match="no artefact"):
        tool.pick_artefact(man, "Q4_K_M")


@pytest.mark.parametrize(
    "prompt",
    ["Πότε ραντίζω την ελιά για τον δάκο;", "When do I spray olive trees against the olive fly?",
     "Pote rantizo tin elia gia ton dako?"],
)  # fmt: skip
def test_text_generator_adapts_backend_and_counts_limit_hits(tool, prompt):
    seen = []

    class Backend:
        def generate(self, p):
            seen.append(p)
            return SimpleNamespace(text="απάντηση " + p[:4], hit_limit=len(seen) == 2)

    gen = tool._TextGenerator(Backend())
    assert gen.generate(prompt).startswith("απάντηση")
    gen.generate(prompt)
    assert seen == [prompt, prompt] and gen.hit_limit == 1


def test_work_dir_outside_runs_is_refused(tool, tmp_path):
    with pytest.raises(SystemExit, match="under runs/"):
        tool.main(["plan", "--work-dir", str(tmp_path)])


def test_run_needs_llama_dir(tool):
    with pytest.raises(SystemExit, match="--llama-dir"):
        tool.main(["run"])


def test_parser_defaults_come_from_the_plan(tool):
    args = tool.build_parser().parse_args(["plan"])
    assert args.token_budget == 76800 and args.ngl == 99 and args.device is None
    assert tool.DEFAULT_CONFIGS == ("Q8_0", "Q4_K_M+imat-greek")
