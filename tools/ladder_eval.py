"""Intrinsic eval of the quantisation ladder (phase C3) and the BF16 sanity gate.

    python tools/ladder_eval.py --intrinsic --manifest runs/quant/manifest.json \
        --llama-dir runs/llama.cpp/b13024-cuda/bin [--ngl 99] [--kld-tokens 20000]
    python tools/ladder_eval.py --bf16-sanity --manifest runs/quant/manifest.json --llama-dir ...

--intrinsic: for every GGUF of the manifest, `llama-perplexity` at ctx 512 on the LEADING slice of the held-out
text (--ppl-chunks windows, default 150 of about 429; not a random sample), and KLD against the BF16 GGUF of the SAME
model: the BF16 logits of a capped number of scored tokens are saved first (`--kl-divergence-base`, about 0.3 MB per
scored token, deleted afterwards, also when the run fails), then `--kl-divergence` per artefact.
Writes results/compression/ladder_intrinsic.{json,md}; a re-run with a manifest of another model adds that model, a
re-run with the same model replaces its entry. Token counts are the real ones of llama-perplexity (chunks x 255); the
character counts behind bits-per-char come from the Hugging Face tokenizer.json offsets of the scored tokens, and the
tool checks that llama.cpp tokenises the held-out text to the same ids as that tokenizer.

--bf16-sanity: llama-perplexity of the BF16 GGUF versus transformers perplexity of the SAME text slice, the same
512-token non-overlapping windows, no BOS, the second half of each window scored. Writes bf16_sanity.{json,md}.

Run order: `--intrinsic` runs first and its results are on disk before the memory-hungry `--bf16-sanity` step starts;
within the sanity step the llama.cpp half is written before the transformers half, so an out-of-memory error there
cannot lose it.

Resume cache: every parsed result is saved at once to `<work-dir>/ladder_results_<model>.json`; a re-run skips what
is recorded. A record is reused only when its key matches: artefact and BF16-reference SHA-256, manifest model,
llama.cpp commit and base revision, held-out text hash, --ngl / --ppl-chunks / --kld-tokens, the perplexity result
schema, and the PROVENANCE of the run (tool CACHE_VERSION, git sha of the code with a `-dirty` flag, SHA-256 of the
llama-perplexity binary, compute device). A clean-commit re-run therefore never reuses a dirty-run record, and
nothing computed on another PC or build is mixed in. Every KLD record carries the SHA-256 of the BF16 logits file it
was computed against; if the logits have to be regenerated, KLD records of another base are recomputed, never mixed.
A malformed or old-schema record is recomputed, not fatal.
The results file stores the provenance of every model; `--intrinsic` refuses to merge models whose provenance
differs (re-run the other model, or pass --allow-mixed-provenance, which marks git_sha/device as mixed).

--allow-partial: evaluate only the manifest artefacts present on disk; the table then names the missing ladder rungs
(`missing_note`). Without it a listed-but-missing artefact is an error.

--only <label> (repeat): evaluate only the named rungs, e.g. `--only Q8_0 --only Q4_K_M+imat-greek` (the label is
the quant, plus `+imat-<id>` for an imatrix variant). The BF16 reference is always kept because KLD needs it. An unknown
label is an error. Used for the SFT forgetting check: `--out results/adaptation/sft_forgetting --work-dir runs/ppl-sft`.
The `missing_note` of a filtered run lists the rungs that `--only` left out.

Everything runs a subprocess with a timeout; output stays under runs/ (git-ignored) except the results files.
The held-out text is `<splits-dir>/<key>.txt` and must match the SHA-256 in the splits manifest.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

PPL_TIMEOUT_S = 3600.0
TOKENIZE_TIMEOUT_S = 600.0
CTX = 512
SCORED_PER_CHUNK = CTX - 1 - CTX // 2
HELDOUT_KEY = "heldout_wikipedia_shard2"
SPLITS_MANIFEST = ROOT / "data/eval/corpora/greek_wikipedia_splits.manifest.json"
OUT_BASE = ROOT / "results/compression/ladder_intrinsic"
SANITY_BASE = ROOT / "results/compression/bf16_sanity"
SANITY_CHARS = 20000
SANITY_TOLERANCE = 0.01
CAVEATS = [
    "The held-out set is ONE Wikipedia shard (no agri held-out set exists). Absolute perplexity may be inflated "
    "because Qwen3 probably saw Wikipedia in pretraining (probable, unmeasured); the same-distribution overlap "
    "between held-out and imatrix calibration text matters for imatrix rows: imat-greek rows (marked [imatrix*]) "
    "were calibrated on Greek Wikipedia, the same distribution as the held-out shard, so their gain is an upper "
    "bound and is not evidence of domain gain; do not quote imatrix gains as quality.",
    "Perplexity and KLD are comparable only within one model (tokenizers differ); "
    "bits-per-char is the cross-model number.",
    "Scored tokens are real llama-perplexity counts: the second half of each non-overlapping 512-token window "
    "(255 targets per chunk), not the 2.5 chars/token proxy of the corpus manifest.",
    "KLD is against the BF16 GGUF logits of the same model on a capped number of tokens; "
    "BF16 itself is the reference (KLD 0 by definition).",
    "Single run per artefact. The +/- values are an iid-token standard error from llama-perplexity, not a confidence "
    "interval and not paired; for deltas rely on the KLD columns (a Q8_0 vs BF16 perplexity difference of +0.1% is "
    "inside noise).",
    "KLD tail columns (p99, p999, max) rest on very few tokens of one leading slice (p99 about 200 tokens, p999 "
    "about 20, max 1) and are noise; quote only kld_mean, top-p agreement and PPL deltas.",
    "PPL differences between Q8_0/Q6_K and BF16 that are below the stderr (including slightly negative ones) are "
    "noise and must not be read as 'quantised is better'.",
    "The RAM columns are estimates (weights + KV cache + a fixed 0.5 GB), not measurements.",
]
SANITY_CAVEATS = [
    CAVEATS[0],
    "Scope: 34 windows of one 20k-character slice, perplexity-level agreement only, no per-token check; it says "
    "nothing directly about the quantised paths. The 1% threshold is conventional. The gate scores about 8.7k "
    "tokens (PPL stderr about 2%), so it cannot detect small real errors: it checks implementation agreement "
    "only. Not a quality result.",
]
MIXED = "mixed: see results.models"


def scope_caveats(models: dict, extra: list[str] | None = None) -> list[str]:
    """Sample scope per model, why the KLD-window perplexity differs, and what is not in the table."""
    out = []
    for mid, m in models.items():
        out.append(
            f"{mid} - PPL: first {m['ppl_chunks']} windows ({m['ppl_scored_tokens']:,} scored tokens, the leading "
            f"slice of the held-out file, not a random sample); KLD/top-p/p99: first {m['kld_chunks']} windows "
            f"({m['kld_scored_tokens']:,} tokens). ppl_on_kld_tokens differs from the table PPL because it is the "
            "perplexity on the KLD windows only (fewer, different tokens); compare it only with "
            "ppl_base_on_kld_tokens (BF16 on the same windows)."
        )
        if all(r["imatrix_id"] == "none" for r in m["rows"]):
            out.append(f"{mid}: no imatrix row is in this table. Not in this table: {m['missing_note']}.")
    return out + (extra or [])


def run_tool(cmd: list[str], timeout_s: float, log_dir: Path, tag: str) -> tuple[str, str, float]:
    """Run `cmd` with a timeout; save and return (stdout, stderr, seconds). SystemExit on a non-zero exit."""
    log_dir.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    try:
        p = subprocess.run(cmd, capture_output=True, timeout=timeout_s, stdin=subprocess.DEVNULL, check=False)  # noqa: S603
    except subprocess.TimeoutExpired as e:  # keep whatever the tool printed before it was killed
        for suffix, data in (("out", e.stdout), ("err", e.stderr)):
            text = data.decode("utf-8", "replace") if isinstance(data, bytes) else (data or "")
            (log_dir / f"{tag}.{suffix}.log").write_text(text, encoding="utf-8")
        raise SystemExit(
            f"{tag}: timeout after {timeout_s:.0f}s: {Path(cmd[0]).name} (partial logs in {log_dir})"
        ) from None
    out, err = p.stdout.decode("utf-8", "replace"), p.stderr.decode("utf-8", "replace")
    (log_dir / f"{tag}.out.log").write_text(out, encoding="utf-8")
    (log_dir / f"{tag}.err.log").write_text(err, encoding="utf-8")
    if p.returncode != 0:
        raise SystemExit(f"{tag}: {Path(cmd[0]).name} exited {p.returncode}: {err.strip()[-300:]}")
    return out, err, time.monotonic() - start


def llama_exe(llama_dir: Path, name: str) -> str:
    from edge_llm.compress.llamacpp_tools import ToolError, find_tool

    try:
        return str(find_tool(llama_dir, name))
    except ToolError as e:
        raise SystemExit(str(e)) from e


def perplexity_cmd(
    exe: str, model: Path, text: Path, ngl: int, chunks: int | None = None, base: Path | None = None, kld: bool = False
) -> list[str]:
    """llama-perplexity command: plain, saving base logits (`base`), or KLD against them (`base` + `kld`)."""
    cmd = [exe, "-m", str(model), "-f", str(text), "-c", str(CTX), "-ngl", str(ngl)]
    if chunks is not None:
        cmd += ["--chunks", str(chunks)]
    if base is not None:
        cmd += ["--kl-divergence-base", str(base)]
    return cmd + (["--kl-divergence"] if kld else [])


def heldout_text(splits_dir: Path, key: str, split_manifest: dict) -> Path:
    """`<splits_dir>/<key>.txt`, verified against the SHA-256 in the splits manifest (a renamed copy is refused)."""
    from edge_llm.compress.ladder import sha256_file

    expected = split_manifest["split_text_sha256"].get(f"{key}.txt")
    path = splits_dir / f"{key}.txt"
    if expected is None:
        raise SystemExit(f"{key}.txt is not in the split manifest: {sorted(split_manifest['split_text_sha256'])}")
    if not path.is_file():
        raise SystemExit(
            f"held-out text {path} not found (data/corpora is git-ignored: fetch it with tools/fetch_greek_text.py)"
        )
    if sha256_file(path) != expected:
        raise SystemExit(f"{path.name} does not match the SHA-256 of {key}.txt in the split manifest")
    return path


def hf_tokens(model_dir: Path, text: str) -> tuple[list[int], list[tuple[int, int]]]:
    """Ids and character offsets of `text` with the model's tokenizer.json, no special tokens added."""
    from tokenizers import Tokenizer

    enc = Tokenizer.from_file(str(model_dir / "tokenizer.json")).encode(text, add_special_tokens=False)
    return list(enc.ids), [tuple(o) for o in enc.offsets]


def llama_token_ids(llama_dir: Path, gguf: Path, text_file: Path, log_dir: Path) -> list[int]:
    """Token ids llama.cpp makes of the file (specials not parsed, as llama-perplexity does)."""
    cmd = [llama_exe(llama_dir, "llama-tokenize"), "-m", str(gguf), "-f", str(text_file), "--ids", "--no-parse-special",
           "--log-disable"]  # fmt: skip
    out, _, _ = run_tool(cmd, TOKENIZE_TIMEOUT_S, log_dir, "tokenize")
    lines = [ln for ln in out.splitlines() if ln.startswith("[")]
    if not lines:
        raise SystemExit("llama-tokenize printed no id list")
    return list(ast.literal_eval(lines[-1]))


def rope_freq_base(gguf_path: Path) -> float | None:
    """`qwen3.rope.freq_base` (any `<arch>.rope.freq_base`) read from the GGUF header; None when absent."""
    import gguf

    fields = gguf.GGUFReader(str(gguf_path)).fields
    key = next((k for k in fields if k.endswith(".rope.freq_base")), None)
    return None if key is None else float(fields[key].parts[fields[key].data[0]][0])


def vocab_size(model_dir: Path) -> int:
    """`vocab_size` of the model's config.json (the logits file holds one 2-byte value per vocab entry and token)."""
    return int(json.loads((model_dir / "config.json").read_text(encoding="utf-8"))["vocab_size"])


def check_logits_disk(work: Path, kld_chunks: int, vocab: int, margin_gb: float) -> int:
    """Expected size of the saved BF16 logits (chunks x 255 x vocab x 2 bytes); SystemExit when free space is less
    than that plus `margin_gb`. Returns the expected bytes."""
    expected = kld_chunks * SCORED_PER_CHUNK * vocab * 2
    free = shutil.disk_usage(work).free
    if free < expected + margin_gb * 1e9:
        raise SystemExit(f"BF16 logits need about {expected / 1e9:.1f} GB (+ {margin_gb} GB margin), only "
                         f"{free / 1e9:.1f} GB free on the disk of {work}: not writing them")  # fmt: skip
    return expected


def kv_geometry(model_dir: Path) -> dict[str, int]:
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    heads = cfg["num_attention_heads"]
    return {"n_layers": cfg["num_hidden_layers"], "n_kv_heads": cfg["num_key_value_heads"],
            "head_dim": cfg.get("head_dim", cfg["hidden_size"] // heads)}  # fmt: skip


def load_manifest(path: Path, allow_partial: bool = False):
    """The manifest; an artefact listed but missing on disk is an error unless `allow_partial` (then it is skipped
    with a printed line and the table names the gap)."""
    from edge_llm.compress.ladder import Manifest

    man = Manifest.model_validate_json(path.read_text(encoding="utf-8"))
    present = [a for a in man.artefacts if (path.parent / a.name).is_file()]
    absent = [a.name for a in man.artefacts if a not in present]
    if absent and not allow_partial:
        raise SystemExit(f"listed in the manifest but not on disk in {path.parent}: {', '.join(absent)}. Restore the "
                         "files, or pass --allow-partial to evaluate only the artefacts present")  # fmt: skip
    for name in absent:
        print(f"skipping {name}: listed in the manifest but not on disk (--allow-partial)")
    return man.model_copy(update={"artefacts": present})


def select_artefacts(man, only: list[str] | None):
    """The manifest restricted to the rungs named by `--only` (labels as `_quant_label`); the BF16 reference stays
    (KLD needs it). An unknown label is an error naming the available ones. No `only` = the manifest unchanged."""
    if not only:
        return man
    labels = {_quant_label(a) for a in man.artefacts}
    unknown = sorted(set(only) - labels)
    if unknown:
        raise SystemExit(f"--only: unknown rung(s) {unknown}; the manifest has {sorted(labels)}")
    keep = [a for a in man.artefacts if a.quant == "BF16" or _quant_label(a) in set(only)]
    return man.model_copy(update={"artefacts": keep})


def list_gpus() -> list[tuple[int, str]]:
    """(index, name) of the GPUs nvidia-smi reports; empty when there is no NVIDIA driver or no GPU."""
    try:
        p = subprocess.run(["nvidia-smi", "--query-gpu=index,name", "--format=csv,noheader"], capture_output=True,  # noqa: S607
                           text=True, timeout=20, check=False)  # fmt: skip
    except (OSError, subprocess.SubprocessError):
        return []
    gpus = []
    for line in p.stdout.splitlines() if p.returncode == 0 else []:
        idx, _, name = line.partition(",")
        if idx.strip().isdigit():
            gpus.append((int(idx), name.strip()))
    return gpus


def resolve_device(args: argparse.Namespace, gpus: list[tuple[int, str]]) -> str:
    """ "cuda" or "cpu": the one place that decides where compute runs (validate_device and the transformers half
    of the sanity check both use it). GPU only when layers are offloaded (`--ngl > 0`) and nvidia-smi lists one."""
    return "cuda" if args.ngl > 0 and gpus else "cpu"


def validate_device(args: argparse.Namespace, gpus: list[tuple[int, str]]) -> None:
    """Fail early with an actionable message. CPU (`--ngl 0`, or a CPU llama.cpp build) always works; a GPU is
    needed only when layers are offloaded (`--ngl > 0`) with a CUDA build.
    The tool is not GPU-only. The default device is used (single-GPU hosts).

    Limit: "CUDA build" is a heuristic on the directory name (`*cuda*`). A CUDA build in a directory without that
    word, with no GPU, is not caught here and fails later inside llama-perplexity; a CPU build in a `*cuda*`
    directory is refused when nvidia-smi lists no GPU although it would have run."""
    if args.ngl > 0 and "cuda" in str(args.llama_dir).lower() and resolve_device(args, gpus) == "cpu":
        raise SystemExit(f"--ngl {args.ngl} needs a GPU but nvidia-smi reports none: check the NVIDIA driver, or run "
                         "with --ngl 0 (CPU compute, slow) or a CPU llama.cpp build")  # fmt: skip
    if args.ngl < 0:
        raise SystemExit(f"--ngl must be >= 0, got {args.ngl}")


def verify_artefacts(man, directory: Path) -> None:
    """Size and SHA-256 of every artefact must equal the manifest (evaluating another file would be a wrong result)."""
    from edge_llm.compress.ladder import sha256_file

    for a in man.artefacts:
        p = directory / a.name
        if p.stat().st_size != a.size_bytes or sha256_file(p) != a.sha256:
            raise SystemExit(f"{a.name} differs from the manifest (size or SHA-256): refusing to evaluate")


def reference_artefact(man):
    ref = [a for a in man.artefacts if a.quant == "BF16"]
    if len(ref) != 1:
        raise SystemExit("the manifest needs exactly one BF16 artefact: it is the KLD reference")
    return ref[0]


def hf_ppl(
    model_dir: Path, ids: list[int], n_chunks: int, dtype: str, dev: str = "cpu"
) -> dict[str, float | int | str]:
    """Perplexity of `ids` with transformers, llama.cpp's windows: non-overlapping 512 tokens, no BOS, each window
    run alone, targets = window positions 257..511 (predicted by logits 256..510). `dev` comes from resolve_device
    (`--ngl 0` means CPU here too)."""
    import torch
    from transformers import AutoModelForCausalLM

    if dev == "cuda" and not torch.cuda.is_available():
        raise SystemExit("transformers half of the sanity check needs CUDA (--ngl > 0 and a GPU were found) but this "
                         "torch build has no CUDA: install a CUDA torch, or run with --ngl 0 (CPU)")  # fmt: skip
    torch_dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[dtype]
    model = AutoModelForCausalLM.from_pretrained(str(model_dir), torch_dtype=torch_dtype, local_files_only=True)
    nll, count = 0.0, 0
    try:
        model = model.to(dev).eval()
        with torch.no_grad():
            for c in range(n_chunks):
                window = torch.tensor([ids[c * CTX : (c + 1) * CTX]], device=dev)
                logits = model(window).logits[0].float()
                logp = torch.log_softmax(logits[CTX // 2 : CTX - 1], dim=-1)
                target = window[0, CTX // 2 + 1 :]
                nll -= logp.gather(1, target[:, None]).sum().item()
                count += int(target.numel())
    finally:  # free the GPU also after an out-of-memory error, so the next dtype can still run
        del model
        if dev == "cuda":
            torch.cuda.empty_cache()
    return {"ppl": math.exp(nll / count), "scored_tokens": count, "chunks": n_chunks, "device": dev, "dtype": dtype}


OOM_MARKERS = (
    "out of memory",
    "not enough memory",
)  # CUDA / torch CPU allocator ("DefaultCPUAllocator: not enough memory")


def hf_ppl_guarded(
    model_dir: Path, ids: list[int], n_chunks: int, dtype: str, dev: str = "cpu"
) -> dict[str, float | int | str]:
    """hf_ppl, but an out-of-memory error (GPU or CPU) becomes {"error": <message>} instead of losing the run
    (torch's OutOfMemoryError is a RuntimeError; any other RuntimeError is re-raised)."""
    try:
        return hf_ppl(model_dir, ids, n_chunks, dtype, dev)
    except (RuntimeError, MemoryError) as e:
        if isinstance(e, RuntimeError) and not any(m in str(e).lower() for m in OOM_MARKERS):
            raise
        return {"error": f"out of memory loading or running transformers {dtype} (device memory too small for this "
                         f"model in {dtype}; llama.cpp results are unaffected): {str(e).strip()[:200]}"}  # fmt: skip


def compute_note(args: argparse.Namespace, both: bool = False) -> str:
    """Where llama-perplexity actually computed: -ngl 0 is CPU compute even with a CUDA build binary."""
    if both:
        return f"GPU {gpu_name()} (-ngl {args.ngl}) and CPU (-ngl 0): both were run"
    return f"GPU {gpu_name()} (-ngl {args.ngl})" if args.ngl > 0 else "CPU compute (-ngl 0)"


def metadata(man, kind_note: str, model_dir: Path, args: argparse.Namespace, split_manifest: dict, text: Path,
             both_devices: bool = False) -> dict:  # fmt: skip
    from edge_llm.common.env import git_sha, hardware_info, today_iso
    from edge_llm.compress.ladder import sha256_file

    hw = hardware_info()
    build = f"{'CUDA' if 'cuda' in str(args.llama_dir).lower() else 'CPU'} build {args.llama_dir.parent.name}"
    return {
        "device": f"{hw['device']}; computed on {compute_note(args, both_devices)}", "soc": hw["soc"],
        "os": hw["os"], "ram_gb": hw["ram_gb"],
        "runtime": f"llama.cpp llama-perplexity ({build} binary; {compute_note(args, both_devices)})",
        "runtime_version": f"{man.llamacpp_tag} commit {man.llamacpp_commit}; python {platform.python_version()}",
        "model": man.base_hf_repo, "model_revision": man.base_revision,
        "quant": ", ".join(_quant_label(a) for a in man.artefacts),
        "ctx": CTX, "threads": hw["cpu_count_logical"], "prompt_length": kind_note, "run_count": 1,
        "date": today_iso(), "git_sha": git_sha(), "measurement_kind": "desktop_proxy",
        "llamacpp_commit": man.llamacpp_commit, "llamacpp_tag": man.llamacpp_tag, "base_revision": man.base_revision,
        "split_id": split_manifest["source_id"], "split_manifest": SPLITS_MANIFEST.name,
        "split_manifest_sha256": sha256_file(SPLITS_MANIFEST), "heldout_file": text.name,
        "heldout_sha256": split_manifest["split_text_sha256"][text.name],
        "manifest_revision_verified": man.revision_verified, "licence_status": "unverified",
    }  # fmt: skip


def _quant_label(a) -> str:
    return a.quant if a.imatrix_id == "none" else f"{a.quant}+imat-{a.imatrix_id}"


def gpu_name() -> str:
    try:
        p = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,  # noqa: S607
                           text=True, timeout=20, check=False)  # fmt: skip
        return p.stdout.strip().splitlines()[0] if p.returncode == 0 and p.stdout.strip() else "none detected"
    except (OSError, subprocess.SubprocessError):
        return "none detected"


def kld_row(kld) -> dict[str, float | int]:
    return {
        "kld_mean": kld.kld_mean, "kld_mean_stderr": kld.kld_mean_stderr, "kld_p99": kld.kld_p99,
        "kld_p999": kld.kld_percentiles["99.9"], "kld_median": kld.kld_median, "kld_max": kld.kld_max,
        "same_top_p_pct": kld.same_top_p_pct, "same_top_p_stderr_pct": kld.same_top_p_stderr_pct,
        "rms_dp_pct": kld.dp_rms_pct, "mean_dp_pct": kld.dp_mean_pct, "ppl_on_kld_tokens": kld.ppl_q,
        "ppl_base_on_kld_tokens": kld.ppl_base, "kld_scored_tokens": kld.scored_tokens, "kld_chunks": kld.n_chunks,
    }  # fmt: skip


def table_md(models: dict) -> str:
    """One table per model; rungs missing from the manifest are named under it."""
    lines = []
    for mid, m in models.items():
        lines += [f"## {mid}", "", f"Artefacts evaluated: {', '.join(r['name'] for r in m['rows'])}. "
                  f"Not evaluated (not in the manifest at run time): {m['missing_note']}", "",
                  "| artefact | size MB | PPL (leading windows, see ppl_chunks) | bits/char | KLD mean | KLD p99 | "
                  "same top-p % | "
                  "RAM est GB ctx2k | ctx4k |", "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
        lines += [_table_row(r) for r in m["rows"]] + [""]
        if any(r.get("imatrix_id", "none") != "none" for r in m["rows"]):
            lines += [
                "[imatrix*] calibrated on the same distribution as the held-out text: an upper bound, not "
                "evidence of domain gain.",
                "",
            ]
    return "\n".join(lines)


def _table_row(r: dict) -> str:
    ref = "kld_mean" not in r
    kld, p99, top = ("reference", "-", "-") if ref else (f"{r['kld_mean']:.4f}", f"{r['kld_p99']:.4f}",
                                                         f"{r['same_top_p_pct']:.2f}")  # fmt: skip
    mark = "" if r.get("imatrix_id", "none") == "none" else " [imatrix*]"
    return (
        f"| {r['name']}{mark} | {r['size_bytes'] / 1e6:.0f} | {r['ppl']:.4f} +/- {r['ppl_stderr']:.4f} | "
        f"{r['bits_per_char']:.4f} | {kld} | {p99} | {top} | {r['ram_gb_ctx2k']:.2f} | {r['ram_gb_ctx4k']:.2f} |"
    )


def write_with_table(base: Path, results: dict, meta: dict, caveats: list[str], table: str) -> None:
    from edge_llm.common.report import write_results
    from edge_llm.compress.toolchain import redact_record

    results, meta = redact_record(results, ROOT), redact_record(meta, ROOT)  # repo root, home dir, hostname
    js, md = write_results(base, results, meta, caveats)
    text = md.read_text(encoding="utf-8")
    md.write_text(text.replace("## Results", "## Tables\n\n" + table + "\n## Results", 1), encoding="utf-8")
    print(f"wrote {js} and {md}")


CACHE_VERSION = 2  # bump when the record layout, the key payload or the evaluation logic changes
CODE_PATHS = ("tools", "src", "data/registry", "pyproject.toml")  # a change here makes the code "dirty"
KLD_REQUIRED = frozenset({
    "kld_mean", "kld_p99", "same_top_p_pct", "kld_scored_tokens", "kld_chunks", "ppl_on_kld_tokens",
    "ppl_base_on_kld_tokens", "kld_base_sha256", "kld_base_bytes",
})  # fmt: skip


def ppl_fields() -> list[str]:
    """Field names of PerplexityRun: the cached perplexity layout. Stored in the record and in every key, so a change
    of the dataclass invalidates old records without a manual CACHE_VERSION bump."""
    from edge_llm.compress import ppl as P

    return sorted(f.name for f in fields(P.PerplexityRun))


def code_version(repo: Path = ROOT) -> str:
    """Short git sha of HEAD, plus `-dirty` when the code paths (not results/ or docs/) have uncommitted changes, so
    writing the results files never makes the next run "different code"; "unknown" without git."""

    def git(*a: str) -> str:
        return subprocess.run(
            ["git", *a], cwd=repo, capture_output=True, text=True, timeout=10, check=True
        ).stdout.strip()  # noqa: S603, S607

    try:
        sha, dirty = git("rev-parse", "--short", "HEAD"), git("status", "--porcelain", "--", *CODE_PATHS)
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return sha + ("-dirty" if dirty else "")


def run_provenance(exe: str, ngl: int) -> dict[str, Any]:
    """What produced a result: tool version, code version, llama-perplexity binary SHA-256, compute device."""
    from edge_llm.compress.ladder import sha256_file

    return {"tool_version": CACHE_VERSION, "git_sha": code_version(), "perplexity_sha256": sha256_file(Path(exe)),
            "compute_device": gpu_name() if ngl > 0 else "CPU (-ngl 0)"}  # fmt: skip


def result_key(man, a, ref, args: argparse.Namespace, text_sha: str, provenance: dict | None = None) -> str:
    """Fingerprint of everything an artefact's recorded PPL/KLD result depends on: its own and the reference's file
    hash, the manifest's model/llama.cpp/base revision, the held-out text hash, the run settings, the cached result
    layout and the provenance (code version, binary, device)."""
    payload = {"model_id": man.model_id, "llamacpp_commit": man.llamacpp_commit, "base_revision": man.base_revision,
               "artefact": a.name, "sha256": a.sha256, "ref": ref.name, "ref_sha256": ref.sha256,
               "text_sha256": text_sha, "ngl": args.ngl, "ppl_chunks": args.ppl_chunks,
               "kld_tokens": args.kld_tokens, "ctx": CTX, "cache_version": CACHE_VERSION,
               "ppl_fields": ppl_fields(), "provenance": provenance or {}}  # fmt: skip
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _empty_cache() -> dict:
    return {"version": CACHE_VERSION, "ppl_fields": ppl_fields(), "entries": {}}


def load_cache(path: Path) -> dict:
    """The recorded results (`ladder_results_<model>.json`); empty when absent, unreadable, of another version or
    layout, or not shaped like a record. Malformed single entries are dropped (and so recomputed)."""
    if not path.is_file():
        return _empty_cache()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        print(f"ignoring unreadable result record {path}")
        return _empty_cache()
    ok = (isinstance(data, dict) and data.get("version") == CACHE_VERSION and data.get("ppl_fields") == ppl_fields()
          and isinstance(data.get("entries"), dict))  # fmt: skip
    if not ok:
        print(f"ignoring result record {path}: another version or layout")
        return _empty_cache()
    entries = {k: e for k, e in data["entries"].items() if isinstance(e, dict)}
    return {"version": CACHE_VERSION, "ppl_fields": data["ppl_fields"], "entries": entries}


def save_cache(path: Path, cache: dict) -> None:
    """Atomic write (per-process temp file + replace), so an interrupt never leaves a half-written record and two
    processes never share a temp file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(cache, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def cached_result(cache: dict, name: str, key: str, part: str):
    """The recorded `part` ("ppl" or "kld") of artefact `name` when its key still matches and it has the expected
    fields, else None."""
    e = cache["entries"].get(name)
    if not isinstance(e, dict) or e.get("key") != key:
        return None
    v = e.get(part)
    if not isinstance(v, dict) or (part == "kld" and not KLD_REQUIRED <= v.keys()):
        return None
    return v


def record_result(path: Path, cache: dict, name: str, key: str, part: str, value: dict,
                  provenance: dict | None = None) -> None:  # fmt: skip
    e = cache["entries"].get(name)
    if not e or e.get("key") != key:  # a stale entry (changed manifest, files, settings or provenance) is dropped whole
        e = cache["entries"][name] = {"key": key, "provenance": provenance or {}}
    e[part] = value
    save_cache(path, cache)


@dataclass
class EvalContext:
    """What the evaluation stages share."""

    args: argparse.Namespace
    man: Any
    ref: Any
    exe: str
    text: Path
    model_dir: Path
    keys: dict[str, str]
    cache: dict
    cache_path: Path
    provenance: dict = field(default_factory=dict)


def _ppl_stage(c: EvalContext) -> dict:
    """Perplexity run of every artefact; recorded ones are reused, each new one is recorded as soon as parsed."""
    from edge_llm.compress import ppl as P

    runs, qdir = {}, c.args.manifest.parent
    for a in c.man.artefacts:
        run = _ppl_from_record(cached_result(c.cache, a.name, c.keys[a.name], "ppl"))
        if run is not None:
            print(f"resume: {a.name} perplexity already recorded, skipped")
            runs[a.name] = run
            continue
        cmd = perplexity_cmd(c.exe, qdir / a.name, c.text, c.args.ngl, c.args.ppl_chunks)
        o, e, _ = run_tool(cmd, PPL_TIMEOUT_S, c.args.work_dir / "logs", f"ppl-{a.name}")
        runs[a.name] = P.parse_perplexity(_join(o, e))
        record_result(c.cache_path, c.cache, a.name, c.keys[a.name], "ppl", asdict(runs[a.name]), c.provenance)
    return runs


def _ppl_from_record(hit: dict | None):
    """PerplexityRun of a recorded dict; None (so: recompute) when it is absent, has other fields or wrong types."""
    from edge_llm.compress import ppl as P

    if hit is None:
        return None
    try:
        run = P.PerplexityRun(**hit)
    except (TypeError, ValueError):
        print("recorded perplexity has an unexpected layout: recomputed")
        return None
    nums = (run.ppl, run.ppl_stderr, run.n_chunks, run.ctx)
    if not all(isinstance(v, int | float) and not isinstance(v, bool) for v in nums) or run.n_chunks <= 0:
        print("recorded perplexity has unexpected values: recomputed")
        return None
    return run


def _kld_stage(c: EvalContext, kld_chunks: int, chars_kld: int) -> tuple[dict[str, dict], int]:
    """KLD of every non-reference artefact without a valid recorded result; the BF16 logits are only produced when at
    least one is pending. Every result carries the SHA-256 of the logits file it was computed against; recorded
    results of a different base (records from several bases, or a regenerated base that differs) are recomputed, so
    one table never mixes bases. Returns ({artefact: row fields}, logits file bytes)."""
    from edge_llm.compress import ppl as P
    from edge_llm.compress.ladder import sha256_file, shorten_cmd

    a_, work, qdir = c.args, c.args.work_dir, c.args.manifest.parent
    others = [a for a in c.man.artefacts if a is not c.ref]
    found = {a.name: v for a in others if (v := cached_result(c.cache, a.name, c.keys[a.name], "kld")) is not None}
    if len({v["kld_base_sha256"] for v in found.values()}) > 1:
        print("recorded KLD results come from different BF16 logits files: all recomputed")
        found = {}
    for name in found:
        print(f"resume: {name} KLD already recorded, skipped")
    if len(found) == len(others):
        return found, next((int(v["kld_base_bytes"]) for v in found.values()), 0)
    base = work / f"{c.man.model_id}-bf16-logits.bin"
    work.mkdir(parents=True, exist_ok=True)
    check_logits_disk(work, kld_chunks, vocab_size(c.model_dir), a_.min_free_gb)
    labels = {"llama": a_.llama_dir, "q": qdir, "text": c.text.parent, "work": work, "repo": ROOT}
    try:  # the logits file is removed when the base run fails, times out or is interrupted, too
        run_tool(perplexity_cmd(c.exe, qdir / c.ref.name, c.text, a_.ngl, kld_chunks, base=base), PPL_TIMEOUT_S,
                 work / "logs", f"kldbase-{c.man.model_id}")  # fmt: skip
        base_bytes, base_sha = base.stat().st_size, sha256_file(base)
        stale = [n for n, v in found.items() if v["kld_base_sha256"] != base_sha]
        for name in stale:
            print(f"resume: {name} KLD was computed against another BF16 logits file: recomputed")
            del found[name]
        for a in (a for a in others if a.name not in found):
            cmd = perplexity_cmd(c.exe, qdir / a.name, c.text, a_.ngl, kld_chunks, base=base, kld=True)
            o, e, secs = run_tool(cmd, PPL_TIMEOUT_S, work / "logs", f"kld-{a.name}")
            found[a.name] = kld_row(P.parse_kld(_join(o, e))) | {
                "kld_seconds": round(secs, 1), "kld_scored_chars": chars_kld, "kld_command": shorten_cmd(cmd, labels),
                "kld_base_sha256": base_sha, "kld_base_bytes": base_bytes,
            }  # fmt: skip
            record_result(c.cache_path, c.cache, a.name, c.keys[a.name], "kld", found[a.name], c.provenance)
    finally:
        if not a_.keep_logits:
            base.unlink(missing_ok=True)
    return found, base_bytes


def evaluate_model(args: argparse.Namespace, man, split_manifest: dict, text: Path) -> dict:
    """Perplexity of every artefact, KLD of every non-reference one; returns the per-model results entry.

    Resumable: every parsed result is saved to `<work-dir>/ladder_results_<model>.json` under a key built from the
    artefact and manifest (see result_key); a re-run skips what is recorded and still valid."""
    from edge_llm.compress import ppl as P

    qdir, work = args.manifest.parent, args.work_dir
    verify_artefacts(man, qdir)
    ref = reference_artefact(man)
    exe = llama_exe(args.llama_dir, "llama-perplexity")
    model_dir = args.model_dir or ROOT / "runs/models" / man.model_id
    ids, offsets = hf_tokens(model_dir, text.read_text(encoding="utf-8"))
    llama_ids = llama_token_ids(args.llama_dir, qdir / ref.name, text, work / "logs")
    same_ids = llama_ids == ids
    if not same_ids:
        raise SystemExit("llama.cpp and the Hugging Face tokenizer.json tokenise the held-out text differently: "
                         "character counts for bits-per-char would not match the scored tokens")  # fmt: skip
    text_sha = split_manifest["split_text_sha256"][text.name]
    provenance = run_provenance(exe, args.ngl)
    keys = {a.name: result_key(man, a, ref, args, text_sha, provenance) for a in man.artefacts}
    cache_path = work / f"ladder_results_{man.model_id}.json"
    c = EvalContext(args, man, ref, exe, text, model_dir, keys, load_cache(cache_path), cache_path, provenance)
    runs = _ppl_stage(c)
    n_chunks = runs[ref.name].n_chunks
    kld_chunks = min(n_chunks, math.ceil(args.kld_tokens / SCORED_PER_CHUNK))
    chars_full = P.scored_char_count(offsets, n_chunks, CTX)
    klds, logits_bytes = _kld_stage(c, kld_chunks, P.scored_char_count(offsets, kld_chunks, CTX))
    geom, rows = kv_geometry(model_dir), []
    for a in man.artefacts:
        r = runs[a.name]
        rows.append({"name": a.name, "quant": a.quant, "imatrix_id": a.imatrix_id, "size_bytes": a.size_bytes,
                     "sha256": a.sha256, "ppl": r.ppl, "ppl_stderr": r.ppl_stderr, "scored_tokens": r.scored_tokens,
                     "chunks": r.n_chunks, "scored_chars": chars_full,
                     "bits_per_char": P.bits_per_char(r.ppl, r.scored_tokens, chars_full),
                     "ram_gb_ctx2k": P.ram_estimate_gb(a.name, a.size_bytes, ctx=2048, **geom),
                     "ram_gb_ctx4k": P.ram_estimate_gb(a.name, a.size_bytes, ctx=4096, **geom),
                     "rope_freq_base": rope_freq_base(qdir / a.name)} | klds.get(a.name, {}))  # fmt: skip
    planned = _planned_names(man)
    missing = [n for n in planned if n not in {r["name"] for r in rows}]
    return {
        "model_id": man.model_id, "base_revision": man.base_revision, "llamacpp_commit": man.llamacpp_commit,
        "heldout_file": text.name, "heldout_sha256": split_manifest["split_text_sha256"][text.name],
        "heldout_tokens_total": len(ids), "tokenizer_ids_identical_llama_vs_hf": same_ids,
        "ppl_scored_tokens": runs[ref.name].scored_tokens, "ppl_chunks": n_chunks,
        "kld_scored_tokens": kld_chunks * SCORED_PER_CHUNK, "kld_chunks": kld_chunks, "kld_token_cap": args.kld_tokens,
        "bf16_logits_file_bytes": logits_bytes, "bf16_logits_kept": bool(args.keep_logits),
        "ngl": args.ngl, "llama_dir_label": f"{args.llama_dir.parent.name}/{args.llama_dir.name}",
        "reference": ref.name, "provenance": provenance,
        "kld_base_sha256": next((v["kld_base_sha256"] for v in klds.values()), None), "rows": rows,
        "missing_note": ", ".join(missing) if missing else "none of the planned ladder rungs known to the registry",
    }  # fmt: skip


def _join(out: str, err: str) -> str:
    return err + "\n" + out


def _planned_names(man) -> list[str]:
    """Registry ladder of the model (BF16 + every quant), to name what the manifest does not have yet."""
    from edge_llm.compress.ladder import plan_ladder
    from edge_llm.compress.registry import load_compression_registry

    reg = load_compression_registry(ROOT / "data/registry/compression.yaml")
    return [a.filename for a in plan_ladder(reg, man.model_id).artefacts]


def _provenances(models: dict) -> dict[str, dict]:
    return {mid: m.get("provenance") or {} for mid, m in models.items()}  # an old entry has none: it never matches


def check_provenance(models: dict, allow_mixed: bool) -> None:
    """SystemExit when the models of one results file were produced by different code, binary or device (or by an
    older tool version that recorded none), unless `allow_mixed`."""
    provs = _provenances(models)
    if len({json.dumps(p, sort_keys=True) for p in provs.values()}) <= 1 or allow_mixed:
        return
    lines = [f"  {mid}: {json.dumps(p, sort_keys=True) if p else 'no provenance recorded'}" for mid, p in provs.items()]
    raise SystemExit("the models of this results file were not produced by the same code/binary/device:\n"
                     + "\n".join(lines) + "\nRe-run the other model(s) in the same environment (a clean commit), "
                     "or pass --allow-mixed-provenance to keep them with git_sha/device marked as mixed")  # fmt: skip


def provenance_meta(models: dict) -> dict:
    """Metadata overrides so the file never claims one git_sha/device the rows do not share: the provenance of every
    model, and "mixed" for git_sha, device and runtime when the models differ."""
    provs = _provenances(models)
    out: dict[str, Any] = {"provenance_per_model": provs}
    distinct = {json.dumps(p, sort_keys=True) for p in provs.values()}
    if len(distinct) > 1:
        for k in ("git_sha", "device", "runtime"):
            out[k] = "mixed: see provenance_per_model"
    elif (only := next(iter(provs.values()), {})) and only.get("git_sha"):
        out["git_sha"] = only["git_sha"]  # the code that computed the rows (results/ changes do not count)
    return out


def _entry_note(entry: dict) -> str:
    return (f"held-out text {entry['heldout_tokens_total']} tokens ({entry['heldout_file']}); "
            f"{entry['ppl_scored_tokens']} scored; KLD on {entry['kld_scored_tokens']} scored")  # fmt: skip


def per_model_meta(models: dict, meta: dict) -> dict:
    """Metadata overrides for fields that come from ONE manifest but describe every model of the file: with one model
    (or models that agree) the plain value stays, with differing values it says "mixed: see results.models"."""

    def shared(getter, fallback):
        vals = {getter(m) for m in models.values()}
        return next(iter(vals)) if len(vals) == 1 else (MIXED if len(models) > 1 else fallback)

    def quants(m):
        return ", ".join(r["quant"] if r.get("imatrix_id", "none") == "none" else f"{r['quant']}+imat-{r['imatrix_id']}"
                         for r in m.get("rows", []))  # fmt: skip

    rev = shared(lambda m: m.get("base_revision"), meta["base_revision"])
    commit = shared(lambda m: m.get("llamacpp_commit"), meta["llamacpp_commit"])
    out = {"model_revision": rev, "base_revision": rev, "llamacpp_commit": commit,
           "quant": shared(quants, meta["quant"]),
           "prompt_length": shared(_entry_note, meta["prompt_length"])}  # fmt: skip
    if commit == MIXED:
        out["runtime_version"] = MIXED
        out["llamacpp_tag"] = MIXED
    return out


def intrinsic(args: argparse.Namespace) -> int:
    split_manifest = json.loads(SPLITS_MANIFEST.read_text(encoding="utf-8"))
    text = heldout_text(args.splits_dir, args.heldout_key, split_manifest)
    man = select_artefacts(load_manifest(args.manifest, args.allow_partial), getattr(args, "only", None))
    entry = evaluate_model(args, man, split_manifest, text)
    models: dict = {}
    from edge_llm.common.report import report_paths

    out_json = report_paths(args.out)[0]
    if out_json.exists():
        models = json.loads(out_json.read_text(encoding="utf-8"))["results"].get("models", {})
    models[man.model_id] = entry
    check_provenance(models, args.allow_mixed_provenance)
    meta = metadata(man, _entry_note(entry), args.model_dir or ROOT / "runs/models" / man.model_id, args,
                    split_manifest, text)  # fmt: skip
    meta["model"] = ", ".join(sorted({m["model_id"] for m in models.values()}))
    meta |= per_model_meta(models, meta)
    meta |= provenance_meta(models)
    write_with_table(args.out, {"models": models}, meta, CAVEATS + scope_caveats(models), table_md(models))
    return 0


def sanity_slice(text: Path, work: Path) -> Path:
    """First lines of the held-out text up to about SANITY_CHARS characters, newlines kept."""
    lines, n = [], 0
    with text.open(encoding="utf-8", newline="") as f:
        for ln in f:
            lines.append(ln)
            n += len(ln)
            if n >= SANITY_CHARS:
                break
    out = work / "sanity_slice.txt"
    work.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        f.write("".join(lines))
    return out


ALIGNMENT = (
    "same ~20k-character slice (whole lines from the start of the held-out file); tokens: identical ids from "
    "tokenizer.json and llama-tokenize (checked), no BOS on either side (Qwen3 adds none); consecutive "
    "non-overlapping 512-token windows, each evaluated alone; the second half of each window is scored: logits at "
    "window positions 256..510 predict tokens 257..511 (255 targets), llama-perplexity's rule; transformers: fp32 and "
    "bf16 weights on the GPU, log-softmax in fp32, same number of windows as llama.cpp."
)


def verdict(rel_diff: float) -> str:
    if abs(rel_diff) <= SANITY_TOLERANCE:
        return f"AGREE within {SANITY_TOLERANCE:.0%}: |relative difference| = {abs(rel_diff):.4%}"
    return (
        f"DO NOT AGREE within {SANITY_TOLERANCE:.0%}: relative difference {rel_diff:+.4%}; the gap is not explained "
        "by this check (the BF16 GGUF is NOT shown to be a faithful KLD reference until it is)"
    )


def bf16_sanity(args: argparse.Namespace) -> int:
    from edge_llm.compress import ppl as P

    split_manifest = json.loads(SPLITS_MANIFEST.read_text(encoding="utf-8"))
    text = heldout_text(args.splits_dir, args.heldout_key, split_manifest)
    man = load_manifest(args.manifest, args.allow_partial)
    verify_artefacts(man, args.manifest.parent)
    ref = reference_artefact(man)
    model_dir = args.model_dir or ROOT / "runs/models" / man.model_id
    slice_path = sanity_slice(text, args.work_dir)
    slice_text = slice_path.read_text(encoding="utf-8")
    ids, offsets = hf_tokens(model_dir, slice_text)
    llama_ids = llama_token_ids(args.llama_dir, args.manifest.parent / ref.name, slice_path, args.work_dir / "logs")
    exe = llama_exe(args.llama_dir, "llama-perplexity")
    llama = {}
    for label, ngl in (("cuda_ngl", args.ngl), ("cpu_ngl0", 0)):
        o, e, _ = run_tool(perplexity_cmd(exe, args.manifest.parent / ref.name, slice_path, ngl), PPL_TIMEOUT_S,
                           args.work_dir / "logs", f"sanity-{label}")  # fmt: skip
        r = P.parse_perplexity(_join(o, e))
        llama[label] = {"ppl": r.ppl, "ppl_stderr": r.ppl_stderr, "scored_tokens": r.scored_tokens,
                        "chunks": r.n_chunks, "ngl": ngl}  # fmt: skip
    n_chunks = llama["cuda_ngl"]["chunks"]
    freq = {a.name: rope_freq_base(args.manifest.parent / a.name) for a in man.artefacts}
    base_results = {
        "slice": {"chars": P.count_chars(slice_text), "source": text.name, "tokens_total": len(ids),
                  "chunks": n_chunks, "scored_chars": P.scored_char_count(offsets, n_chunks, CTX), "ctx": CTX,
                  "tokenization_identical_llama_vs_hf": llama_ids == ids},
        "alignment": ALIGNMENT, "llama_perplexity_bf16_gguf": llama, "rope_freq_base_from_gguf": freq,
        "rope_theta_hf_config": json.loads((model_dir / "config.json").read_text(encoding="utf-8"))["rope_theta"],
    }  # fmt: skip
    note = f"{base_results['slice']['chars']}-character slice, {len(ids)} tokens, {n_chunks} chunks"
    meta = metadata(man, note, model_dir, args, split_manifest, text, both_devices=True)
    meta["quant"] = f"{ref.quant} (reference) vs transformers fp32/bf16"
    hf: dict = {}
    dev = resolve_device(args, list_gpus())
    # the llama.cpp half is written first: a failure in the (memory-hungry) transformers half cannot lose it
    write_with_table(args.sanity_out, sanity_results(base_results, llama, hf), meta, SANITY_CAVEATS, "")
    for d in ("fp32", "bf16"):
        hf[d] = hf_ppl_guarded(model_dir, ids, n_chunks, d, dev)
        write_with_table(args.sanity_out, sanity_results(base_results, llama, hf), meta, SANITY_CAVEATS, "")
    return 1 if any("error" in v for v in hf.values()) else 0


def sanity_results(base_results: dict, llama: dict, hf: dict) -> dict:
    """The sanity results with whatever transformers runs finished: relative differences and verdicts only for the
    dtypes that ran; the others say why they are missing."""
    done = {d: v for d, v in hf.items() if "ppl" in v}
    rel = {f"llama_cuda_vs_hf_{d}": llama["cuda_ngl"]["ppl"] / v["ppl"] - 1 for d, v in done.items()}
    rel |= {f"llama_cpu_vs_hf_{d}": llama["cpu_ngl0"]["ppl"] / v["ppl"] - 1 for d, v in done.items()}
    rel["llama_cuda_vs_llama_cpu"] = llama["cuda_ngl"]["ppl"] / llama["cpu_ngl0"]["ppl"] - 1
    out = base_results | {"transformers": hf, "relative_difference": rel}
    for d in ("fp32", "bf16"):
        why = hf[d].get("error", "not run yet") if d in hf else "not run yet"
        key = f"llama_cuda_vs_hf_{d}"
        out[f"verdict_vs_hf_{d}"] = verdict(rel[key]) if key in rel else f"NOT AVAILABLE: {why}"
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--intrinsic", action="store_true")
    ap.add_argument("--bf16-sanity", action="store_true")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--llama-dir", type=Path, required=True)
    ap.add_argument("--ngl", type=int, default=99)
    ap.add_argument("--kld-tokens", type=int, default=20000, help="cap of scored tokens for the KLD runs")
    ap.add_argument("--min-free-gb", type=float, default=15.0)
    ap.add_argument("--ppl-chunks", type=int, default=150, help="cap of 512-token windows per perplexity run (time)")
    ap.add_argument("--keep-logits", action="store_true", help="keep the BF16 logits file (several GB) after the run")
    ap.add_argument(
        "--allow-mixed-provenance",
        action="store_true",
        help="merge models computed by different code/binary/device into one results file (marked as mixed)",
    )
    ap.add_argument(
        "--allow-partial",
        action="store_true",
        help="evaluate only the manifest artefacts present on disk; the table names the missing rungs "
        "(default: a missing file is an error)",
    )
    ap.add_argument(
        "--only",
        action="append",
        default=None,
        help="evaluate only this rung label (repeat), e.g. Q8_0 or Q4_K_M+imat-greek; BF16 (the KLD reference) is kept",
    )
    ap.add_argument("--heldout-key", default=HELDOUT_KEY)
    ap.add_argument("--splits-dir", type=Path, default=ROOT / "data/corpora/splits")
    ap.add_argument("--model-dir", type=Path, default=None)
    ap.add_argument("--work-dir", type=Path, default=ROOT / "runs/ppl")
    ap.add_argument("--out", type=Path, default=OUT_BASE)
    ap.add_argument("--sanity-out", type=Path, default=SANITY_BASE)
    args = ap.parse_args(argv)
    if not (args.intrinsic or args.bf16_sanity):
        ap.error("choose --intrinsic and/or --bf16-sanity")
    if not args.work_dir.resolve().is_relative_to((ROOT / "runs").resolve()):
        raise SystemExit("--work-dir must be under runs/ (git-ignored)")
    validate_device(args, list_gpus())
    # intrinsic first: its results are on disk before the memory-hungry transformers sanity step starts
    code = intrinsic(args) if args.intrinsic else 0
    return code or (bf16_sanity(args) if args.bf16_sanity else 0)


if __name__ == "__main__":
    raise SystemExit(main())
