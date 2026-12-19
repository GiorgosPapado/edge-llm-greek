"""Task-level eval of the quantisation ladders on the INVENTED set v1: dev run (C4c) and ledger-gated test side (T1).

    python tools/task_eval.py plan   [--manifest M ...]                        # dry run: no model, no GPU
    python tools/task_eval.py run    --tag ladder-dev --llama-dir runs/llama.cpp/b13024-cuda/bin --device CUDA0
    python tools/task_eval.py parity --tag ladder-dev --llama-dir runs/llama.cpp/b13024-cpu/bin --device cpu --threads 8
    python tools/task_eval.py report --tag ladder-dev                          # results/compression/task_eval_dev.*
    python tools/task_eval.py plan   --jobs calib                              # A5 calibration jobs (dry run)
    python tools/task_eval.py run    --jobs calib --tag sft-dev-v1 ...         # cache: runs/task_eval/<tag>-calib/
    python tools/task_eval.py calib-report --tag sft-dev-v1 --out results/adaptation/sft_calibration
    python tools/task_eval.py test   --tag ladder-dev --llama-dir ... --device CUDA0   # T1: NOT for this PC yet

`run` drives every rung of the manifests (default: runs/quant/manifest.json and runs/quant/qwen3-1.7b/manifest.json,
BF16 included) through the C4a llama.cpp backend on the E0 DEV split with the Greeklish retrieval-query rewrite
(prompt = the app prompt, byte for byte). One backend load per rung, greedy, seed 0. It is resumable per (backend,
artefact) from `runs/task_eval/<tag>/results.json`: an entry is reused only when the artefact SHA-256, llama.cpp
commit and binary, code version, device, prompt set and settings match (same idea as tools/ladder_eval.py; a dirty
tree gets its own `-dirty` entries). `parity` re-runs each model's Q8_0 and frozen config A on the CPU build.
`report` scores the cache and writes results/compression/task_eval_dev.{json,md}: per-config summaries, contrasts
against each model's own Q8_0 (clustered paired bootstrap), ladder-floor verdicts, the frozen configs A/B, per-script
retrieval before/after the rewrite, parity. Dev numbers are optimistic; desktop proxy, not a phone measurement.

`--jobs calib` (plan, run) swaps the 100 standard jobs for the A5 refusal-calibration set (wrong retrieval, 44 jobs;
plus the on-topic-unanswerable items when data/eval/synthetic_retrieval_v1_devext/ has them): its own prompt-set sha256,
its own cache directory `runs/task_eval/<tag>-calib/` (an entry name does not carry the job family, so the two sets
must not share a cache). `calib-report` joins that cache with the standard run of the SAME tag (`--gold-tag`, default
`--tag`: the gold-context jobs are the "correct retrieval" side) and writes the calibration gap, `--out` required.

`--prompt-arm {p0,p0-abs,p1-ext,p2-ext,p2-abs}` (plan/run/parity/report; plan also takes `all`) runs an A1 prompt arm
(train/prompt_variants.py, plan PLAN_a1-a5-scorer-fixes.md phase 2). The arm id and sha go into the cache entry name
(`...|arm=<id>`) and key, so arms never reuse or replace the default (`app`) entries. `plan` prints the arm sha, the
prompt-set sha and prompt token counts (local HF tokenizer; `--tokenizer-dir`) and refuses an arm whose longest prompt
+ n_predict exceeds the 4096 context; `run` re-checks that and refuses p2-abs until the owner has reviewed its
abstractive example. `report --prompt-arm` requires `--out` outside results/compression. Dev only, optimistic.
Not combinable yet with `--jobs calib` (refused).

`--jobs owner --owner-set <dir>` (plan, run; plan PLAN_owner-model-test-set.md phase 3) runs the private owner
comparison set (eval/owner_set.py; loaded with its sha, review and leak gates; `--allow-unreviewed` labels it). Cache
`runs/task_eval/<tag>-owner/`, its own prompt-set sha256 per family: (a)/(b) the app prompt (or `--prompt-arm`) on the
STORED contexts, (c) the no-context `general-v0` prompt. A non-app arm runs the (a)/(b) jobs only. `--arm-data-root`
also names the repo root the leak references are read from. No report command yet (phase 4).

`test` (T1) scores the frozen configs of the dev report on the v1 TEST side, once each, through
eval.ledger.TestLedger (root given, so the registration-note guard is enforced). It refuses a dirty tree, a missing or
discontinuous runs/test_ledger.jsonl, an unfrozen or already scored config, and more than 4 entries. It must not be
run until the owner has copied runs/test_ledger.jsonl from the previous PC. Results: task_eval_test.{json,md}.

Output files are written with LF line endings (the repo wants LF; write_results uses the platform default, so the
bytes are normalised after writing). Every subprocess and HTTP call has a timeout (llama_server: 120 s start and
per request; --config-timeout-s caps one rung). All generated state lives under runs/ (git-ignored).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from edge_llm.compress import task_eval as te  # noqa: E402
from edge_llm.compress import task_eval_calib as calib  # noqa: E402
from edge_llm.compress import task_eval_freeze as freeze  # noqa: E402
from edge_llm.compress import task_eval_owner as owner  # noqa: E402
from edge_llm.compress import task_eval_owner_report as orep  # noqa: E402
from edge_llm.compress import task_eval_render as render  # noqa: E402
from edge_llm.compress import task_eval_run as run  # noqa: E402
from edge_llm.compress import task_eval_test_side as side  # noqa: E402
from edge_llm.compress.ladder import Manifest, sha256_file  # noqa: E402
from edge_llm.compress.llama_server import list_gpus, validate_device  # noqa: E402
from edge_llm.compress.llamacpp_tools import ToolError, find_tool  # noqa: E402
from edge_llm.compress.registry import QUANT_ORDER  # noqa: E402
from edge_llm.eval import owner_set as owner_set_mod  # noqa: E402
from edge_llm.eval.ledger import LedgerError  # noqa: E402
from edge_llm.train import prompt_variants as pv  # noqa: E402
from edge_llm.train import sft_data as sd  # noqa: E402

DEFAULT_MANIFESTS = ("runs/quant/manifest.json", "runs/quant/qwen3-1.7b/manifest.json")
DEFAULT_TAG = "ladder-dev"
DATA_DIR = "data/eval/synthetic_retrieval_v1"
CODE_PATHS = ("src", "tools/task_eval.py", "data/registry", "pyproject.toml")  # a change here makes the code "dirty"
GIT_TIMEOUT_S = 10
DEFAULT_THREADS = 8  # numeric for every run (GPU runs too), so the metadata never says "default"
ARM_LABEL = "A1 prompt arm: dev only, optimistic; INVENTED corpus; desktop proxy, not a phone measurement"
EST_GPU = "estimate (unmeasured): about 1-1.5 h for 20 configs x 100 generations on the GPU at n_predict 384"
EST_CPU = "estimate (unmeasured): about 1.5-2.5 h for 4 configs x 100 generations on the CPU build (8 threads)"


# ---------------------------------------------------------------- environment (injectable for tests)


def code_version(repo: Path = ROOT) -> str:
    """Short git sha of HEAD plus `-dirty` when the code paths have uncommitted changes; "unknown" without git."""

    def git(*a: str) -> str:
        return subprocess.run(  # noqa: S603
            ["git", *a],
            cwd=repo,
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT_S,
            check=True,  # noqa: S607
        ).stdout.strip()

    try:
        sha, dirty = git("rev-parse", "--short", "HEAD"), git("status", "--porcelain", "--", *CODE_PATHS)
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return sha + ("-dirty" if dirty else "")


def machine_label() -> str:
    """ "<GPU name> <N> GB desktop" read from nvidia-smi (never hard-coded; the host name is not recorded)."""
    from edge_llm.compress.toolchain import probe_nvidia_smi

    p = probe_nvidia_smi()
    if not p.get("ok"):
        return "desktop without a usable NVIDIA GPU"
    return f"{p['name']} {round(p['total_mib'] / 1024)} GB desktop"


def hardware() -> dict[str, Any]:
    from edge_llm.common.env import hardware_info

    return hardware_info()


def default_open_backend(llama_dir: Path, rung: run.Rung, log_dir: Path, device: str, ngl: int, threads: int | None):
    from edge_llm.compress.llama_server import open_backend
    from edge_llm.compress.llamacpp_tools import LoggedRunner

    return open_backend(
        llama_dir, rung.path, log_dir / rung.name, device, ngl, threads, runner=LoggedRunner(log_dir / "fallback")
    )


def binary_sha(llama_dir: Path) -> str:
    """SHA-256 of the executable that generates (llama-server, else the llama-completion fallback)."""
    for name in ("llama-server", "llama-completion"):
        try:
            return sha256_file(find_tool(llama_dir, name))
        except ToolError:
            continue
    raise SystemExit(f"neither llama-server nor llama-completion found in {llama_dir}")


def ggml_dll_sha(llama_dir: Path) -> dict[str, str]:
    """SHA-256 of every `ggml*.dll` of the build (the executables can be identical, the backends are not)."""
    d = Path(llama_dir)
    return {p.name: sha256_file(p) for p in sorted(d.glob("ggml*.dll"))} if d.is_dir() else {}


def default_tokenizer(directory: Path) -> Callable[[str], list[int]] | None:
    """Encoder of the model's own HF tokenizer (`tokenizer.json` in `directory`), or None when it is not there."""
    path = Path(directory) / "tokenizer.json"
    if not path.is_file():
        return None
    from tokenizers import Tokenizer  # lazy: optional dependency

    tok = Tokenizer.from_file(str(path))
    return lambda s: tok.encode(s).ids


@dataclass
class Env:
    """Everything with an effect outside the arguments; tests replace the callables."""

    root: Path = ROOT
    code_version: Callable[[], str] = code_version
    sha_of: Callable[[Path], str] = sha256_file
    binary_sha: Callable[[Path], str] = binary_sha
    dll_sha: Callable[[Path], dict[str, str]] = ggml_dll_sha
    gpus: Callable[[], list[str]] = list_gpus
    machine: Callable[[], str] = machine_label
    tokenizer: Callable[[Path], Callable[[str], list[int]] | None] = default_tokenizer
    hw: Callable[[], dict[str, Any]] = hardware
    open_backend: Callable[..., tuple[Any, dict[str, Any]]] = default_open_backend
    clock: Callable[[], float] = time.monotonic
    today: Callable[[], str] = lambda: date.today().isoformat()  # noqa: E731
    out: Callable[[str], None] = field(default=print)


# ---------------------------------------------------------------- shared setup


def work_dir(env: Env, args: argparse.Namespace) -> Path:
    suffix = {"calib": "-calib", "owner": "-owner"}.get(getattr(args, "jobs", "standard"), "")
    d = (env.root / "runs" / "task_eval" / f"{args.tag}{suffix}").resolve()
    if not d.is_relative_to((env.root / "runs").resolve()):
        raise SystemExit("the work dir must be under runs/ (git-ignored)")
    return d


def load_set(env: Env, args: argparse.Namespace):
    ev = te.load_eval_set(Path(args.data_dir) if args.data_dir else env.root / DATA_DIR)
    return ev, te.greeklish_query_fn(ev)


def collect_rungs(env: Env, args: argparse.Namespace, allow_partial: bool = False) -> tuple[list[run.Rung], list[str]]:
    """Rungs of all manifests (+ upstream app rows when available), Q8_0 first per model, BF16 last. Files that are
    listed but absent are an error unless `allow_partial` (then they are named and skipped)."""
    rungs: list[run.Rung] = []
    for m in args.manifest or [env.root / p for p in DEFAULT_MANIFESTS]:
        path = Path(m)
        man = Manifest.model_validate_json(path.read_text(encoding="utf-8"))
        rungs += run.rungs_from_manifest(man, path.parent)
    unavailable: list[str] = []
    if args.upstream_dir is not None or getattr(args, "with_upstream", False):
        import yaml

        reg = yaml.safe_load((ROOT / "data/registry/app_models.yaml").read_text(encoding="utf-8"))
        extra, unavailable = run.rungs_from_app_models(reg["models"], args.upstream_dir, env.sha_of)
        rungs += extra
    absent = [r for r in rungs if not r.path.is_file()]
    if absent and not allow_partial:
        raise SystemExit(f"listed but not on disk: {', '.join(r.name for r in absent)} (restore, or --allow-partial)")
    rungs = [r for r in rungs if r.path.is_file()]
    unavailable += [f"{r.name}: listed but not on disk (--allow-partial)" for r in absent]
    only = set(getattr(args, "only", None) or [])
    if only:
        unknown = only - {r.key.label for r in rungs}
        if unknown:
            raise SystemExit(f"--only: unknown config(s) {sorted(unknown)}")
        rungs = [r for r in rungs if r.key.label in only]

    def order(r: run.Rung) -> tuple:
        k = r.key
        return (k.model, k.source != "own", QUANT_ORDER.index(k.quant) if k.quant in QUANT_ORDER else 99, k.imatrix_id)

    return sorted(rungs, key=order), unavailable


def resolve_compute(env: Env, args: argparse.Namespace) -> tuple[str, int]:
    """(device, ngl), validated: explicit device, a GPU that exists, a CPU build only with --ngl 0."""
    ngl = args.ngl if args.ngl is not None else (0 if args.device.lower() == "cpu" else 99)
    gpus = env.gpus() if ngl > 0 else []
    try:
        validate_device(args.device, ngl, gpus)
    except ToolError as e:
        raise SystemExit(str(e)) from e
    build = str(args.llama_dir).lower()
    if ngl > 0 and "cpu" in Path(args.llama_dir).parent.name.lower() and "cuda" not in build:
        raise SystemExit(f"{args.llama_dir} looks like a CPU build but -ngl {ngl} asks for GPU offload: use --ngl 0")
    return args.device, ngl


def provenance(env: Env, args: argparse.Namespace, device: str, ngl: int) -> dict[str, Any]:
    machine = env.machine()
    gpu = (env.gpus() or ["GPU"])[0] if ngl > 0 else None
    return {
        "code_version": env.code_version(), "binary_sha256": env.binary_sha(Path(args.llama_dir)),
        "ggml_dll_sha256": env.dll_sha(Path(args.llama_dir)), "machine": machine,
        "device": f"{gpu} via {device} (-ngl {ngl})" if gpu else "CPU (-ngl 0)", "ngl": ngl, "threads": args.threads,
        "build_dir": Path(args.llama_dir).parent.name,
    }  # fmt: skip


def settings_of(device: str, ngl: int, threads: int | None) -> dict[str, Any]:
    from edge_llm.compress import llama_server as ls

    return {"device": device, "ngl": ngl, "threads": threads, "ctx": ls.CTX, "n_predict": ls.N_PREDICT, "seed": ls.SEED}


ARM_CALIB_MSG = "--prompt-arm with --jobs calib is not supported yet (the arm sha is not wired into the calib plan)"


def old_dev_questions(env: Env) -> list[str]:
    """Question texts of the OLD invented set's dev side (the Jaccard reference of the on-topic items); the loader
    drops the old test side before anything sees it."""
    from edge_llm.train.sft_data import load_old_dev

    old = load_old_dev(env.root)
    return [q["question"] for q in old.questions]


def select_jobs(env: Env, args: argparse.Namespace, ev: te.EvalSet, qf) -> tuple[list[te.Job], dict[str, Any], Any]:
    """(jobs, plan, calibration info) of the chosen job family: the 100 standard dev jobs, or the A5 calibration set."""
    if getattr(args, "jobs", "standard") == "calib":
        jobs, info = calib.calib_jobs(ev, qf, env.root / calib.DEVEXT_DIR, others_fn=lambda: old_dev_questions(env))
        return list(jobs), calib.calib_plan_summary(ev, jobs, info), info
    jobs = te.dev_jobs(ev, qf)
    return jobs, te.plan_summary(ev, jobs), None


# ---------------------------------------------------------------- prompt arms (A1)


def arm_setup(
    env: Env, args: argparse.Namespace, ev: te.EvalSet, jobs: list[te.Job], arm_id: str, require_review: bool = False
) -> tuple[list[te.Job], dict[str, Any], dict[str, Any] | None]:
    """(jobs, plan, arm info) for one prompt arm. The `app` arm returns the app-prompt jobs and plan unchanged (info
    None). Any other arm re-composes every prompt (`train.prompt_variants`) and gets its own prompt_set_sha256 and arm
    sha in the plan, which the cache key and entry names carry. Example text comes from the old set's dev TRAIN side
    (`data/train/fewshot_examples.v0.jsonl`); `require_review` (run, parity) refuses an abstractive example the owner
    has not reviewed."""
    base_plan = te.plan_summary(ev, jobs)
    if arm_id == run.APP_ARM:
        return jobs, base_plan, None
    root = Path(args.arm_data_root) if getattr(args, "arm_data_root", None) else env.root
    rows = pv.load_rows(root)
    old = sd.load_old_dev(root)
    train = {p: t for p, t in old.passages.items() if old.passage_split[p] == "train"}
    try:
        pv.validate_rows(rows, train)
        arm = pv.ARMS[arm_id]
        shots = pv.shots_for(arm, rows, train)
    except pv.PromptVariantError as e:
        raise SystemExit(f"prompt arm {arm_id}: {e}") from e
    open_review = pv.abstractive_review_open(rows) if "answer_abs" in arm.shots else []
    if require_review and open_review:
        raise SystemExit(
            f"prompt arm {arm_id} uses an abstractive example the owner has not reviewed ({open_review}): set "
            f"reviewed_by in {pv.FEWSHOT_FILE} first (see tools/fewshot_build.py)"
        )
    arm_jobs = pv.apply_arm(jobs, arm, shots)
    sha = pv.arm_sha256(arm, shots)
    plan = {**te.plan_summary(ev, arm_jobs), "prompt_arm": arm_id, "prompt_arm_sha256": sha}
    info = {
        "id": arm_id, "description": arm.description, "sha256": sha, "n_examples": len(shots),
        "prompt_set_sha256": plan["prompt_set_sha256"], "app_prompt_set_sha256": base_plan["prompt_set_sha256"],
        "identical_to_app_prompts": all(a.prompt == b.prompt for a, b in zip(arm_jobs, jobs, strict=True)),
        "abstractive_review_open": open_review, "examples_file": pv.FEWSHOT_FILE,
    }  # fmt: skip
    return arm_jobs, plan, info


def token_gate(env: Env, args: argparse.Namespace, jobs: list[te.Job]) -> tuple[dict[str, Any] | None, str]:
    """(prompt-token stats, message) with the local HF tokenizer (Qwen3 sizes share one); raises PromptVariantError
    when the longest prompt plus n_predict does not fit the context. Stats None when no tokenizer is available."""
    path = Path(args.tokenizer_dir) if getattr(args, "tokenizer_dir", None) else env.root / "runs/models/qwen3-1.7b"
    enc = env.tokenizer(path)
    if enc is None:
        return None, f"prompt token counts SKIPPED: no tokenizer.json in {path}; the context budget was NOT checked"
    stats = pv.token_stats([j.prompt for j in jobs], enc)
    room = pv.check_budget(int(stats["max"]))
    return stats, (
        f"prompt tokens mean {stats['mean']} max {stats['max']} (+ n_predict {pv.N_PREDICT} of ctx {pv.CTX_LIMIT}: "
        f"{room} tokens spare)"
    )


# ---------------------------------------------------------------- owner set (--jobs owner)


def is_owner(args: argparse.Namespace) -> bool:
    return getattr(args, "jobs", "standard") == "owner"


def load_owner(env: Env, args: argparse.Namespace) -> owner_set_mod.OwnerSet:
    """The frozen owner set, verified (sha, review gate, leak check; `--allow-unreviewed` labels the run UNREVIEWED).
    The leak references are read by the loader only; nothing here prints set text."""
    if not getattr(args, "owner_set", None):
        raise SystemExit("--jobs owner needs --owner-set <dir> (the frozen set directory)")
    root = Path(args.arm_data_root) if getattr(args, "arm_data_root", None) else env.root
    try:
        return owner_set_mod.load_set(
            Path(args.owner_set), owner_set_mod.load_references(root), getattr(args, "allow_unreviewed", False)
        )
    except owner_set_mod.OwnerSetError as e:
        raise SystemExit(f"owner set refused: {e}") from e


def owner_prepare(
    env: Env, args: argparse.Namespace, arm: str, require_review: bool = False
) -> tuple[list[owner.OwnerJob], dict[str, Any], dict[str, Any] | None, owner_set_mod.OwnerSet]:
    """(jobs of the run, plan, arm info, set). The app arm runs all jobs; another arm runs the rag family only."""
    oset = load_owner(env, args)
    root = Path(args.arm_data_root) if getattr(args, "arm_data_root", None) else env.root
    try:
        jobs, info = owner.arm_setup(owner.owner_jobs(oset), arm, root, require_review)
    except (owner.OwnerEvalError, FileNotFoundError) as e:
        raise SystemExit(f"owner jobs, arm {arm}: {e}") from e
    return jobs, owner.owner_plan_summary(oset, jobs, arm, info["sha256"] if info else None), info, oset


def plan_owner(env: Env, args: argparse.Namespace) -> int:
    """`plan --jobs owner`: job counts, prompt shas per family and arm, token maxima, the GPU estimate."""
    out = env.out
    arms = list(pv.ARM_IDS) if args.prompt_arm == "all" else [args.prompt_arm]
    prepared = [(arm, *owner_prepare(env, args, arm)) for arm in arms]  # the set is verified before anything else
    rungs, unavailable = collect_rungs(env, args, allow_partial=True)
    cache = run.RunCache(work_dir(env, args) / "results.json")
    out("task eval PLAN: OWNER set (dry run: no model, no GPU)")
    refused = 0
    for arm, jobs, plan, info, _oset in prepared:
        if arm == arms[0]:
            out(f"label: {owner.OWNER_LABEL}")
            out(f"set {plan['set_status']}  split {plan['split_id']}  set sha256 {plan['data_snapshot_hash'][:16]}")
        out(f"arm {arm}: jobs per config: {plan['n_jobs']}  families: {plan['families']}  clusters: {plan['clusters']}")
        out(f"  categories x language: {plan['categories']}")
        by_family = {f: (s or "-")[:16] for f, s in plan["prompt_set_sha256_by_family"].items()}
        out(f"  prompt_set_sha256 {plan['prompt_set_sha256'][:16]}  per family {by_family}  "
            f"{owner.GENERAL_PROMPT_ID} text sha256 {plan['general_prompt_sha256'][:16]}")  # fmt: skip
        if info is not None:
            out(f"  arm sha256 {info['sha256'][:16]}  applies to: {info['applies_to']}")
            if info["abstractive_review_open"]:
                out(f"  NOTE: abstractive rows not yet owner-reviewed: {info['abstractive_review_open']} (run refuses)")
        try:
            _, msg = token_gate(env, args, jobs)
        except pv.PromptVariantError as e:
            refused += 1
            msg = f"REFUSED: {e}"
        out(f"  {msg}")
        lo, hi = owner.estimate_minutes(plan["n_jobs"])
        out(f"  GPU estimate (unmeasured): {lo:.0f}-{hi:.0f} min per config at {owner.EST_MIN_PER_100[0]}-"
            f"{owner.EST_MIN_PER_100[1]} min per 100 generations (the short (c) prompts make this high)")  # fmt: skip
    out(f"cache: runs/task_eval/{args.tag}-owner/  configs: {len(rungs)}")
    for r in rungs:
        done = any(
            e.get("artefact", {}).get("sha256") == r.sha256 and e.get("complete") for e in cache.entries.values()
        )
        out(f"  {r.key.label:34s} {r.size_bytes / 1e6:8.0f} MB  {'[cached]' if done else '[pending]'}")
    for u in unavailable:
        out(f"  not available: {u}")
    return 2 if refused else 0


# ---------------------------------------------------------------- plan


def plan_calib(out: Callable[[str], None], plan: dict[str, Any]) -> None:
    out(f"jobs per config: {plan['n_jobs']}  families: {plan['families']}  clusters: {plan['clusters']}  (A5 calib)")
    out(f"prompt_set_sha256 {plan['prompt_set_sha256'][:16]}  (a separate set; the standard 100-job sha is unchanged)")
    out(
        f"wrong retrieval: {plan['wrong_retrieval_sets_with_skipped_passages']} set(s) had "
        f"{plan['wrong_retrieval_skipped_passages']} passage(s) skipped for carrying a key fact; "
        f"{plan['wrong_retrieval_short_contexts']} short context(s)"
    )
    out(f"on-topic unanswerable: {plan['ontopic']}")


def _plan_arms(env: Env, args: argparse.Namespace, ev: te.EvalSet, jobs: list[te.Job], rungs: list[run.Rung]) -> int:
    """`plan --prompt-arm <id|all>`: per arm the sha, prompt-set sha and token counts, one line per config."""
    out = env.out
    arms = list(pv.ARM_IDS) if args.prompt_arm == "all" else [args.prompt_arm]
    refused = 0
    for arm_id in arms:
        ajobs, plan, info = arm_setup(env, args, ev, jobs, arm_id)
        if info is None:
            out(f"arm app: the app prompt (no arm); prompt_set_sha256 {plan['prompt_set_sha256'][:16]}")
            continue
        out(f"arm {arm_id}: {info['description']}")
        same = "identical to" if info["identical_to_app_prompts"] else "differs from"
        same += " the app prompts"
        out(f"  arm sha256 {info['sha256'][:16]}  prompt_set_sha256 {plan['prompt_set_sha256'][:16]}  {same}")
        if info["abstractive_review_open"]:
            out(f"  NOTE: abstractive rows not yet owner-reviewed: {info['abstractive_review_open']} (run refuses)")
        try:
            _, msg = token_gate(env, args, ajobs)
        except pv.PromptVariantError as e:
            refused += 1
            msg = f"REFUSED: {e}"
        for r in rungs:
            out(f"  {r.key.label:34s} {msg}")
    return 2 if refused else 0


def cmd_plan(env: Env, args: argparse.Namespace) -> int:
    out = env.out
    if is_owner(args):
        return plan_owner(env, args)
    ev, qf = load_set(env, args)
    if getattr(args, "jobs", "standard") == "calib" and args.prompt_arm != run.APP_ARM:
        raise SystemExit(
            "--prompt-arm with --jobs calib is not supported yet (arm sha is not wired into the calib plan)"
        )
    jobs, plan, info = select_jobs(env, args, ev, qf)
    rungs, unavailable = collect_rungs(env, args, allow_partial=True)
    cache = run.RunCache(work_dir(env, args) / "results.json")
    out(f"task eval PLAN (dry run: no model, no GPU)  split {ev.split_id}  snapshot {ev.snapshot_hash[:16]}")
    out(f"label: {te.DEV_LABEL}")
    if info is not None:
        plan_calib(out, plan)
        plan["retrieval_by_script"] = {}
    else:
        out(f"jobs per config: {plan['n_jobs']}  slices: {plan['slices']}")
        out(f"prompt_set_sha256 {plan['prompt_set_sha256'][:16]}  queries rewritten: {plan['queries_rewritten']}")
    out(f"retrieval query rewrite (Greeklish -> Greek script, retrieval only): {run.QUERY_FN_ID}")
    if args.upstream_dir is None:
        out("upstream app Q4_K_M rows: not included (pass --upstream-dir with the app_models.yaml GGUFs, ~1.5 GB)")
    for script, v in plan["retrieval_by_script"].items():
        b, a = v["without_rewrite"], v["with_rewrite"]
        out(f"  retrieval {script:12s} gold@4 {b['gold_in_top4']}->{a['gold_in_top4']} of {v['n_answerable']}, "
            f"empty top-4 {b['empty_top4_contexts']}->{a['empty_top4_contexts']} of {v['n_top4']}")  # fmt: skip
    out(f"configs: {len(rungs)}  (cached complete entries are skipped by `run`)")
    for r in rungs:
        done = any(
            e.get("artefact", {}).get("sha256") == r.sha256 and e.get("complete") for e in cache.entries.values()
        )
        out(f"  {r.key.label:34s} {r.size_bytes / 1e6:8.0f} MB  {'[cached]' if done else '[pending]'}")
    for u in unavailable:
        out(f"  not available: {u}")
    out(f"generations if nothing is cached: {len(rungs) * plan['n_jobs']}.  {EST_GPU}")
    out(f"parity (CPU build): each model's Q8_0 + frozen config A after the dev run.  {EST_CPU}")
    out("backend: llama-server per rung (llama-completion fallback is chosen automatically and recorded)")
    if args.prompt_arm != run.APP_ARM:
        out(f"prompt arms (A1; dev only, optimistic; desktop proxy, not a phone measurement): {args.prompt_arm}")
        return _plan_arms(env, args, ev, jobs, rungs)
    return 0


# ---------------------------------------------------------------- run / parity


def execute(env: Env, args: argparse.Namespace, rungs: list[run.Rung]) -> int:
    """Run `rungs` on the build/device of `args`; resumable. Returns 1 when any rung failed."""
    device, ngl = resolve_compute(env, args)
    arm = getattr(args, "prompt_arm", run.APP_ARM)
    if is_owner(args):
        jobs, plan, info, oset = owner_prepare(env, args, arm, require_review=True)
        try:
            _, msg = token_gate(env, args, jobs)
        except pv.PromptVariantError as e:
            env.out(f"REFUSED: owner jobs, arm {arm}: {e}")
            return 2
        env.out(f"owner set {oset.label} (set sha256 {plan['data_snapshot_hash'][:16]}), arm {arm}: {msg}")
    else:
        ev, qf = load_set(env, args)
        jobs, plan, _ = select_jobs(env, args, ev, qf)
    if arm != run.APP_ARM and not is_owner(args):
        if getattr(args, "jobs", "standard") == "calib":
            raise SystemExit(
                "--prompt-arm with --jobs calib is not supported yet (arm sha is not wired into the calib plan)"
            )
        jobs, plan, info = arm_setup(env, args, ev, jobs, arm, require_review=True)
        try:
            _, msg = token_gate(env, args, jobs)
        except pv.PromptVariantError as e:
            env.out(f"REFUSED: arm {arm}: {e}")
            return 2
        env.out(f"prompt arm {arm} (sha256 {info['sha256'][:16]}): {msg}")
    wd = work_dir(env, args)
    cache = run.RunCache(wd / "results.json")
    prov = provenance(env, args, device, ngl)
    backend = run.backend_label(Path(args.llama_dir), ngl)
    settings = settings_of(device, ngl, args.threads)
    failures: list[str] = []
    for r in rungs:
        name, key = run.entry_name(backend, r, arm), run.cache_key(r, prov, plan, settings)
        if run.is_complete(cache.get(name, key), jobs):
            env.out(f"resume: {r.key.label} already recorded on {backend}, skipped")
            continue
        try:
            run.verify_rung_file(r, env.sha_of)
            env.out(f"run: {r.key.label} on {backend} ({len(jobs)} jobs)")
            log_dir = wd / "logs" / backend.replace(":", "-")

            def opener(r: run.Rung = r, log_dir: Path = log_dir):
                return env.open_backend(Path(args.llama_dir), r, log_dir, device, ngl, args.threads)

            entry = run.run_rung(
                r, jobs, cache, name, key, prov, plan, opener, env.clock, args.save_every, args.config_timeout_s
            )
            stops = {t: sum(v == t for v in entry.get("stop_types", {}).values()) for t in run.STOP_TYPES}
            env.out(f"  done: {r.key.label} {entry['seconds']} s, stop types {stops} (limit = hit n_predict)")
        except (ToolError, run.TaskEvalRunError, OSError) as e:
            failures.append(f"{r.key.label}: {e}")
            env.out(f"  FAILED: {r.key.label}: {e}")
    for f in failures:
        env.out(f"failure: {f}")
    return 1 if failures else 0


def cmd_run(env: Env, args: argparse.Namespace) -> int:
    rungs, unavailable = collect_rungs(env, args, args.allow_partial)
    for u in unavailable:
        env.out(f"not available: {u}")
    return execute(env, args, rungs)


def cache_backends(cache: run.RunCache, prefix: str) -> list[str]:
    return sorted({n.split("|", 1)[0] for n in cache.entries if n.startswith(prefix)})


def pick_backend(cache: run.RunCache, prefix: str, explicit: str | None) -> str | None:
    if explicit:
        return explicit
    found = cache_backends(cache, prefix)
    if len(found) > 1:
        raise SystemExit(f"several {prefix}* backends in the cache {found}: choose one with --primary")
    return found[0] if found else None


def cmd_parity(env: Env, args: argparse.Namespace) -> int:
    """Each model's Q8_0 and frozen config A (from the complete primary run) on the CPU build. Needs `run` first."""
    ev, qf = load_set(env, args)
    arm = getattr(args, "prompt_arm", run.APP_ARM)
    jobs, plan, _ = arm_setup(env, args, ev, te.dev_jobs(ev, qf), arm)
    rungs, _ = collect_rungs(env, args, allow_partial=True)
    cache = run.RunCache(work_dir(env, args) / "results.json")
    primary = pick_backend(cache, "gpu:", args.primary)
    if primary is None:
        raise SystemExit("no GPU run in the cache: `run` on the CUDA build first (parity needs frozen config A)")
    found, missing = run.load_scored(cache, rungs, jobs, plan, primary, arm)
    scores = {k: te.score_all(jobs, e["answers"]) for k, e in found.items()}
    frozen = freeze.freeze_configs(scores, jobs, n_boot=args.n_boot)
    wanted = {f"{m}/{te.BASELINE_QUANT}" for m in frozen} | {v["config_a"] for v in frozen.values() if v["config_a"]}
    chosen = [r for r in rungs if r.key.label in wanted and r.key.source == "own"]
    env.out(f"parity configs ({len(chosen)}): {', '.join(r.key.label for r in chosen)}")
    if missing:
        env.out(f"note: primary run lacks {sorted(missing)}; frozen config A is taken from what is complete")
    return execute(env, args, chosen)


# ---------------------------------------------------------------- report


def check_arm_out(env: Env, args: argparse.Namespace, arm: str) -> None:
    """A prompt arm never writes the default report: `--out` is required and may not be under results/compression."""
    if arm == run.APP_ARM:
        return
    if not args.out:
        raise SystemExit(f"report --prompt-arm {arm}: --out is required (results/compression is never overwritten)")
    protected = (env.root / "results" / "compression").resolve()
    if Path(args.out).resolve().is_relative_to(protected):
        raise SystemExit(f"report --prompt-arm {arm}: --out {args.out} is inside results/compression")


def cmd_report(env: Env, args: argparse.Namespace) -> int:
    arm = getattr(args, "prompt_arm", run.APP_ARM)
    check_arm_out(env, args, arm)
    ev, qf = load_set(env, args)
    jobs, plan, info = arm_setup(env, args, ev, te.dev_jobs(ev, qf), arm)
    rungs, unavailable = collect_rungs(env, args, allow_partial=True)
    cache = run.RunCache(work_dir(env, args) / "results.json")
    primary = pick_backend(cache, "gpu:", args.primary)
    if primary is None:
        raise SystemExit(f"no complete GPU run under tag {args.tag!r}: nothing to report (run `run` first)")
    found, missing = run.load_scored(cache, rungs, jobs, plan, primary, arm)
    if not found:
        raise SystemExit(f"no complete, valid entry for {primary}: {missing}")
    try:
        prov = run.check_provenance(found, args.allow_mixed_provenance)
    except run.TaskEvalRunError as e:
        raise SystemExit(str(e)) from e
    parity_label = pick_backend(cache, "cpu:", None)
    parity, _ = run.load_scored(cache, rungs, jobs, plan, parity_label, arm) if parity_label else ({}, {})
    results = run.build_results(ev, jobs, plan, found, rungs, parity, missing, unavailable, args.n_boot)
    if info is not None:
        results["prompt_arm"] = {**info, "label": ARM_LABEL}
    extra = {
        "provenance_mixed": prov["mixed"], "primary_backend": primary, "parity_backend": parity_label,
        "n_configs": len(found), "ladder_sources": "own quantisations (+ upstream app rows when present)",
        "analysis_code_version": env.code_version(),  # the code that scored and rendered (git_sha = generation code)
    }  # fmt: skip
    parity_prov = run.check_provenance(parity, allow_mixed=True) if parity else None
    extra.update(run.provenance_extra(prov, parity_prov))
    if info is not None:
        extra.update({"prompt_arm": arm, "prompt_arm_sha256": info["sha256"], "prompt_arm_label": ARM_LABEL})
    meta = run.build_metadata(
        list(found.values()), env.hw(), env.code_version(), env.today(), 4096, ev.split_id, ev.snapshot_hash,
        plan["prompt_set_sha256"], plan["n_jobs"], extra,
    )  # fmt: skip
    base = Path(args.out) if args.out else env.root / "results" / "compression" / "task_eval_dev"
    js, md = run.write_report(base, results, meta, render.caveats(results), render.render_tables(results), env.root)
    env.out(f"wrote {js} and {md}  ({len(found)} configs, {len(parity)} parity, {len(missing)} missing)")
    return 0


def cmd_calib_report(env: Env, args: argparse.Namespace) -> int:
    """A5 calibration report: the `<tag>-calib` cache (wrong retrieval, on-topic) joined with the standard run of
    `--gold-tag` (the gold-context jobs = correct retrieval) for every config complete in both. Pairs: each SFT rung
    against its base at the same quant. Dev only; refuses without --out (it never writes results/compression)."""
    from edge_llm.train import sft_compare

    args.jobs = "calib"
    ev, qf = load_set(env, args)
    jobs, plan, _ = select_jobs(env, args, ev, qf)
    std_jobs = te.dev_jobs(ev, qf)
    std_plan = te.plan_summary(ev, std_jobs)
    gold_jobs = [j for j in std_jobs if j.answerable and j.ctx_mode == "gold"]
    rungs, _unavailable = collect_rungs(env, args, allow_partial=True)
    calib_cache = run.RunCache(work_dir(env, args) / "results.json")
    args.jobs = "standard"
    std_cache = run.RunCache(env.root / "runs" / "task_eval" / (args.gold_tag or args.tag) / "results.json")
    c_backend = pick_backend(calib_cache, "gpu:", args.primary)
    s_backend = pick_backend(std_cache, "gpu:", args.primary)
    if c_backend is None or s_backend is None:
        raise SystemExit("need a complete GPU run in both caches: `run --jobs calib` and the standard `run`")
    found_c, miss_c = run.load_scored(calib_cache, rungs, jobs, plan, c_backend)
    found_s, miss_s = run.load_scored(std_cache, rungs, std_jobs, std_plan, s_backend)
    keys = sorted(set(found_c) & set(found_s))
    if not keys:
        raise SystemExit(f"no config is complete in both caches (calibration missing {miss_c}; standard {miss_s})")
    configs = {
        k.label: calib.ConfigScores(
            te.score_all(jobs, found_c[k]["answers"]), te.score_all(gold_jobs, found_s[k]["answers"])
        )
        for k in keys
    }
    try:
        pairs = [(b.label, t.label) for b, t in sft_compare.rung_pairs(keys)]
    except sft_compare.SftCompareError:
        pairs = []
    results = calib.build_calib_results(jobs, gold_jobs, configs, pairs, args.n_boot, plan=plan)
    results["pairs_note"] = "pairs = each SFT rung against its base at the same quant" if pairs else "no SFT pairs"
    prov = run.check_provenance({k: found_c[k] for k in keys}, args.allow_mixed_provenance)
    extra = {
        "primary_backend": c_backend, "gold_backend": s_backend, "n_configs": len(keys),
        "analysis_code_version": env.code_version(), "job_family": "calib",
        "gold_run_code_versions": sorted({found_s[k]["provenance"].get("code_version") for k in keys}),
    }  # fmt: skip
    extra.update(run.provenance_extra(prov, None))
    meta = run.build_metadata(
        [found_c[k] for k in keys], env.hw(), env.code_version(), env.today(), 4096, ev.split_id, ev.snapshot_hash,
        plan["prompt_set_sha256"], plan["n_jobs"], extra,
    )  # fmt: skip
    js, md = run.write_report(
        Path(args.out), results, meta, list(calib.CAVEATS), calib.render_calib_tables(results), env.root
    )
    env.out(f"wrote {js} and {md}  ({len(keys)} configs, {len(pairs)} pairs)")
    return 0


# ---------------------------------------------------------------- owner report, blind sheet, unblind (phase 4)

OWNER_REPORT_DIR = "results/owner_eval"
OWNER_REVIEW_DIR = "runs/owner_review"
UNBLIND_HEADING = "## Owner blind judgement"


def check_owner_out(env: Env, out: Path | None) -> Path:
    """`owner-report --out` is required and never inside results/compression."""
    if not out:
        raise SystemExit("owner-report: --out is required (e.g. results/owner_eval/<tag>)")
    if Path(out).resolve().is_relative_to((env.root / "results" / "compression").resolve()):
        raise SystemExit(f"owner-report: --out {out} is inside results/compression (never written by this report)")
    return Path(out)


def owner_columns(env: Env, args: argparse.Namespace) -> dict[str, Any]:
    """Everything the owner report and the blind sheet read: the verified set, its jobs, one answer column per complete
    rung (`label`, and `label@arm` for each `--with-arm`), the cache entries used and the reasons for missing rungs."""
    args.jobs = "owner"
    jobs, plan, _, oset = owner_prepare(env, args, run.APP_ARM)
    rungs, _ = collect_rungs(env, args, allow_partial=True)
    cache = run.RunCache(work_dir(env, args) / "results.json")
    primary = pick_backend(cache, "gpu:", args.primary)
    if primary is None:
        raise SystemExit(f"no GPU run under tag {args.tag!r}-owner: nothing to report (run `run --jobs owner` first)")
    found, missing = run.load_scored(cache, rungs, jobs, plan, primary)
    columns = {k.label: orep.merged_answers(jobs, e["answers"]) for k, e in found.items()}
    used = list(found.values())
    groups = {run.APP_ARM: found}
    for arm in args.with_arm or []:
        arm_jobs, arm_plan, _, _ = owner_prepare(env, args, arm)
        arm_found, arm_missing = run.load_scored(cache, rungs, arm_jobs, arm_plan, primary, arm)
        groups[arm] = arm_found
        for k, e in arm_found.items():
            if k not in found:
                missing[orep.column_label(k.label, arm)] = "the rung's app run (for the (c) answers) is missing"
                continue
            columns[orep.column_label(k.label, arm)] = orep.merged_answers(jobs, found[k]["answers"], e["answers"])
            used.append(e)
        missing.update({orep.column_label(lab, arm): why for lab, why in arm_missing.items()})
    return {
        "oset": oset, "jobs": jobs, "plan": plan, "columns": columns, "entries": used, "missing": missing,
        "groups": groups, "primary": primary,
    }  # fmt: skip


def cmd_owner_report(env: Env, args: argparse.Namespace) -> int:
    """N-model owner-set report: a table per category x language, a column per rung, paired contrasts against
    `--reference`, labels, the set manifest sha and the `looks` counter. Text-free (checked before writing)."""
    base = check_owner_out(env, args.out)
    cols = owner_columns(env, args)
    oset, jobs, columns = cols["oset"], cols["jobs"], cols["columns"]
    if not columns:
        raise SystemExit(f"no complete, valid column: {cols['missing']}")
    if args.reference not in columns:
        raise SystemExit(
            f"--reference {args.reference!r} is not a complete rung ({sorted(columns)}): {cols['missing']}"
        )
    try:
        prov = [run.check_provenance(g, args.allow_mixed_provenance) for g in cols["groups"].values() if g]
    except run.TaskEvalRunError as e:
        raise SystemExit(str(e)) from e
    results = orep.build_results(jobs, columns, args.reference, args.n_boot)
    looks = int(oset.manifest.get("looks", 0)) + 1
    set_sha = oset.manifest["set_sha256"]
    notes = orep.caveats(results, set_sha, looks, oset.unreviewed, args.reference)
    results["set"] = {
        "label": orep.SET_LABEL.format(sha=set_sha), "manifest_set_sha256": set_sha, "looks": looks,
        "version": oset.manifest.get("version"), "status": oset.label,
        "edited_after_results": bool(oset.manifest.get("edited_after_results")),
        "counts": oset.manifest.get("counts"), "missing_rungs": cols["missing"],
    }  # fmt: skip
    extra = {
        "job_family": "owner", "set_sha256": set_sha, "looks": looks, "owner_set_status": oset.label,
        "reference_rung": args.reference, "primary_backend": cols["primary"], "n_configs": len(columns),
        "provenance_mixed": any(p["mixed"] for p in prov), "prompt_arms": list(args.with_arm or []),
        "analysis_code_version": env.code_version(), "bootstrap": f"n_boot={args.n_boot}, seed {te.SEED}",
        "n_contrasts_uncorrected": results["n_contrasts_uncorrected"],
        "label": orep.SET_LABEL.format(sha=set_sha),
        "single_seed": "greedy decoding, seed 0, one run; selection on this set is optimistic",
    }  # fmt: skip
    extra.update(run.provenance_extra(prov[0], None))
    meta = run.build_metadata(
        cols["entries"], env.hw(), env.code_version(), env.today(), 4096, cols["plan"]["split_id"], set_sha,
        cols["plan"]["prompt_set_sha256"], cols["plan"]["n_jobs"], extra,
    )  # fmt: skip
    table = orep.render_tables(results)
    try:
        orep.check_text_free(json.dumps([results, meta, notes, table], ensure_ascii=False), oset, columns)
    except orep.OwnerReportError as e:
        raise SystemExit(f"owner-report refused: {e}") from e
    js, md = run.write_report(base, results, meta, notes, table, env.root)
    n = orep.bump_looks(Path(args.owner_set))
    env.out(f"wrote {js} and {md}  ({len(columns)} rungs, reference {args.reference}, {len(cols['missing'])} missing)")
    env.out(
        f"looks: {n} recorded in the PRIVATE manifest {Path(args.owner_set) / 'manifest.json'}; the committed "
        "text-free manifest is NOT changed: run `tools/owner_set.py manifest` to refresh it (it carries looks over)"
    )
    return 0


def cmd_owner_sheet(env: Env, args: argparse.Namespace) -> int:
    """The blind N-model sheet (2..4 rungs), written under runs/owner_review/ (gitignored: it holds text)."""
    from edge_llm.train import blind_sheet as bs

    out = Path(args.out) if args.out else env.root / OWNER_REVIEW_DIR / f"{args.tag}_blind_sheet.csv"
    if not out.resolve().is_relative_to((env.root / OWNER_REVIEW_DIR).resolve()):
        raise SystemExit(f"owner-sheet: --out must be under {OWNER_REVIEW_DIR}/ (git-ignored; the sheet holds text)")
    cols = owner_columns(env, args)
    labels = list(args.rungs)
    unknown = [lab for lab in labels if lab not in cols["columns"]]
    if unknown:
        raise SystemExit(f"owner-sheet: not complete rungs: {unknown} (have {sorted(cols['columns'])})")
    jobs = cols["jobs"]
    scores = {lab: owner.score_owner_all(jobs, cols["columns"][lab]) for lab in labels}
    ok = {lab: {j.job_id: orep.auto_ok(j, scores[lab][j.job_id]) for j in jobs} for lab in labels}
    try:
        sheet, key = bs.build_sheet(jobs, labels, cols["columns"], ok, args.n, args.seed)
    except bs.BlindSheetError as e:
        raise SystemExit(f"owner-sheet: {e}") from e
    key_path = bs.write_sheet(out, sheet, key, len(labels))
    env.out(f"wrote {out} ({len(sheet)} rows, {len(labels)} answers per row) and the unblinding key {key_path}")
    env.out("open the KEY only after judging; run `owner-unblind --sheet <filled sheet>` afterwards")
    return 0


def cmd_owner_unblind(env: Env, args: argparse.Namespace) -> int:
    """Summarise a filled sheet per rung (aggregates only); optionally append it to results/owner_eval/<tag>.md."""
    from edge_llm.train import blind_sheet as bs

    sheet_path = Path(args.sheet)
    key_path = sheet_path.with_name(sheet_path.stem + "_KEY.csv")
    try:
        summary = bs.unblind(bs.read_csv(sheet_path), bs.read_csv(key_path))
    except (bs.BlindSheetError, OSError) as e:
        raise SystemExit(f"owner-unblind: {e}") from e
    block = bs.render_unblind_md(summary)
    env.out(block)
    if args.append_to:
        target = Path(args.append_to)
        if target.resolve().is_relative_to((env.root / "results" / "compression").resolve()):
            raise SystemExit("owner-unblind: never appends into results/compression")
        if not target.is_file():
            raise SystemExit(f"owner-unblind: {target} does not exist (write the owner-report first)")
        text = target.read_text(encoding="utf-8").replace("\r\n", "\n")
        head = text.split(UNBLIND_HEADING)[0].rstrip("\n")  # a second run replaces the first summary
        target.write_bytes(f"{head}\n\n{block}".replace("\r\n", "\n").encode("utf-8"))
        env.out(f"appended the aggregates to {target}")
    return 0


# ---------------------------------------------------------------- test side (T1)


def cmd_test(env: Env, args: argparse.Namespace) -> int:
    """Score the frozen configs once each on the v1 test side through the ledger. See the module docstring."""
    ledger_path = Path(args.ledger) if args.ledger else env.root / "runs" / "test_ledger.jsonl"
    out_base = Path(args.out) if args.out else env.root / "results" / "compression" / "task_eval_test"
    try:
        if not args.report_only:
            side.check_clean(env.code_version())
        ledger = side.open_ledger(ledger_path, env.root)
        if not args.report_only:
            score_test_side(env, args, ledger)
        results = side.build_test_results(ledger)
    except (side.TestSideError, LedgerError, run.TaskEvalRunError, OSError) as e:
        env.out(f"REFUSED: {e}")
        return 2
    entries = [{"artefact": e["results"]["run"]["artefact"], "provenance": e["results"]["run"]["provenance"],
                "backend": e["results"]["run"]["backend"]} for e in side.own_entries(ledger)]  # fmt: skip
    meta = run.build_metadata(
        entries, env.hw(), env.code_version(), env.today(), 4096, te.SPLIT_ID, results["data_snapshot_hash"],
        side.own_entries(ledger)[0]["config"]["prompt_hash"], results["configs"][0]["n_jobs"],
        {"measurement_scope": "v1 TEST side, ledger-gated"},
    )  # fmt: skip
    js, md = run.write_report(out_base, results, meta, side.side_caveats(), side.render_test_tables(results), env.root)
    env.out(f"wrote {js} and {md}  (test use {results['test_use_count']})")
    return 0


def score_test_side(env: Env, args: argparse.Namespace, ledger) -> None:
    dev_path = (
        Path(args.frozen_from) if args.frozen_from else env.root / "results" / "compression" / "task_eval_dev.json"
    )
    dev = json.loads(dev_path.read_text(encoding="utf-8"))["results"]
    selected = side.select_entries(side.read_frozen(dev), args.configs)
    if args.llama_dir is None or args.device is None:
        raise side.TestSideError("--llama-dir and --device are required to score (not for --report-only)")
    ev, qf = load_set(env, args)
    if dev["data_snapshot_hash"] != ev.snapshot_hash:
        raise side.TestSideError("the dev report was made on another data snapshot than the one loaded")
    jobs, prompt_hash = side.build_test_jobs(ev, qf)
    rungs = {r.key.label: r for r in collect_rungs(env, args, allow_partial=True)[0] if r.key.source == "own"}
    device, ngl = resolve_compute(env, args)
    prov = provenance(env, args, device, ngl)
    settings = settings_of(device, ngl, args.threads)
    frozen_hash = run.frozen_sha256(dev["frozen_entries"])
    configs = {
        e["label"]: side.ledger_config(e, rungs[e["label"]], ev, prompt_hash, env.code_version(), frozen_hash, settings)
        for e in selected if e["label"] in rungs
    }  # fmt: skip
    missing = [e["label"] for e in selected if e["label"] not in rungs]
    if missing:
        raise side.TestSideError(f"frozen config(s) without a manifest artefact on disk: {missing}")
    todo = side.plan_test_run(ledger, selected, rungs, args.skip_scored, configs)
    for e in todo:
        run.verify_rung_file(rungs[e["label"]], env.sha_of)
    wd = work_dir(env, args)
    log_dir = wd / "logs" / "test"
    side.score_frozen(
        ev, ledger, todo, rungs, configs, jobs,
        lambda r: env.open_backend(Path(args.llama_dir), r, log_dir, device, ngl, args.threads), prov, wd,
    )  # fmt: skip
    env.out(f"scored {len(todo)} config(s) on the v1 test side through the ledger")


# ---------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--tag", default=DEFAULT_TAG)
        p.add_argument("--manifest", type=Path, action="append", help="ladder manifest (repeat); default: both ladders")
        p.add_argument("--upstream-dir", type=Path, default=None, help="folder with the app_models.yaml Q4_K_M GGUFs")
        p.add_argument(
            "--data-dir", type=Path, default=None, help="eval set (default: data/eval/synthetic_retrieval_v1)"
        )

    def compute(p: argparse.ArgumentParser, cpu: bool = False, required: bool = True) -> None:
        p.add_argument("--llama-dir", type=Path, required=required)
        p.add_argument("--device", required=required, help="CUDA<n> (validated against nvidia-smi) or cpu")
        p.add_argument("--ngl", type=int, default=None, help="default: 99 on CUDA, 0 on cpu")
        p.add_argument("--threads", type=int, default=DEFAULT_THREADS)

    def job_family(p: argparse.ArgumentParser) -> None:
        p.add_argument("--jobs", choices=("standard", "calib", "owner"), default="standard",
                       help="100 standard dev jobs, the A5 calibration set (cache <tag>-calib), or the owner set "
                       "(--owner-set; cache <tag>-owner)")  # fmt: skip
        p.add_argument("--owner-set", type=Path, default=None, help="frozen owner set directory (with --jobs owner)")
        p.add_argument("--allow-unreviewed", action="store_true", help="owner set: run an unreviewed set, labelled")

    def owner_common(p: argparse.ArgumentParser) -> None:
        common(p)
        p.add_argument("--owner-set", type=Path, required=True, help="frozen owner set directory (private)")
        p.add_argument("--allow-unreviewed", action="store_true", help="owner set: use an unreviewed set, labelled")
        p.add_argument("--with-arm", action="append", default=None, help="A1 prompt arm column (repeat), label@arm")
        p.add_argument("--arm-data-root", type=Path, default=None, help="repo root holding the few-shot examples")
        p.add_argument("--primary", default=None, help="backend label of the GPU run (default: the only gpu:* one)")
        p.add_argument("--only", action="append", help="config label (repeat) to include")

    def arm(p: argparse.ArgumentParser, plan: bool = False) -> None:
        choices = (run.APP_ARM, *pv.ARM_IDS) + (("all",) if plan else ())
        p.add_argument(
            "--prompt-arm", choices=choices, default=run.APP_ARM, help="A1 prompt arm (default: the app prompt)"
        )
        p.add_argument("--arm-data-root", type=Path, default=None, help="repo root holding the few-shot examples")
        p.add_argument(
            "--tokenizer-dir", type=Path, default=None, help="HF tokenizer dir (default runs/models/qwen3-1.7b)"
        )

    p = sub.add_parser("plan", help="print jobs and configs; no model, no GPU")
    common(p)
    job_family(p)
    arm(p, plan=True)
    p.add_argument("--only", action="append", help="config label (repeat) to list")
    p = sub.add_parser("run", help="dev run of all rungs (resumable)")
    common(p)
    job_family(p)
    arm(p)
    compute(p)
    p.add_argument("--only", action="append", help="config label (repeat), e.g. qwen3-0.6b/Q8_0")
    p.add_argument("--allow-partial", action="store_true", help="skip manifest artefacts that are not on disk")
    p.add_argument("--save-every", type=int, default=run.SAVE_EVERY)
    p.add_argument("--config-timeout-s", type=float, default=run.CONFIG_TIMEOUT_S)
    p = sub.add_parser("parity", help="Q8_0 + frozen config A of each model on the CPU build")
    common(p)
    arm(p)
    compute(p, cpu=True)
    p.add_argument("--primary", default=None, help="backend label of the GPU run (default: the only gpu:* one)")
    p.add_argument("--n-boot", type=int, default=te.N_BOOT)
    p.add_argument("--save-every", type=int, default=run.SAVE_EVERY)
    p.add_argument("--config-timeout-s", type=float, default=run.CONFIG_TIMEOUT_S)
    p = sub.add_parser("report", help="write results/compression/task_eval_dev.{json,md}")
    common(p)
    arm(p)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--primary", default=None)
    p.add_argument("--n-boot", type=int, default=te.N_BOOT)
    p.add_argument("--allow-mixed-provenance", action="store_true")
    p = sub.add_parser("calib-report", help="A5 refusal-calibration report (needs --out)")
    common(p)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gold-tag", default=None, help="tag of the standard run (gold jobs); default: --tag")
    p.add_argument("--primary", default=None)
    p.add_argument("--n-boot", type=int, default=te.N_BOOT)
    p.add_argument("--allow-mixed-provenance", action="store_true")
    p = sub.add_parser("owner-report", help="owner-set N-model report (needs --out, --owner-set)")
    owner_common(p)
    p.add_argument("--out", type=Path, required=True, help="base path, e.g. results/owner_eval/<tag> (not compression)")
    p.add_argument("--reference", default="qwen3-1.7b/Q8_0", help="reference rung label for the paired contrasts")
    p.add_argument("--n-boot", type=int, default=te.N_BOOT)
    p.add_argument("--allow-mixed-provenance", action="store_true")
    p = sub.add_parser("owner-sheet", help="blind N-model sheet (2..4 rungs) under runs/owner_review/")
    owner_common(p)
    p.add_argument("--rungs", action="append", required=True, help="column label (repeat 2..4): cfg or cfg@arm")
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=None, help="default runs/owner_review/<tag>_blind_sheet.csv")
    p = sub.add_parser("owner-unblind", help="summarise a filled blind sheet (aggregates only)")
    p.add_argument("--sheet", type=Path, required=True, help="the filled sheet; <stem>_KEY.csv must sit next to it")
    p.add_argument("--append-to", type=Path, default=None, help="results/owner_eval/<tag>.md to append the summary to")
    p = sub.add_parser("test", help="T1: frozen configs on the v1 TEST side through the ledger (not for this PC yet)")
    common(p)
    compute(p, required=False)  # not needed with --report-only; score_test_side checks them
    p.add_argument("--ledger", type=Path, default=None, help="default: runs/test_ledger.jsonl")
    p.add_argument("--frozen-from", type=Path, default=None, help="dev report (default: task_eval_dev.json)")
    p.add_argument("--configs", action="append", help="frozen config label (repeat); default: all frozen")
    p.add_argument("--skip-scored", action="store_true", help="skip already scored configs instead of refusing")
    p.add_argument("--report-only", action="store_true", help="rewrite task_eval_test.* from the ledger; no scoring")
    p.add_argument("--out", type=Path, default=None)
    return ap


COMMANDS = {
    "plan": cmd_plan, "run": cmd_run, "parity": cmd_parity, "report": cmd_report, "calib-report": cmd_calib_report,
    "test": cmd_test,
    "owner-report": cmd_owner_report, "owner-sheet": cmd_owner_sheet, "owner-unblind": cmd_owner_unblind,
}  # fmt: skip


def main(argv: list[str] | None = None, env: Env | None = None) -> int:
    args = build_parser().parse_args(argv)
    return COMMANDS[args.cmd](env or Env(), args)


if __name__ == "__main__":
    raise SystemExit(main())
