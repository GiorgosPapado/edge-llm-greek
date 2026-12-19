"""Embedders for the P4 study: registry, pooling, injected encoders, ONNX export and INT8 quantisation.

Nothing heavy is imported at module import time (torch, transformers, onnxruntime load inside the functions that
need them), so ``import edge_llm.rag.embedders`` is free and ``make test`` needs no weights, network or extras.

Safety rules baked in: models load from a LOCAL directory only (``local_files_only=True``), ``trust_remote_code`` is
always False, and nothing is downloaded here (``download_model`` pins ``revision=`` and is the only network call).

An *encoder* is ``texts -> (hidden, mask)`` with hidden ``[B, T, H]`` float32 and mask ``[B, T]``. Pooling and L2
normalisation are done here in numpy for every backend, so torch / ONNX fp32 / ONNX INT8 differ only in the encoder.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_REGISTRY = ROOT / "data" / "registry" / "embedders.yaml"
POOLINGS = ("mean", "cls")

Encoder = Callable[[list[str]], tuple[np.ndarray, np.ndarray]]


@dataclass(frozen=True)
class EmbedderSpec:
    """One registry row. Rows with a ``status`` other than ``evaluated`` carry no loadable fields."""

    id: str
    repo: str
    revision: str
    status: str
    licence_status: str
    pooling: str = "mean"
    query_prefix: str = ""
    passage_prefix: str = ""
    max_length: int = 512
    dim: int = 0

    @property
    def evaluated(self) -> bool:
        return self.status == "evaluated"


def load_specs(path: Path = DEFAULT_REGISTRY) -> dict[str, EmbedderSpec]:
    """Read the registry; refuses an unknown pooling mode and a licence status other than 'unverified'/'verified'."""
    rows = yaml.safe_load(Path(path).read_text(encoding="utf-8"))["rows"]
    specs: dict[str, EmbedderSpec] = {}
    for r in rows:
        spec = EmbedderSpec(
            id=r["id"], repo=r["repo"], revision=str(r["revision"]), status=str(r["status"]),
            licence_status=r["licence_status"], pooling=r.get("pooling", "mean"),
            query_prefix=r.get("query_prefix", ""), passage_prefix=r.get("passage_prefix", ""),
            max_length=int(r.get("max_length", 512)), dim=int(r.get("dim", 0)),
        )  # fmt: skip
        if spec.pooling not in POOLINGS:
            raise ValueError(f"{spec.id}: pooling must be one of {POOLINGS}")
        if spec.licence_status not in ("unverified", "verified"):
            raise ValueError(f"{spec.id}: bad licence_status {spec.licence_status!r}")
        if spec.id in specs:
            raise ValueError(f"duplicate embedder id {spec.id}")
        specs[spec.id] = spec
    return specs


def resolve_device() -> str:
    """Device resolver: this study is CPU only (a phone has no CUDA). Never returns anything else."""
    return "cpu"


def pool(hidden: np.ndarray, mask: np.ndarray, mode: str) -> np.ndarray:
    """Mean over unmasked tokens, or the first token (CLS). hidden [B,T,H], mask [B,T] -> [B,H]."""
    if hidden.ndim != 3 or mask.shape != hidden.shape[:2]:
        raise ValueError(f"shape mismatch: hidden {hidden.shape}, mask {mask.shape}")
    if mode == "cls":
        return hidden[:, 0, :].astype(np.float32)
    if mode == "mean":
        m = mask.astype(np.float32)[:, :, None]
        return ((hidden * m).sum(axis=1) / np.maximum(m.sum(axis=1), 1e-9)).astype(np.float32)
    raise ValueError(f"pooling must be one of {POOLINGS}")


def l2_normalise(m: np.ndarray) -> np.ndarray:
    """Unit-length rows (zero rows stay zero)."""
    m = np.asarray(m, dtype=np.float32)
    n = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.where(n == 0, 1.0, n)


class TextEmbedder:
    """Prefix + encode + pool + normalise, in batches. Callable as a plain ``Embedder`` (query role).

    ``embed_passages`` is for corpus chunks, ``embed_queries`` (and ``__call__``) for questions. The corpus must be
    built with the passage role or retrieval quality silently drops for prefix models such as e5.
    """

    def __init__(
        self, encoder: Encoder, pooling: str = "mean", query_prefix: str = "", passage_prefix: str = "",
        batch_size: int = 16,
    ) -> None:
        if pooling not in POOLINGS:
            raise ValueError(f"pooling must be one of {POOLINGS}")
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self.encoder = encoder
        self.pooling = pooling
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix
        self.batch_size = batch_size

    def _embed(self, texts: Sequence[str], prefix: str) -> np.ndarray:
        out: list[np.ndarray] = []
        items = [prefix + t for t in texts]
        for i in range(0, len(items), self.batch_size):
            hidden, mask = self.encoder(items[i : i + self.batch_size])
            out.append(l2_normalise(pool(np.asarray(hidden), np.asarray(mask), self.pooling)))
        if not out:
            return np.zeros((0, 0), dtype=np.float32)
        return np.concatenate(out, axis=0)

    def embed_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self._embed(texts, self.query_prefix)

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        return self._embed(texts, self.passage_prefix)

    def __call__(self, texts: list[str]) -> np.ndarray:
        return self.embed_queries(texts)


def embedder_from_spec(spec: EmbedderSpec, encoder: Encoder, batch_size: int = 16) -> TextEmbedder:
    """Wire an encoder to the registry row's pooling and prefixes."""
    return TextEmbedder(encoder, spec.pooling, spec.query_prefix, spec.passage_prefix, batch_size)


# --- download (the only network call; pinned) ---------------------------------------------------------------------

DOWNLOAD_PATTERNS = (
    "config.json", "model.safetensors", "pytorch_model.bin", "tokenizer.json", "tokenizer_config.json",
    "special_tokens_map.json", "sentencepiece.bpe.model", "1_Pooling/config.json", "modules.json",
)  # fmt: skip


def download_model(spec: EmbedderSpec, dest: Path) -> Path:
    """Download the files in DOWNLOAD_PATTERNS from huggingface.co at the pinned revision. No token is passed."""
    if not spec.evaluated:
        raise ValueError(f"{spec.id} is not evaluable: {spec.status}")
    from huggingface_hub import snapshot_download

    snapshot_download(
        spec.repo, revision=spec.revision, local_dir=str(dest), allow_patterns=list(DOWNLOAD_PATTERNS),
        token=False, etag_timeout=30,
    )
    return dest


# --- encoders -----------------------------------------------------------------------------------------------------


def _load_tokenizer(model_dir: Path):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False)


def torch_encoder(model_dir: Path, max_length: int = 512, threads: int = 4) -> Encoder:
    """fp32 PyTorch encoder (CPU). Built-in architecture only; weights come from the local directory."""
    import torch
    from transformers import AutoModel

    torch.set_num_threads(threads)
    device = resolve_device()
    tok = _load_tokenizer(model_dir)
    model = AutoModel.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False).to(device).eval()

    def encode(texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        batch = tok(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        with torch.inference_mode():
            hidden = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).last_hidden_state
        return hidden.numpy(), batch["attention_mask"].numpy()

    return encode


def onnx_encoder(onnx_path: Path, model_dir: Path, max_length: int = 512, threads: int = 4) -> Encoder:
    """ONNX Runtime CPU encoder (fp32 or INT8 file). The tokenizer comes from ``model_dir``."""
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
    tok = _load_tokenizer(model_dir)

    def encode(texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        batch = tok(texts, padding=True, truncation=True, max_length=max_length, return_tensors="np")
        ids = batch["input_ids"].astype(np.int64)
        mask = batch["attention_mask"].astype(np.int64)
        (hidden,) = sess.run(["last_hidden_state"], {"input_ids": ids, "attention_mask": mask})
        return hidden, mask

    return encode


# --- ONNX export, INT8 quantisation, sizes, parity ------------------------------------------------------------------


def export_onnx(model_dir: Path, out_path: Path, max_length: int = 512) -> Path:
    """Export the encoder (last_hidden_state only; pooling stays in numpy) with dynamic batch and sequence axes."""
    import torch
    from transformers import AutoModel

    tok = _load_tokenizer(model_dir)
    model = AutoModel.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False).eval()

    class Wrapper(torch.nn.Module):
        def __init__(self, inner: torch.nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, input_ids, attention_mask):
            return self.inner(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state

    sample = tok(
        ["Δείγμα κειμένου για εξαγωγή.", "A second, longer sample sentence for the export trace."],
        padding=True, truncation=True, max_length=max_length, return_tensors="pt",
    )  # fmt: skip
    out_path.parent.mkdir(parents=True, exist_ok=True)
    axes = {
        "input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"},
        "last_hidden_state": {0: "batch", 1: "seq"},
    }  # fmt: skip
    with torch.inference_mode():
        torch.onnx.export(
            Wrapper(model), (sample["input_ids"], sample["attention_mask"]), str(out_path),
            input_names=["input_ids", "attention_mask"], output_names=["last_hidden_state"],
            dynamic_axes=axes, opset_version=17, dynamo=False,
        )  # fmt: skip
    return out_path


def quantize_int8(src: Path, dst: Path) -> Path:
    """ONNX Runtime dynamic INT8 quantisation of weights (QInt8). Large models use the external-data format."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    external = model_bytes(src) > 1_500_000_000
    dst.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(str(src), str(dst), weight_type=QuantType.QInt8, use_external_data_format=external)
    return dst


def model_bytes(onnx_path: Path) -> int:
    """Size of an ONNX model: every file in its folder (external-data sidecars included). One model per folder."""
    return sum(f.stat().st_size for f in Path(onnx_path).parent.iterdir() if f.is_file())


def cosine_parity(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Row-wise cosine between two embedding matrices of the same texts: mean, min and the per-row list."""
    a, b = l2_normalise(a), l2_normalise(b)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch {a.shape} vs {b.shape}")
    cos = (a * b).sum(axis=1)
    return {"mean": float(cos.mean()), "min": float(cos.min()), "n": int(cos.size)}
