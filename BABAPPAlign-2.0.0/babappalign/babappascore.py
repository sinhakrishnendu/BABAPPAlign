"""BABAPPAScore: ESM-2 residue embeddings and the learned residue-residue scorer."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import os
from pathlib import Path
from typing import Callable, Dict, Tuple

import numpy as np
import torch

from babappalign.devices import DEVICE_CHOICES, resolve_device
from babappalign.pairwise_model import PairwiseScorer
from babappalign.weights import DownloadProblem, ensure_scorer, get_cache_dir

ESM2_MODEL = "facebook/esm2_t33_650M_UR50D"
WINDOW, OVERLAP = 1022, 128  # ESM-2 reads at most 1022 residues at once; longer sequences use overlapping windows
CACHE_LIMIT = 2 * 1024**3  # bytes of cached embeddings to keep

_esm2: Dict[str, Tuple[object, torch.nn.Module]] = {}


# --------------------------------------------------------------- embeddings

def esm2_is_cached() -> bool:
    from huggingface_hub import try_to_load_from_cache

    return any(
        isinstance(try_to_load_from_cache(ESM2_MODEL, name), str) for name in ("model.safetensors", "pytorch_model.bin")
    )


def load_esm2(device: torch.device):
    """Tokenizer and ESM-2 model. Downloads 2.5 GB from Hugging Face the first time, then works offline."""
    if str(device) not in _esm2:
        from transformers import AutoModel, AutoTokenizer
        from transformers.utils import logging

        logging.set_verbosity_error()
        local = esm2_is_cached()
        if local:
            logging.disable_progress_bar()
        try:
            try:
                tokenizer = AutoTokenizer.from_pretrained(ESM2_MODEL, local_files_only=local)
                model = AutoModel.from_pretrained(ESM2_MODEL, local_files_only=local, add_pooling_layer=False)
            except (OSError, ValueError):
                if not local:
                    raise
                tokenizer = AutoTokenizer.from_pretrained(ESM2_MODEL)  # the cache was incomplete
                model = AutoModel.from_pretrained(ESM2_MODEL, add_pooling_layer=False)
        except (OSError, ValueError) as exc:
            raise DownloadProblem(
                f"The ESM-2 language model (2.5 GB) could not be downloaded from huggingface.co/{ESM2_MODEL}.\n"
                "Check the internet connection and free disk space, then run: babappalign setup\n"
                "On a computer without internet, run 'babappalign setup' elsewhere and copy ~/.cache/huggingface\n"
                f"and ~/.cache/babappalign across.\nReason: {str(exc).splitlines()[0]}"
            ) from exc
        _esm2.clear()
        _esm2[str(device)] = (tokenizer, model.float().to(device).eval())
    return _esm2[str(device)]


def _window_starts(length: int) -> list:
    starts = [0]
    while starts[-1] + WINDOW < length:
        starts.append(min(starts[-1] + WINDOW - OVERLAP, length - WINDOW))
    return starts


def embed_sequence(seq: str, device: torch.device) -> torch.Tensor:
    """ESM-2 embedding of every residue (length x 1280), on the CPU."""
    tokenizer, model = load_esm2(device)
    seq = seq.replace("J", "X")  # ESM-2 has no symbol for leucine-or-isoleucine
    total = torch.zeros((len(seq), model.config.hidden_size))
    counts = torch.zeros((len(seq), 1))
    for start in _window_starts(len(seq)):
        part = seq[start:start + WINDOW]
        inputs = {k: v.to(device) for k, v in tokenizer(part, return_tensors="pt").items()}
        with torch.inference_mode():
            hidden = model(**inputs).last_hidden_state[0, 1:-1].float().cpu()
        if hidden.shape[0] != len(part):
            raise RuntimeError(f"ESM-2 returned {hidden.shape[0]} embeddings for {len(part)} residues.")
        if len(part) == len(seq):
            return hidden.clone()
        total[start:start + len(part)] += hidden
        counts[start:start + len(part)] += 1.0
    return total / counts


def _trim_cache(folder: Path) -> None:
    files = sorted(((f.stat().st_mtime, f.stat().st_size, f) for f in folder.glob("*.npy")), reverse=True)
    kept = 0
    for _, size, path in files:
        kept += size
        if kept > CACHE_LIMIT:
            path.unlink(missing_ok=True)


def embed_all(seqs, device: torch.device, progress: Callable[[int, int], None] | None = None) -> list:
    """Embeddings of all sequences, reusing the ones computed in earlier runs."""
    folder = get_cache_dir("embeddings")
    out, fresh = [], 0
    for k, seq in enumerate(seqs, 1):
        path = folder / f"esm2_t33_650M_{hashlib.sha1(seq.encode()).hexdigest()}.npy"
        embedding = None
        with contextlib.suppress(OSError, ValueError, EOFError):
            stored = np.load(path)
            if stored.shape == (len(seq), 1280):
                embedding = torch.from_numpy(stored)
                os.utime(path)
        if embedding is None:
            embedding = embed_sequence(seq, device)
            fresh += 1
            with contextlib.suppress(OSError):  # a full disk must not stop the alignment
                partial = path.with_name(f"{path.name}.{os.getpid()}.part")
                with open(partial, "wb") as handle:
                    np.save(handle, embedding.numpy())
                os.replace(partial, path)
        out.append(embedding)
        if progress:
            progress(k, len(seqs))
    if fresh:
        with contextlib.suppress(OSError):
            _trim_cache(folder)
    return out


# ------------------------------------------------------------------- scorer

def safe_load_model(model_path=None, device="cpu") -> PairwiseScorer:
    """Load BABAPPAScore. Without a path, the verified published weights are used (downloaded once)."""
    path = ensure_scorer() if model_path is None else Path(model_path)
    state = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model = PairwiseScorer()
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def batched_score(model, A: torch.Tensor, B: torch.Tensor, device: torch.device, batch: int | None = None) -> np.ndarray:
    """Scores of every row of A against every row of B, as a (len(A), len(B)) array."""
    A, B = A.to(device), B.to(device)
    m, n = A.shape[0], B.shape[0]
    if m == 0 or n == 0:
        return np.zeros((m, n))
    batch = batch or (4096 if torch.device(device).type == "cpu" else 16384)
    rows = max(1, batch // n)
    parts = []
    with torch.inference_mode():
        for start in range(0, m, rows):
            a = A[start:start + rows]
            left = a.unsqueeze(1).expand(-1, n, -1).reshape(-1, a.shape[1])
            right = B.unsqueeze(0).expand(a.shape[0], -1, -1).reshape(-1, B.shape[1])
            parts.append(model(left, right).view(a.shape[0], n))
    return torch.cat(parts).cpu().numpy().astype(float)


# ---------------------------------------------------------------------- CLI

def cli():
    p = argparse.ArgumentParser(description="BABAPPAScore: learned residue-residue score matrix of two proteins")
    p.add_argument("--seqA", required=True, help="FASTA file with the first protein")
    p.add_argument("--seqB", required=True, help="FASTA file with the second protein")
    p.add_argument("--model", default=None, help="scorer weights (default: the published ones)")
    p.add_argument("--device", choices=DEVICE_CHOICES, default="auto")
    p.add_argument("--batch", type=int, default=None, help="residue pairs per batch")
    p.add_argument("--matrix", default=None, help="save the matrix to this .npy file")
    args = p.parse_args()

    from babappalign.sequences import InputProblem, parse_fasta, prepare, read_text

    try:
        seqs = [prepare(*parse_fasta(read_text(f)), mode="protein").proteins[0] for f in (args.seqA, args.seqB)]
        device = resolve_device(args.device)
        print(f"[BABAPPAScore] Using device: {device}")
        a, b = (embed_sequence(s, device) for s in seqs)
        matrix = batched_score(safe_load_model(args.model, device), a, b, device, args.batch)
    except (InputProblem, DownloadProblem) as exc:
        raise SystemExit(f"[BABAPPAScore] {exc}")
    print(f"[done] Score matrix shape: {matrix.shape}")
    if args.matrix:
        np.save(args.matrix, matrix)


if __name__ == "__main__":
    cli()
