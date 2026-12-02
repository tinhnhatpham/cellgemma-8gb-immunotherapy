"""
cellgemma_8gb.py — Run Google DeepMind's CellGemma (google/cellgemma-e4b) on an 8 GB Consumer GPU.

Why this exists:
  CellGemma-E4B has 42 transformer layers (~4.5B effective params) PLUS a 6.07 GB Per-Layer Embedding (PLE)
  lookup table (`model.embed_tokens_per_layer.weight`, shape [282240, 10752], BF16). Loading it naively
  requires ~18 GB VRAM (or hits Windows pagefile `os error 1455` / `MemoryError` on 16 GB RAM PCs).

How this solves it (zero accuracy loss on the PLE table):
  1. Streams all 664 non-PLE tensors one-by-one from `.safetensors` directly into 4-bit NF4 (`bitsandbytes`)
     on GPU (~3.50 GB base VRAM, ~5.60 GB peak VRAM) with zero `mmap` overhead (<200 MB loading RAM).
  2. Serves the 6.07 GB PLE table via `FileSeekScaledEmbedding` (direct `seek/readinto` of only active token
     rows — 21 KB/token — scaled by `sqrt(hidden_size_per_layer_input) = 16.0`), using 0 MB RAM and 0 MB VRAM.
  3. Runs native `bfloat16` compute (preventing Gemma 4 `float16` overflow) and supports the official Stage-2
     `ExpressionDecoder` MLPs (`tahoe`, `l1000`, `k562`, etc.).

Quickstart CLI:
  python cellgemma_8gb.py --drug Panobinostat \\
      --smiles "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1" \\
      --conc "0.5 uM" --cell-idx 32 --dataset tahoe
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

import bitsandbytes as bnb
import numpy as np
import safetensors.torch
import torch
from huggingface_hub import hf_hub_download, snapshot_download
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRotaryEmbedding

MODEL_ID = "google/cellgemma-e4b"

PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)


class FileSeekScaledEmbedding(nn.Module):
    """Zero-mmap, zero-RAM, zero-VRAM direct file-seek lookup for Gemma 4's 6.07 GB Per-Layer Embedding table."""

    def __init__(
        self,
        shard_path: Path,
        data_start_offset: int,
        num_embeddings: int,
        embedding_dim: int,
        embed_scale: float,
        out_dtype: torch.dtype = torch.bfloat16,
        out_device: str | torch.device = "cuda:0",
    ):
        super().__init__()
        self._fp = open(shard_path, "rb")
        self.data_start_offset = data_start_offset
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.row_bytes = embedding_dim * 2  # BF16 = 2 bytes/element
        self.embed_scale = float(embed_scale)
        self.out_dtype = out_dtype
        self.out_device = torch.device(out_device)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        shape = input_ids.shape
        flat_ids = input_ids.detach().cpu().reshape(-1).tolist()
        uniq_ids = list(dict.fromkeys(flat_ids))
        id_to_pos = {tid: idx for idx, tid in enumerate(uniq_ids)}
        buf = bytearray(len(uniq_ids) * self.row_bytes)
        mv = memoryview(buf)
        fp = self._fp
        base = self.data_start_offset
        rb = self.row_bytes
        for idx, tid in enumerate(uniq_ids):
            fp.seek(base + tid * rb)
            fp.readinto(mv[idx * rb : (idx + 1) * rb])
        uniq_u16 = np.frombuffer(buf, dtype=np.uint16).reshape(len(uniq_ids), self.embedding_dim)
        gather_idx = np.array([id_to_pos[tid] for tid in flat_ids], dtype=np.int64)
        rows = np.array(uniq_u16[gather_idx], copy=True).reshape(*shape, self.embedding_dim)
        t = torch.from_numpy(rows).view(torch.bfloat16)
        return t.to(device=self.out_device, dtype=self.out_dtype) * self.embed_scale


class ExpressionDecoder(nn.Module):
    """Official CellGemma Stage-2 MLP decoder mapping ranked +GENE/-GENE outputs to continuous expression."""

    def __init__(self, input_dim: int, hidden_dims: list[int], max_exp_arg: float = 88.0):
        super().__init__()
        self.input_dim = input_dim
        self.max_exp_arg = max_exp_arg
        self.bn0 = nn.BatchNorm1d(input_dim + 1)
        layers: list[nn.Module] = [self.bn0]
        d = input_dim + 1
        for h in hidden_dims:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

    def forward(self, features: torch.Tensor, control_expression: torch.Tensor) -> torch.Tensor:
        eps, ctrl = 1e-6, control_expression.view(-1, 1)
        x = self.mlp(torch.cat([features, ctrl], dim=1))
        ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
        exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
        neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
        return torch.where(x > 0, x, neg_delta) + eps


def _read_safetensors_header(shard_path: Path) -> tuple[int, dict]:
    with open(shard_path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
    return 8 + header_len, header


def _read_tensor_from_shard(fp, data_base: int, meta: dict) -> torch.Tensor:
    start, end = meta["data_offsets"]
    nbytes = end - start
    fp.seek(data_base + start)
    raw = bytearray(nbytes)
    nread = fp.readinto(raw)
    assert nread == nbytes, f"Short read: {nread} != {nbytes}"
    dt = meta["dtype"]
    shape = tuple(meta["shape"])
    if dt == "BF16":
        return torch.frombuffer(raw, dtype=torch.bfloat16).reshape(shape).clone()
    if dt == "F16":
        return torch.frombuffer(raw, dtype=torch.float16).reshape(shape).clone()
    if dt == "F32":
        return torch.frombuffer(raw, dtype=torch.float32).reshape(shape).clone()
    raise ValueError(f"Unsupported safetensors dtype: {dt}")


def _set_submodule_param(
    root: nn.Module,
    param_name: str,
    tensor: torch.Tensor,
    quantize_linear: bool,
    compute_dtype: torch.dtype,
    device: str = "cuda:0",
):
    parts = param_name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    leaf = parts[-1]

    if quantize_linear and isinstance(parent, nn.Linear) and leaf == "weight":
        grandparent = root
        for p in parts[:-2]:
            grandparent = getattr(grandparent, p)
        mod_name = parts[-2]
        has_bias = parent.bias is not None
        lin4 = bnb.nn.Linear4bit(
            parent.in_features,
            parent.out_features,
            bias=has_bias,
            compute_dtype=compute_dtype,
            compress_statistics=True,
            quant_type="nf4",
        )
        lin4.weight = bnb.nn.Params4bit(
            tensor.to(dtype=compute_dtype),
            requires_grad=False,
            compress_statistics=True,
            quant_type="nf4",
        ).to(device)
        if has_bias:
            lin4.bias = nn.Parameter(
                torch.zeros(parent.out_features, dtype=compute_dtype, device=device),
                requires_grad=False,
            )
        setattr(grandparent, mod_name, lin4)
    else:
        val = tensor.to(device=device, dtype=compute_dtype)
        if leaf in parent._buffers:
            parent._buffers[leaf] = val
        else:
            setattr(parent, leaf, nn.Parameter(val, requires_grad=False))


def ensure_model_snapshot(cache_dir: str | Path | None = None) -> Path:
    """Download only core CellGemma config, tokenizer, and safetensors shards if not already cached."""
    kwargs = {"cache_dir": str(cache_dir)} if cache_dir else {}
    snap = snapshot_download(
        MODEL_ID,
        allow_patterns=["config.json", "generation_config.json", "tokenizer*", "model*.safetensors", "model.safetensors.index.json"],
        **kwargs,
    )
    return Path(snap)


def load_cellgemma_4bit(
    compute_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda:0",
    cache_dir: str | Path | None = None,
):
    """Stream-load google/cellgemma-e4b into 4-bit NF4 (~3.5 GB VRAM) with zero-RAM FileSeek PLE."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not detected. Install a CUDA-enabled PyTorch wheel first.")

    snapshot_dir = ensure_model_snapshot(cache_dir=cache_dir)
    tokenizer = AutoTokenizer.from_pretrained(snapshot_dir, local_files_only=True)
    config = AutoConfig.from_pretrained(snapshot_dir, local_files_only=True)
    config.dtype = compute_dtype

    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, dtype=compute_dtype)

    index = json.loads((snapshot_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map: dict[str, str] = index["weight_map"]
    shards_to_keys: dict[str, list[str]] = {}
    for k, shard_name in weight_map.items():
        shards_to_keys.setdefault(shard_name, []).append(k)

    ple_key = "model.embed_tokens_per_layer.weight"
    ple_info: tuple[Path, int, tuple[int, int]] | None = None

    loaded = 0
    for shard_name, keys in shards_to_keys.items():
        shard_path = snapshot_dir / shard_name
        data_base, header = _read_safetensors_header(shard_path)
        with open(shard_path, "rb") as fp:
            for k in keys:
                meta = header[k]
                if k == ple_key:
                    start, _ = meta["data_offsets"]
                    ple_info = (shard_path, data_base + start, (meta["shape"][0], meta["shape"][1]))
                    continue
                t = _read_tensor_from_shard(fp, data_base, meta)
                is_quant_target = k.endswith(".weight") and ("layers." in k or "per_layer_model_projection" in k)
                _set_submodule_param(model, k, t, quantize_linear=is_quant_target, compute_dtype=compute_dtype, device=device)
                del t
                loaded += 1

    if config.tie_word_embeddings:
        model.lm_head.weight = model.model.embed_tokens.weight

    assert ple_info is not None, "Missing PLE tensor in safetensors index"
    ple_shard, ple_offset, (ple_vocab, ple_dim) = ple_info
    ple_scale = math.sqrt(config.hidden_size_per_layer_input)
    model.model.embed_tokens_per_layer = FileSeekScaledEmbedding(
        ple_shard, ple_offset, ple_vocab, ple_dim, embed_scale=ple_scale, out_dtype=compute_dtype, out_device=device
    )

    model.model.embed_tokens.embed_scale = torch.tensor(math.sqrt(config.hidden_size), dtype=compute_dtype, device=device)
    model.model.rotary_emb = Gemma4TextRotaryEmbedding(config, device=device)
    meta_left = [n for n, p in model.named_parameters() if p.device.type == "meta"] + [
        n for n, b in model.named_buffers() if b.device.type == "meta"
    ]
    assert not meta_left, f"Remaining meta tensors: {meta_left[:10]}"

    model.eval()
    torch.cuda.empty_cache()
    print(f"Loaded {loaded} tensors into 4-bit NF4 ({torch.cuda.memory_allocated()/1e9:.2f} GB VRAM) + zero-RAM FileSeek PLE.")
    return tokenizer, model


def load_hf_json(filename: str, cache_dir: str | Path | None = None):
    kwargs = {"cache_dir": str(cache_dir)} if cache_dir else {}
    with open(hf_hub_download(MODEL_ID, filename, **kwargs), encoding="utf-8") as f:
        return json.load(f)


def load_decoder(name: str = "tahoe", cache_dir: str | Path | None = None):
    kwargs = {"cache_dir": str(cache_dir)} if cache_dir else {}
    cfg = load_hf_json(f"decoders/{name}/config.json", cache_dir=cache_dir)
    decoder = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
    weights = hf_hub_download(MODEL_ID, f"decoders/{name}/model.safetensors", **kwargs)
    decoder.load_state_dict(safetensors.torch.load_file(weights))
    mean_deltas = {k.upper(): float(v) for k, v in load_hf_json(f"decoders/{name}/mean_delta_global.json", cache_dir=cache_dir).items()}
    return decoder.eval(), mean_deltas


def top_genes(v: np.ndarray, genes: list[str], k: int = 1000) -> str:
    ranked = [genes[i] for i in np.argsort(v)[::-1] if v[i] > 0]
    return " ".join(ranked[:k])


def build_prompt(perturbation_text: str, genes: list[str], ctrl_expr: np.ndarray, baseline: np.ndarray) -> str:
    return (
        f"{PREAMBLE}\n\n{perturbation_text}\n\n"
        f"Source: {top_genes(ctrl_expr, genes)}\n\n"
        f"Mean Global prediction: {top_genes(baseline, genes)}\n"
        "Target: "
    )


def parse_genes(text: str, gene_to_idx: dict[str, int]) -> tuple[list[str], list[str]]:
    tokens = text.split()
    up = [t[1:].upper() for t in tokens if t.startswith("+")]
    down = [t[1:].upper() for t in tokens if t.startswith("-")]
    seen_u: set[str] = set()
    seen_d: set[str] = set()
    up_clean = [g for g in up if g in gene_to_idx and not (g in seen_u or seen_u.add(g))]
    down_clean = [g for g in down if g in gene_to_idx and not (g in seen_d or seen_d.add(g))]
    return up_clean, down_clean


def reconstruct_expression(
    text: str,
    genes: list[str],
    gene_to_idx: dict[str, int],
    ctrl_expr: np.ndarray,
    baseline: np.ndarray,
    decoder: ExpressionDecoder,
) -> tuple[list[str], list[str], np.ndarray, np.ndarray]:
    up, down = parse_genes(text, gene_to_idx)
    residual_vec = np.zeros_like(baseline)
    if up or down:
        task_oh = [0.0] * 7 + [1.0]
        feats, ctrl_vals, idxs = [], [], []
        for is_up, g_list in ((1.0, up), (0.0, down)):
            for rank, g in enumerate(g_list):
                idx = gene_to_idx[g]
                feats.append([is_up, float(rank), float(len(up)), float(len(down))] + task_oh)
                ctrl_vals.append(float(baseline[idx]))
                idxs.append(idx)
        with torch.no_grad():
            deltas = decoder(
                torch.tensor(feats, dtype=torch.float32),
                torch.tensor(ctrl_vals, dtype=torch.float32),
            )
        residual_vec[idxs] = deltas.cpu().numpy().flatten()
    pred_expr = baseline + residual_vec
    pred_lfc = pred_expr - ctrl_expr
    return up, down, pred_expr, pred_lfc


OFFICIAL_DECODERS = (
    "dong",
    "emeraldbay",
    "hepg2",
    "jurkat",
    "k562",
    "l1000",
    "norman",
    "parse",
    "rpe1",
    "sciplex",
    "tahoe",
    "tisch",
    "vcc",
)


def main():
    ap = argparse.ArgumentParser(
        prog="cellgemma-8gb",
        description="Run google/cellgemma-e4b on an 8 GB consumer GPU (3.5 GB base VRAM, bit-exact FileSeek PLE).",
    )
    ap.add_argument("--drug", default=None, help="Drug name (default: Panobinostat if no --knockdown/--cytokine given)")
    ap.add_argument("--smiles", default=None, help="Canonical SMILES string (required when using --drug)")
    ap.add_argument("--conc", default="0.5 uM", help="Drug concentration with units (avoid 0.0 uM; use null SMILES instead)")
    ap.add_argument("--knockdown", nargs="+", default=None, help="One or more gene symbols for CRISPRi knockdown (e.g. --knockdown HDAC1 HDAC6)")
    ap.add_argument("--cytokine", default=None, help="Optional cytokine gene symbol (e.g. --cytokine IFNG)")
    ap.add_argument("--dataset", default="tahoe", help="Official CellGemma decoder name (default: tahoe; see --list-decoders)")
    ap.add_argument("--cell-idx", type=int, default=32, help="Control cell index from controls_sample.json (for tahoe/k562)")
    ap.add_argument("--control-json", default=None, help="Optional custom JSON file with {'genes': [...], 'expression': [...]} for any decoder")
    ap.add_argument("--max-tokens", type=int, default=420, help="Max residual DEG tokens to generate")
    ap.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature (0 for greedy)")
    ap.add_argument("--seed", type=int, default=42, help="Random seed")
    ap.add_argument("--cache-dir", default=None, help="Optional Hugging Face cache directory")
    ap.add_argument("--output", default=None, help="Optional path to save structured JSON prediction output")
    ap.add_argument("--list-decoders", action="store_true", help="List all 13 official google/cellgemma-e4b decoders and exit")
    args = ap.parse_args()

    if args.list_decoders:
        print("Official google/cellgemma-e4b ExpressionDecoders (13):")
        for name in OFFICIAL_DECODERS:
            sample_tag = " (included in controls_sample.json)" if name in ("tahoe", "k562") else " (pass --control-json)"
            print(f"  - {name}{sample_tag}")
        return

    # Build perturbation text cleanly for drug, CRISPRi knockdown, cytokine, or combinations
    pert_blocks: list[str] = []
    if args.knockdown or args.cytokine:
        kg = load_hf_json("kg_sentences.json", cache_dir=args.cache_dir)
        if args.cytokine:
            ck = args.cytokine.upper()
            desc = kg.get(ck, ck).strip()
            pert_blocks.append(f"Cytokine: {desc}")
        if args.knockdown:
            for gene in args.knockdown:
                g = gene.upper()
                desc = kg.get(g, g).strip()
                pert_blocks.append(f"Gene knockdown: {desc}")

    if args.drug or args.smiles or not pert_blocks:
        drug = args.drug or "Panobinostat"
        smiles = args.smiles or "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1"
        if args.conc.strip().startswith("0.0 ") or args.conc.strip() == "0 uM":
            print(
                "[Warning] Concentration '0.0 uM' can leak low-dose priming in CellGemma (Exp 7A). "
                "For a true vehicle null control, use an inert SMILES (e.g. --smiles CCO).",
                file=sys.stderr,
            )
        pert_blocks.append(f"Drug name: {drug}\nDrug SMILES: {smiles}\nConcentration: {args.conc}")

    pert = "\n".join(pert_blocks)

    t0 = time.time()
    decoder, mean_deltas = load_decoder(args.dataset, cache_dir=args.cache_dir)
    if args.control_json:
        custom = json.loads(Path(args.control_json).read_text(encoding="utf-8"))
        genes = [g.upper() for g in custom["genes"]]
        ctrl_expr = np.array(custom["expression"], dtype=np.float32)
    else:
        controls_all = load_hf_json("controls_sample.json", cache_dir=args.cache_dir)
        if args.dataset not in controls_all:
            raise SystemExit(
                f"Dataset '{args.dataset}' is not in controls_sample.json (available: {list(controls_all.keys())}). "
                "Provide your own cell vector via --control-json."
            )
        controls = controls_all[args.dataset]
        genes = [g.upper() for g in controls["genes"]]
        ctrl_expr = np.array(controls["cells"][args.cell_idx]["expression"], dtype=np.float32)

    gene_to_idx = {g: i for i, g in enumerate(genes)}
    mean_vec = np.array([mean_deltas.get(g, 0.0) for g in genes], dtype=np.float32)
    baseline = np.maximum(0.0, ctrl_expr + mean_vec)

    tokenizer, model = load_cellgemma_4bit(torch.bfloat16, cache_dir=args.cache_dir)
    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")

    prompt = build_prompt(pert, genes, ctrl_expr, baseline)
    inputs = tokenizer(f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n", return_tensors="pt", add_special_tokens=False).to("cuda:0")

    t1 = time.time()
    torch.manual_seed(args.seed)
    gen_kwargs = {
        "max_new_tokens": args.max_tokens,
        "do_sample": args.temperature > 0,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": [tokenizer.eos_token_id, eot_id],
    }
    if args.temperature > 0:
        gen_kwargs["temperature"] = args.temperature
    with torch.no_grad():
        out = model.generate(**inputs, **gen_kwargs)
    gen_tokens = out[0, inputs["input_ids"].shape[1] :]
    text = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
    up, down, _, pred_lfc = reconstruct_expression(text, genes, gene_to_idx, ctrl_expr, baseline, decoder)

    elapsed = round(time.time() - t1, 2)
    peak_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    top_idx = np.argsort(pred_lfc)[::-1][:15]
    bot_idx = np.argsort(pred_lfc)[:15]
    top_lfc = [(genes[i], round(float(pred_lfc[i]), 4)) for i in top_idx]
    bot_lfc = [(genes[i], round(float(pred_lfc[i]), 4)) for i in bot_idx]

    print(f"\nDone in {elapsed:.1f}s ({len(gen_tokens)} tokens) | Total {time.time()-t0:.1f}s | Peak VRAM {peak_gb:.2f} GB")
    print(f"Top 15 UP residual:   {up[:15]}")
    print(f"Top 15 DOWN residual: {down[:15]}")
    print("Top 10 reconstructed Δ log1p (UP):  ", top_lfc[:10])
    print("Top 10 reconstructed Δ log1p (DOWN):", bot_lfc[:10])

    if args.output:
        payload = {
            "dataset": args.dataset,
            "cell_idx": args.cell_idx if not args.control_json else None,
            "perturbation": pert,
            "elapsed_s": elapsed,
            "peak_vram_gb": peak_gb,
            "tokens_generated": int(len(gen_tokens)),
            "top_residual_up": up[:50],
            "top_residual_down": down[:50],
            "top_lfc_up": top_lfc,
            "top_lfc_down": bot_lfc,
        }
        Path(args.output).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved JSON output to {args.output}")


if __name__ == "__main__":
    main()
