"""Experiment 7B: Cross-Decoder 4-Bit NF4 vs Native 16-Bit BF16 CRISPRi Fidelity Benchmark (K562).

Replicates Experiment 6B's exact 18 K562 CRISPRi knockdowns (HDAC6, HDAC1, HDAC2, HDAC3,
HDAC1+HDAC6 Dual KD, and MYC positive control across K562 cells #0, #1, #2) locally on an
8 GB consumer GPU using `cellgemma_8gb.py` (4-bit NF4 + bit-exact FileSeek PLE) and
benchmarks quantization fidelity directly against Colab L4 Native 16-bit BF16 results
(`results/exp6b_crispr_hdac_results.json`).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cellgemma_8gb import (
    build_prompt,
    load_cellgemma_4bit,
    load_decoder,
    load_hf_json,
    reconstruct_expression,
)

RESULTS_DIR = ROOT / "results"
BF16_REF_JSON = RESULTS_DIR / "exp6b_crispr_hdac_results.json"
OUT_JSON = RESULTS_DIR / "exp7b_k562_4bit_vs_bf16_results.json"
OUT_PNG = RESULTS_DIR / "exp7b_k562_4bit_vs_bf16_chart.png"

CELL_INDICES = [0, 1, 2]
TRACK_GENES = ["CALR", "HSP90AA1", "HSP90B1", "HSPA5", "H1-0", "H3-3B", "SMAD3", "IRF1", "MYC", "HDAC1", "HDAC6"]
ICD_GENES = ["CALR", "HMGB1", "HSP90AA1", "HSP90B1", "HSPA5", "ICAM1", "FAS", "TNFRSF10B"]
ORDER = ["HDAC1_HDAC6_DKO", "HDAC6_KO", "HDAC1_KO", "HDAC2_KO", "HDAC3_KO", "MYC_KO"]


def jaccard(a: list[str], b: list[str]) -> float:
    sa, sb = set(a), set(b)
    return round(len(sa & sb) / max(1, len(sa | sb)), 4)


def build_benchmark_chart(summary_4bit: dict, bf16_data: dict, metrics: dict):
    bf16_sum = bf16_data["summary"]
    plt.style.use("dark_background")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 5.6), gridspec_kw={"width_ratios": [1.15, 1.15]})
    fig.patch.set_facecolor("#0f141d")
    for ax in (ax1, ax2):
        ax.set_facecolor("#151c28")

    # Panel A: Grouped bar comparison of ICD axis (4-Bit RTX 2080 vs Native BF16 L4)
    x = np.arange(len(ORDER))
    w = 0.36
    m4 = [summary_4bit[k]["icd_mean"] * 1000 for k in ORDER]
    s4 = [summary_4bit[k]["icd_std"] * 1000 for k in ORDER]
    m16 = [bf16_sum[k]["icd_mean"] * 1000 for k in ORDER]
    s16 = [bf16_sum[k]["icd_std"] * 1000 for k in ORDER]

    ax1.bar(x - w / 2, m4, yerr=s4, capsize=3, width=w, color="#22d3ee", alpha=0.88, label="4-Bit RTX 2080 (3.5 GB)")
    ax1.bar(x + w / 2, m16, yerr=s16, capsize=3, width=w, color="#f59e0b", alpha=0.88, label="Native 16-Bit L4 (15.4 GB)")
    ax1.axhline(0, color="#94a3b8", lw=0.9, ls="--")
    ax1.set_xticks(x)
    ax1.set_xticklabels(
        ["HDAC1+6\nDual KD", "HDAC6\nKD", "HDAC1\nKD", "HDAC2\nKD", "HDAC3\nKD", "MYC KD\n(Ctrl)"],
        fontsize=8.5, color="#e2e8f0",
    )
    ax1.set_ylabel("ICD / Chaperone Axis (×10⁻³ Δ log1p)", fontsize=9.5, color="#cbd5e1")
    ax1.set_title("Cross-Decoder Parity (K562 CRISPRi): 4-Bit vs Native BF16", fontsize=10.5, fontweight="bold", color="#f8fafc", pad=10)
    ax1.grid(axis="y", alpha=0.18, color="#64748b")
    ax1.legend(loc="lower right", frameon=True, facecolor="#0f141d", edgecolor="#334155", fontsize=8.5)

    # Panel B: Scatter of all 66 condition x gene mean shifts (4-Bit vs Native BF16)
    xs, ys, tags = [], [], []
    for k in ORDER:
        for g in TRACK_GENES:
            xs.append(bf16_sum[k]["gene_means"][g])
            ys.append(summary_4bit[k]["gene_means"][g])
            tags.append((k, g))
    xs_arr, ys_arr = np.array(xs), np.array(ys)
    lo, hi = min(xs_arr.min(), ys_arr.min()) - 0.03, max(xs_arr.max(), ys_arr.max()) + 0.03
    ax2.plot([lo, hi], [lo, hi], ls="--", lw=1.1, color="#94a3b8", label="Perfect Parity (y = x)")

    for vx, vy, (k, g) in zip(xs, ys, tags):
        is_ctrl = (k == "HDAC1_KO" and g == "HDAC1") or (k == "MYC_KO" and g == "MYC") or (k == "HDAC1_HDAC6_DKO" and g == "HDAC1")
        if is_ctrl:
            ax2.scatter(vx, vy, color="#f59e0b", edgecolor="#ffffff", s=72, zorder=6)
            lbl = f"{k.replace('_KO','').replace('_DKO','')}->{g}"
            ax2.annotate(lbl, (vx, vy), xytext=(6, -10 if g == "MYC" else 6), textcoords="offset points", fontsize=7.6, fontweight="bold", color="#fde68a")
        else:
            ax2.scatter(vx, vy, color="#22d3ee", alpha=0.72, edgecolor="#0f172a", s=34, zorder=4)

    ax2.set_xlim(lo, hi)
    ax2.set_ylim(lo, hi)
    ax2.set_xlabel("Native 16-Bit BF16 Mean Δ log1p (Colab L4)", fontsize=9.5, color="#cbd5e1")
    ax2.set_ylabel("4-Bit NF4 + FileSeek Mean Δ log1p (RTX 2080)", fontsize=9.5, color="#cbd5e1")
    ax2.set_title(
        f"Gene-Level Quantization Fidelity (n=66 pairs | r = {metrics['pearson_r']:.3f}, MAE = {metrics['mae']:.4f})",
        fontsize=10.2, fontweight="bold", color="#f8fafc", pad=10,
    )
    ax2.grid(alpha=0.18, color="#64748b")
    ax2.legend(loc="upper left", frameon=True, facecolor="#0f141d", edgecolor="#334155", fontsize=8.5)

    plt.tight_layout(pad=1.6)
    plt.savefig(OUT_PNG, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved chart: {OUT_PNG}")


def main():
    ap = argparse.ArgumentParser(description="Run Experiment 7B: K562 4-bit vs Native BF16 benchmark.")
    ap.add_argument("--cache-dir", default=None, help="Optional Hugging Face cache directory")
    args = ap.parse_args()

    t_all = time.time()
    decoder, mean_deltas = load_decoder("k562", cache_dir=args.cache_dir)
    k562 = load_hf_json("controls_sample.json", cache_dir=args.cache_dir)["k562"]
    kg = load_hf_json("kg_sentences.json", cache_dir=args.cache_dir)
    genes = [g.upper() for g in k562["genes"]]
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    mean_vec = np.array([mean_deltas[g] for g in genes], dtype=np.float32)

    conditions = [
        ("HDAC6_KO", "HDAC6 KD", f"Gene knockdown: {kg['HDAC6'].strip()}"),
        ("HDAC1_KO", "HDAC1 KD", f"Gene knockdown: {kg['HDAC1'].strip()}"),
        ("HDAC2_KO", "HDAC2 KD", f"Gene knockdown: {kg['HDAC2'].strip()}"),
        ("HDAC3_KO", "HDAC3 KD", f"Gene knockdown: {kg['HDAC3'].strip()}"),
        ("HDAC1_HDAC6_DKO", "HDAC1+HDAC6 Dual KD", f"Gene knockdown: {kg['HDAC1'].strip()}\nGene knockdown: {kg['HDAC6'].strip()}"),
        ("MYC_KO", "MYC KD (Ctrl)", f"Gene knockdown: {kg['MYC'].strip()}"),
    ]

    runs: list[dict] = []
    done_keys: set[tuple[int, str]] = set()
    if OUT_JSON.exists():
        for r in json.loads(OUT_JSON.read_text(encoding="utf-8")).get("runs_4bit", []):
            key = (int(r["cell_idx"]), str(r["cond_id"]))
            if key not in done_keys:
                runs.append(r)
                done_keys.add(key)

    if len(done_keys) < len(CELL_INDICES) * len(conditions):
        tokenizer, model = load_cellgemma_4bit(torch.bfloat16, cache_dir=args.cache_dir)
        eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
    else:
        tokenizer = model = eot_id = None

    step = 0
    total = len(CELL_INDICES) * len(conditions)
    for c_idx in CELL_INDICES:
        cell = k562["cells"][c_idx]
        ctrl_expr = np.array(cell["expression"], dtype=np.float32)
        baseline = np.maximum(0.0, ctrl_expr + mean_vec)
        for cid, lbl, pert in conditions:
            step += 1
            if (c_idx, cid) in done_keys:
                print(f"  [{step:2d}/{total}] K562#{c_idx} {lbl:20s} (cached)", flush=True)
                continue
            t0 = time.time()
            prompt = build_prompt(pert, genes, ctrl_expr, baseline)
            inputs = tokenizer(
                f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n",
                return_tensors="pt",
                add_special_tokens=False,
            ).to("cuda:0")
            torch.manual_seed(1200 + c_idx * 10 + step)
            with torch.no_grad():
                out = model.generate(
                    **inputs,
                    max_new_tokens=280,
                    do_sample=True,
                    temperature=0.7,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=[tokenizer.eos_token_id, eot_id],
                )
            gen = out[0, inputs["input_ids"].shape[1]:]
            dt = time.time() - t0
            text = tokenizer.decode(gen, skip_special_tokens=True).strip()
            up, dn, _, pred_lfc = reconstruct_expression(text, genes, gene_to_idx, ctrl_expr, baseline, decoder)
            icd = float(np.mean([pred_lfc[gene_to_idx[g]] for g in ICD_GENES if g in gene_to_idx]))
            tracked = {g: round(float(pred_lfc[gene_to_idx[g]]), 4) for g in TRACK_GENES if g in gene_to_idx}

            entry = {
                "cell_idx": c_idx,
                "cond_id": cid,
                "label": lbl,
                "elapsed_s": round(dt, 1),
                "tokens_generated": int(len(gen)),
                "icd_mean": round(icd, 5),
                "tracked_genes": tracked,
                "top_residual_up": up[:25],
                "top_residual_down": dn[:25],
            }
            runs.append(entry)
            done_keys.add((c_idx, cid))
            print(
                f"  [{step:2d}/{total}] K562#{c_idx} {lbl:20s} ({dt:.1f}s) | ICD={icd:+.4f} | "
                f"HDAC1={tracked['HDAC1']:+.2f} MYC={tracked['MYC']:+.2f} CALR={tracked['CALR']:+.2f} "
                f"HSP90B1={tracked['HSP90B1']:+.2f} | Top3 UP: {up[:3]}",
                flush=True,
            )
            OUT_JSON.write_text(json.dumps({"dataset": "k562", "runs_4bit": runs}, indent=2), encoding="utf-8")
            torch.cuda.empty_cache()

    summary_4bit = {}
    for cid, lbl, _ in conditions:
        sub = [r for r in runs if r["cond_id"] == cid]
        summary_4bit[cid] = {
            "label": lbl,
            "icd_mean": round(float(np.mean([r["icd_mean"] for r in sub])), 5),
            "icd_std": round(float(np.std([r["icd_mean"] for r in sub], ddof=1)), 5),
            "gene_means": {g: round(float(np.mean([r["tracked_genes"][g] for r in sub])), 4) for g in TRACK_GENES},
        }

    bf16_data = json.loads(BF16_REF_JSON.read_text(encoding="utf-8"))
    bf16_by_key = {(int(r["cell_idx"]), r["cond_id"]): r for r in bf16_data["runs"]}
    jacs = []
    for r in runs:
        ref = bf16_by_key[(int(r["cell_idx"]), r["cond_id"])]
        sig4 = [f"+{g}" for g in r["top_residual_up"]] + [f"-{g}" for g in r["top_residual_down"]]
        sig16 = [f"+{g}" for g in ref["top_residual_up"]] + [f"-{g}" for g in ref["top_residual_down"]]
        j = jaccard(sig4, sig16)
        r["jaccard_vs_bf16"] = j
        jacs.append(j)

    xs = [bf16_data["summary"][k]["gene_means"][g] for k in ORDER for g in TRACK_GENES]
    ys = [summary_4bit[k]["gene_means"][g] for k in ORDER for g in TRACK_GENES]
    pr, pp = stats.pearsonr(xs, ys)
    mae = float(np.mean(np.abs(np.array(xs) - np.array(ys))))
    metrics = {
        "n_gene_condition_pairs": len(xs),
        "pearson_r": round(float(pr), 4),
        "pearson_p": float(f"{pp:.3e}"),
        "mae": round(mae, 5),
        "mean_top25_jaccard": round(float(np.mean(jacs)), 4),
        "hdac1_kd_on_target_4bit": summary_4bit["HDAC1_KO"]["gene_means"]["HDAC1"],
        "hdac1_kd_on_target_bf16": bf16_data["summary"]["HDAC1_KO"]["gene_means"]["HDAC1"],
        "myc_kd_on_target_4bit": summary_4bit["MYC_KO"]["gene_means"]["MYC"],
        "myc_kd_on_target_bf16": bf16_data["summary"]["MYC_KO"]["gene_means"]["MYC"],
    }

    payload = {
        "gpu_4bit": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "gpu_bf16": bf16_data.get("gpu", "NVIDIA L4"),
        "dataset": "k562",
        "elapsed_min": round((time.time() - t_all) / 60, 2),
        "parity_metrics": metrics,
        "summary_4bit": summary_4bit,
        "runs_4bit": runs,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    build_benchmark_chart(summary_4bit, bf16_data, metrics)
    print("\n=== EXPERIMENT 7B COMPLETE ===")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
