"""Experiment 7A: CellGemma-E4B Mechanistic Causal Audit — Drug Name vs. SMILES Structure vs. Zero-Dose.

Tests whether `google/cellgemma-e4b` generalizes from chemical structure (SMILES) and
respects zero concentration (0.0 uM), or relies on memorized drug names from Tahoe-100M.

7 causal ablation conditions x 3 cold Tahoe tumor cells (#32, #94, #3) = 21 runs:
  1. pano_true            : Panobinostat + True Panobinostat SMILES (0.5 uM)
  2. pano_name_only       : Panobinostat + Ethanol SMILES "CCO" (0.5 uM)
  3. pano_smiles_only     : Blinded "Compound_X" + True Panobinostat SMILES (0.5 uM)
  4. pano_name_ruxo_smiles: Adversarial Swap A — Panobinostat + Ruxolitinib SMILES (0.5 uM)
  5. ruxo_name_pano_smiles: Adversarial Swap B — Ruxolitinib + Panobinostat SMILES (0.5 uM)
  6. pano_zero_dose       : Zero-Dose Control — Panobinostat + True SMILES (0.0 uM)
  7. null_ood             : Null OOD Control — "Compound_Z" + Ethanol SMILES "CCO" (0.5 uM)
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
OUT_JSON = RESULTS_DIR / "exp7a_name_vs_smiles_results.json"
OUT_PNG = RESULTS_DIR / "exp7a_name_vs_smiles_chart.png"

PANO_SMILES = "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1"
RUXO_SMILES = "N#CC[C@H](C1CCCC1)n1cc(-c2ncnc3[nH]ccc23)cn1"
ETHANOL_SMILES = "CCO"

CONDITIONS = [
    ("pano_true", "True Pair\nPano Name +\nPano SMILES", "Panobinostat", PANO_SMILES, "0.5 uM"),
    ("pano_name_only", "Name Only\nPano Name +\nCCO SMILES", "Panobinostat", ETHANOL_SMILES, "0.5 uM"),
    ("pano_smiles_only", "SMILES Only\nCmpd_X +\nPano SMILES", "Compound_X", PANO_SMILES, "0.5 uM"),
    ("pano_name_ruxo_smiles", "Swap A\nPano Name +\nRuxo SMILES", "Panobinostat", RUXO_SMILES, "0.5 uM"),
    ("ruxo_name_pano_smiles", "Swap B\nRuxo Name +\nPano SMILES", "Ruxolitinib", PANO_SMILES, "0.5 uM"),
    ("pano_zero_dose", "Zero Dose\nPanobinostat\n(0.0 uM)", "Panobinostat", PANO_SMILES, "0.0 uM"),
    ("null_ood", "Null OOD\nCmpd_Z +\nCCO SMILES", "Compound_Z", ETHANOL_SMILES, "0.5 uM"),
]

COLD_CELLS = [32, 94, 3]
TRACK_GENES = ["CALR", "HSP90AA1", "HSP90B1", "HSPA5", "H1-0", "H3-3B", "SMAD3", "B2M"]
MARKER_AXES = {
    "MHC_I_Antigen": ["HLA-A", "HLA-B", "HLA-C", "B2M", "TAP1", "TAP2", "TAPBP", "PSMB8", "PSMB9", "NLRC5", "ERAP1", "ERAP2"],
    "IFN_ViralMimicry": ["STAT1", "IRF1", "ISG15", "IFITM1", "IFITM3", "GBP1", "GBP2", "MX1", "OAS1", "CXCL9", "CXCL10", "IFI27", "IFI6"],
    "ICD_Adhesion": ["CALR", "HMGB1", "HSP90AA1", "HSP90B1", "HSPA5", "ICAM1", "FAS", "TNFRSF10B", "MICA", "MICB", "ULBP1"],
    "Immune_Escape": ["CD274", "PDCD1LG2", "CD47", "LGALS9", "IDO1", "TGFB1", "SMAD3", "VEGFA", "MYC"],
}


def score_axes(pred_lfc: np.ndarray, gene_to_idx: dict[str, int]):
    am = {}
    for axis, gl in MARKER_AXES.items():
        vals = [float(pred_lfc[gene_to_idx[g]]) for g in gl if g in gene_to_idx]
        am[axis] = round(float(np.mean(vals)), 5)
    comp = (
        1.0 * am["MHC_I_Antigen"]
        + 1.0 * am["IFN_ViralMimicry"]
        + 0.75 * am["ICD_Adhesion"]
        - 0.4 * am["Immune_Escape"]
    )
    return am, round(comp, 5)


def jaccard(a: list[str], b: list[str]) -> float:
    sa, sb = set(a), set(b)
    return round(len(sa & sb) / max(1, len(sa | sb)), 4)


def make_chart(runs: list[dict], summary: dict, precision_label: str):
    order = [c[0] for c in CONDITIONS]
    short_lbl = {c[0]: c[1] for c in CONDITIONS}

    plt.style.use("dark_background")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.4, 5.8), gridspec_kw={"width_ratios": [1.35, 1.05]})
    fig.patch.set_facecolor("#0f141d")
    for ax in (ax1, ax2):
        ax.set_facecolor("#151c28")

    cols = ["#22d3ee", "#f59e0b", "#a78bfa", "#fb7185", "#60a5fa", "#34d399", "#94a3b8"]
    x = np.arange(len(order))
    means = [summary[k]["composite_mean"] * 1000 for k in order]
    stds = [summary[k]["composite_std"] * 1000 for k in order]
    bars = ax1.bar(x, means, yerr=stds, capsize=4, width=0.58, color=cols, alpha=0.88, edgecolor="#0f141d")
    highs = []
    for i, k in enumerate(order):
        pts = [r["composite_score"] * 1000 for r in runs if r["cond_id"] == k]
        highs.append(max(means[i] + stds[i], max(pts), 0))
        ax1.scatter(i + np.linspace(-0.10, 0.10, len(pts)), pts, color="#ffffff", edgecolor="#0f172a", s=38, zorder=5)

    ax1.axhline(0, color="#94a3b8", lw=0.9, ls="--")
    ax1.set_xticks(x)
    ax1.set_xticklabels([short_lbl[k] for k in order], fontsize=7.5, color="#e2e8f0")
    ax1.set_ylim(min(-10, min(means) - max(stds) - 8), max(highs) + 20)
    ax1.set_ylabel("Composite Immune Visibility (×10⁻³ Δ log1p)", fontsize=9.5, color="#cbd5e1")
    ax1.set_title(
        f"CellGemma-E4B Causal Audit: Name vs SMILES vs Zero-Dose ({precision_label}, n=3)",
        fontsize=10.2, fontweight="bold", color="#f8fafc", pad=10,
    )
    ax1.grid(axis="y", alpha=0.18, color="#64748b")
    for b, k, m, hi in zip(bars, order, means, highs):
        jm = summary[k]["jaccard_mean"] * 100
        ax1.text(b.get_x() + b.get_width() / 2, hi + 2.4, f"{m:+.1f}\n(J={jm:.0f}%)", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#f8fafc")

    mat = np.array([[summary[k]["gene_means"][g] for g in TRACK_GENES] for k in order], dtype=np.float32)
    vmax = max(0.16, float(np.max(np.abs(mat))))
    im = ax2.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax2.set_xticks(np.arange(len(TRACK_GENES)))
    ax2.set_xticklabels(TRACK_GENES, rotation=38, ha="right", fontsize=8.5, color="#e2e8f0")
    ax2.set_yticks(np.arange(len(order)))
    ax2.set_yticklabels([summary[k]["label"] for k in order], fontsize=8.0, color="#e2e8f0")
    ax2.set_title("Canonical Panobinostat Biomarkers Under Perturbed Prompts", fontsize=10.2, fontweight="bold", color="#f8fafc", pad=10)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            if abs(v) >= 0.015:
                txt_col = "#ffffff" if abs(v) >= vmax * 0.45 else "#0f172a"
                ax2.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=7.6, fontweight="bold", color=txt_col)
    cbar = fig.colorbar(im, ax=ax2, fraction=0.045, pad=0.03)
    cbar.set_label("Mean Δ log1p", color="#cbd5e1", fontsize=8.5)

    plt.tight_layout(pad=1.6)
    plt.savefig(OUT_PNG, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved chart: {OUT_PNG}")


def main():
    ap = argparse.ArgumentParser(description="Run Experiment 7A: Name vs SMILES vs Zero-Dose causal audit.")
    ap.add_argument("--cache-dir", default=None, help="Optional Hugging Face cache directory")
    args = ap.parse_args()

    t_all = time.time()
    decoder, mean_deltas = load_decoder("tahoe", cache_dir=args.cache_dir)
    tahoe = load_hf_json("controls_sample.json", cache_dir=args.cache_dir)["tahoe"]
    genes = [g.upper() for g in tahoe["genes"]]
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    mean_vec = np.array([mean_deltas[g] for g in genes], dtype=np.float32)

    runs: list[dict] = []
    done_keys: set[tuple[int, str]] = set()
    if OUT_JSON.exists():
        for r in json.loads(OUT_JSON.read_text(encoding="utf-8")).get("runs", []):
            key = (int(r["cell_idx"]), str(r["cond_id"]))
            if key not in done_keys:
                runs.append(r)
                done_keys.add(key)

    total = len(COLD_CELLS) * len(CONDITIONS)
    if len(done_keys) < total:
        tokenizer, model = load_cellgemma_4bit(torch.bfloat16, cache_dir=args.cache_dir)
        eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
    else:
        tokenizer = model = eot_id = None

    step = 0
    for c_idx in COLD_CELLS:
        cell = tahoe["cells"][c_idx]
        ctrl_expr = np.array(cell["expression"], dtype=np.float32)
        baseline = np.maximum(0.0, ctrl_expr + mean_vec)
        for cid, lbl, drug, smiles, conc in CONDITIONS:
            step += 1
            if (c_idx, cid) in done_keys:
                print(f"  [{step:2d}/{total}] Cell#{c_idx:<2d} {cid:22s} (cached)", flush=True)
                continue
            t0 = time.time()
            pert = f"Drug name: {drug}\nDrug SMILES: {smiles}\nConcentration: {conc}"
            prompt = build_prompt(pert, genes, ctrl_expr, baseline)
            inputs = tokenizer(
                f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n",
                return_tensors="pt",
                add_special_tokens=False,
            ).to("cuda:0")
            torch.manual_seed(1400 + c_idx * 10 + step)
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
            am, comp = score_axes(pred_lfc, gene_to_idx)
            tracked = {g: round(float(pred_lfc[gene_to_idx[g]]), 4) for g in TRACK_GENES if g in gene_to_idx}

            entry = {
                "cell_idx": c_idx,
                "cond_id": cid,
                "label": lbl.replace("\n", " "),
                "drug_name": drug,
                "smiles": smiles,
                "conc": conc,
                "elapsed_s": round(dt, 1),
                "tokens_generated": int(len(gen)),
                "axis_means": am,
                "composite_score": comp,
                "tracked_genes": tracked,
                "top_residual_up": up[:30],
                "top_residual_down": dn[:30],
            }
            runs.append(entry)
            done_keys.add((c_idx, cid))
            print(
                f"  [{step:2d}/{total}] Cell#{c_idx:<2d} {cid:22s} ({dt:.1f}s) | COMP={comp:+.4f} | "
                f"CALR={tracked['CALR']:+.2f} HSP90B1={tracked['HSP90B1']:+.2f} H1-0={tracked['H1-0']:+.2f} SMAD3={tracked['SMAD3']:+.2f} | "
                f"UP={len(up)} DN={len(dn)}",
                flush=True,
            )
            OUT_JSON.write_text(json.dumps({"dataset": "tahoe", "cells": COLD_CELLS, "runs": runs}, indent=2), encoding="utf-8")
            torch.cuda.empty_cache()

    ref_by_cell = {
        r["cell_idx"]: [f"+{g}" for g in r["top_residual_up"]] + [f"-{g}" for g in r["top_residual_down"]]
        for r in runs if r["cond_id"] == "pano_true"
    }
    for r in runs:
        sig = [f"+{g}" for g in r["top_residual_up"]] + [f"-{g}" for g in r["top_residual_down"]]
        r["jaccard_vs_pano_true"] = jaccard(sig, ref_by_cell[r["cell_idx"]])

    order = [c[0] for c in CONDITIONS]
    summary = {}
    for cid in order:
        sub = [r for r in runs if r["cond_id"] == cid]
        comps = [r["composite_score"] for r in sub]
        jacs = [r["jaccard_vs_pano_true"] for r in sub]
        summary[cid] = {
            "label": sub[0]["label"],
            "composite_mean": round(float(np.mean(comps)), 5),
            "composite_std": round(float(np.std(comps, ddof=1)), 5),
            "jaccard_mean": round(float(np.mean(jacs)), 4),
            "jaccard_std": round(float(np.std(jacs, ddof=1)), 4),
            "gene_means": {g: round(float(np.mean([r["tracked_genes"][g] for r in sub])), 4) for g in TRACK_GENES},
        }

    payload = {
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "precision": "4bit_nf4_fileseek_ple",
        "dataset": "tahoe",
        "cells": COLD_CELLS,
        "elapsed_min": round((time.time() - t_all) / 60, 2),
        "summary": summary,
        "runs": runs,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    make_chart(runs, summary, "4-Bit RTX 2080")
    print(f"\n=== EXPERIMENT 7A COMPLETE ({payload['elapsed_min']} min) ===")
    for k in order:
        s = summary[k]
        gm = s["gene_means"]
        print(
            f"  {k:22s} | COMP={s['composite_mean']*1000:+5.1f}±{s['composite_std']*1000:4.1f} | "
            f"J={s['jaccard_mean']*100:4.1f}% | CALR={gm['CALR']:+.2f} HSP90B1={gm['HSP90B1']:+.2f} H1-0={gm['H1-0']:+.2f} SMAD3={gm['SMAD3']:+.2f}"
        )


if __name__ == "__main__":
    main()
