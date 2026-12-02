import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from cellgemma_8gb import (
    load_hf_json,
    build_prompt,
    load_cellgemma_4bit,
    load_decoder,
    reconstruct_expression,
)

PANO_BLOCK = (
    "Drug name: Panobinostat\n"
    "Drug SMILES: Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1\n"
    "Concentration: 0.5 uM"
)
TRAM_BLOCK = (
    "Drug name: Trametinib\n"
    "Drug SMILES: CC(=O)Nc1cccc(-n2c(=O)n(C3CC3)c(=O)c3c(Nc4ccc(I)cc4F)n(C)c(=O)c(C)c32)c1\n"
    "Concentration: 0.5 uM"
)
RUXO_BLOCK = (
    "Drug name: Ruxolitinib\n"
    "Drug SMILES: N#CC[C@H](C1CCCC1)n1cc(-c2ncnc3[nH]ccc23)cn1\n"
    "Concentration: 0.5 uM"
)

CONDITIONS = [
    {"id": "panobinostat", "label": "Panobinostat", "pert": PANO_BLOCK},
    {"id": "trametinib", "label": "Trametinib", "pert": TRAM_BLOCK},
    {"id": "combo", "label": "Pano + Tram Combo", "pert": f"{PANO_BLOCK}\n{TRAM_BLOCK}"},
    {"id": "ruxolitinib", "label": "Ruxolitinib (Ctrl)", "pert": RUXO_BLOCK},
]

# Top 3 most immune-cold tumor cells in Tahoe-100M controls_sample.json (lowest baseline MHC-I)
COLD_CELL_INDICES = [32, 94, 3]

MARKER_AXES = {
    "MHC_I_Antigen": [
        "HLA-A", "HLA-B", "HLA-C", "B2M", "TAP1", "TAP2", "TAPBP",
        "PSMB8", "PSMB9", "NLRC5", "ERAP1", "ERAP2",
    ],
    "IFN_ViralMimicry": [
        "STAT1", "IRF1", "ISG15", "IFITM1", "IFITM3", "GBP1", "GBP2",
        "MX1", "OAS1", "CXCL9", "CXCL10", "IFI27", "IFI6",
    ],
    "ICD_Adhesion": [
        "CALR", "HMGB1", "HSP90AA1", "HSP90B1", "HSPA5", "ICAM1",
        "FAS", "TNFRSF10B", "MICA", "MICB", "ULBP1",
    ],
    "Checkpoint_Escape": [
        "CD274", "CD47", "TGFB1", "VEGFA", "MYC", "SMAD3",
    ],
}

OUT_DIR = ROOT / "results"
OUT_DIR.mkdir(exist_ok=True)
OUT_JSON = OUT_DIR / "combo_synergy_results.json"


def score_axes(pred_lfc: np.ndarray, gene_to_idx: dict[str, int]) -> tuple[dict[str, float], dict[str, dict[str, float]], float]:
    axis_means: dict[str, float] = {}
    axis_genes: dict[str, dict[str, float]] = {}
    for axis, glist in MARKER_AXES.items():
        vals = {g: round(float(pred_lfc[gene_to_idx[g]]), 4) for g in glist if g in gene_to_idx}
        axis_genes[axis] = vals
        axis_means[axis] = round(float(np.mean(list(vals.values()))) if vals else 0.0, 5)
    escape_bad = [axis_genes["Checkpoint_Escape"].get(g, 0.0) for g in ("CD47", "TGFB1", "VEGFA", "MYC", "SMAD3")]
    escape_mean = float(np.mean(escape_bad)) if escape_bad else 0.0
    composite = (
        1.5 * axis_means["MHC_I_Antigen"]
        + 1.2 * axis_means["IFN_ViralMimicry"]
        + 1.0 * axis_means["ICD_Adhesion"]
        - 0.4 * escape_mean
    )
    return axis_means, axis_genes, round(composite, 5)


def make_combo_chart(runs: list[dict], summary: dict):
    cond_order = ["combo", "panobinostat", "trametinib", "ruxolitinib"]
    cond_labels = {
        "combo": "Panobinostat +\nTrametinib Combo",
        "panobinostat": "Panobinostat\n(HDACi alone)",
        "trametinib": "Trametinib\n(MEKi alone)",
        "ruxolitinib": "Ruxolitinib\n(Neg. Ctrl)",
    }
    colors = {
        "combo": "#f59e0b",
        "panobinostat": "#22d3ee",
        "trametinib": "#60a5fa",
        "ruxolitinib": "#f87171",
    }

    plt.style.use("dark_background")
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.6), gridspec_kw={"width_ratios": [1.1, 1.15, 1.25]})
    fig.patch.set_facecolor("#0f141d")
    for ax in (ax1, ax2, ax3):
        ax.set_facecolor("#151c28")

    # Panel 1: Composite score across 3 independent immune-cold tumor cells (mean ± SD + per-cell dots)
    x = np.arange(len(cond_order))
    means = [summary[c]["composite_mean"] * 1000 for c in cond_order]
    stds = [summary[c]["composite_std"] * 1000 for c in cond_order]
    bars = ax1.bar(x, means, yerr=stds, capsize=5, color=[colors[c] for c in cond_order], alpha=0.88, width=0.58, edgecolor="#0f141d", error_kw={"ecolor": "#e2e8f0", "lw": 1.3})
    for i, c in enumerate(cond_order):
        pts = [r["composite_score"] * 1000 for r in runs if r["cond_id"] == c]
        jitter = np.linspace(-0.12, 0.12, len(pts))
        ax1.scatter(i + jitter, pts, color="#ffffff", edgecolor="#0f172a", s=44, zorder=5)
    ax1.axhline(0, color="#94a3b8", lw=0.9, ls="--")
    ax1.set_xticks(x)
    ax1.set_xticklabels([cond_labels[c] for c in cond_order], fontsize=8.5, color="#e2e8f0")
    ax1.set_ylabel("Composite Immune Visibility (×10⁻³ Δ log1p)", fontsize=9.5, color="#cbd5e1")
    ax1.set_title("3-Cell Replication (Cells #32, #94, #3)", fontsize=11, fontweight="bold", color="#f8fafc", pad=10)
    ax1.grid(axis="y", alpha=0.18, color="#64748b")
    for bar, m, s in zip(bars, means, stds):
        ax1.text(bar.get_x() + bar.get_width() / 2, m + s + 2.0, f"{m:+.1f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#f8fafc")

    # Panel 2: Grouped Axis Breakdown (MHC-I vs IFN vs ICD vs Escape)
    axes_keys = ["MHC_I_Antigen", "IFN_ViralMimicry", "ICD_Adhesion", "Checkpoint_Escape"]
    axes_nice = ["MHC-I\nAntigen", "IFN / Viral\nMimicry", "ICD / Eat-Me\nChaperones", "Escape /\nSMAD3 (↓ good)"]
    gx = np.arange(len(axes_keys))
    w = 0.19
    for k_idx, c in enumerate(cond_order):
        vals = [summary[c]["axis_means"][ak] * 1000 for ak in axes_keys]
        ax2.bar(gx + (k_idx - 1.5) * w, vals, width=w, color=colors[c], label=cond_labels[c].replace("\n", " "), edgecolor="#0f141d")
    ax2.axhline(0, color="#94a3b8", lw=0.9, ls="--")
    ax2.set_xticks(gx)
    ax2.set_xticklabels(axes_nice, fontsize=8.5, color="#e2e8f0")
    ax2.set_ylabel("Mean Axis Shift (×10⁻³ Δ log1p)", fontsize=9.5, color="#cbd5e1")
    ax2.set_title("Mechanistic Axis Breakdown (Mean of 3 Cells)", fontsize=11, fontweight="bold", color="#f8fafc", pad=10)
    ax2.legend(fontsize=7.6, loc="upper left", facecolor="#0f141d", edgecolor="#334155")
    ax2.grid(axis="y", alpha=0.18, color="#64748b")

    # Panel 3: Key Target Genes Heatmap (Mean Δ log1p across 3 cells)
    key_genes = ["B2M", "HLA-A", "IRF1", "JAK1", "CALR", "HSP90AA1", "HSP90B1", "HSPA5", "SMAD3", "MYC"]
    mat = np.zeros((len(cond_order), len(key_genes)), dtype=np.float32)
    for i, c in enumerate(cond_order):
        for j, g in enumerate(key_genes):
            mat[i, j] = summary[c]["key_gene_means"].get(g, 0.0)
    vmax = max(0.10, float(np.max(np.abs(mat))))
    im = ax3.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax3.set_xticks(np.arange(len(key_genes)))
    ax3.set_xticklabels(key_genes, rotation=42, ha="right", fontsize=8.5, color="#e2e8f0")
    ax3.set_yticks(np.arange(len(cond_order)))
    ax3.set_yticklabels(["Combo", "Panobinostat", "Trametinib", "Ruxolitinib"], fontsize=9, color="#e2e8f0")
    ax3.set_title("Mean Key-Gene Shifts Across 3 Cold Tumors", fontsize=11, fontweight="bold", color="#f8fafc", pad=10)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            if abs(v) >= 0.015:
                txt_col = "#0f172a" if abs(v) > vmax * 0.55 else "#f8fafc"
                ax3.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=7.5, fontweight="bold", color=txt_col)
    cbar = fig.colorbar(im, ax=ax3, fraction=0.045, pad=0.03)
    cbar.set_label("Mean Δ log1p", color="#cbd5e1", fontsize=8.5)

    plt.tight_layout(pad=1.6)
    out_png = OUT_DIR / "combo_synergy_chart.png"
    plt.savefig(out_png, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved synergy chart: {out_png}")


def main():
    t_all = time.time()
    decoder, mean_deltas = load_decoder("tahoe")
    tokenizer, model = load_cellgemma_4bit(torch.bfloat16)
    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")

    controls_all = load_hf_json("controls_sample.json")
    tahoe = controls_all["tahoe"]
    genes = [g.upper() for g in tahoe["genes"]]
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    mean_vec = np.array([mean_deltas[g] for g in genes], dtype=np.float32)

    key_track_genes = [
        "HLA-A", "HLA-B", "HLA-C", "B2M", "TAP1", "PSMB8",
        "STAT1", "IRF1", "JAK1", "ISG15", "CALR", "HSP90AA1",
        "HSP90B1", "HSPA5", "CD274", "SMAD3", "MYC", "AKT3", "H1-0", "H3-3B",
    ]

    runs: list[dict] = []
    total_runs = len(COLD_CELL_INDICES) * len(CONDITIONS)
    step = 0

    for c_idx in COLD_CELL_INDICES:
        cell = tahoe["cells"][c_idx]
        cell_id = cell.get("cell_id", f"cell_{c_idx}")
        ctrl_expr = np.array(cell["expression"], dtype=np.float32)
        baseline = np.maximum(0.0, ctrl_expr + mean_vec)
        base_axes, _, base_comp = score_axes(baseline - ctrl_expr, gene_to_idx)
        print(f"\n=== Tumor Cell #{c_idx} ({cell_id}) | Mean-shift baseline COMP={base_comp:+.4f} ===", flush=True)

        for cond in CONDITIONS:
            step += 1
            t0 = time.time()
            prompt = build_prompt(cond["pert"], genes, ctrl_expr, baseline)
            inputs = tokenizer(
                f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n",
                return_tensors="pt",
                add_special_tokens=False,
            ).to("cuda:0")

            torch.manual_seed(100 + c_idx * 10 + step)
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=360,
                    do_sample=True,
                    temperature=0.7,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=[tokenizer.eos_token_id, eot_id],
                )
            gen_tokens = outputs[0, inputs["input_ids"].shape[1]:]
            text = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
            up, down, pred_expr, pred_lfc = reconstruct_expression(
                text, genes, gene_to_idx, ctrl_expr, baseline, decoder
            )
            axis_means, axis_genes, comp = score_axes(pred_lfc, gene_to_idx)
            tracked = {g: round(float(pred_lfc[gene_to_idx[g]]), 4) for g in key_track_genes if g in gene_to_idx}

            entry = {
                "cell_idx": c_idx,
                "cell_id": cell_id,
                "cond_id": cond["id"],
                "label": cond["label"],
                "baseline_comp": base_comp,
                "elapsed_s": round(time.time() - t0, 1),
                "tokens_generated": int(len(gen_tokens)),
                "axis_means": axis_means,
                "axis_genes": axis_genes,
                "tracked_genes": tracked,
                "composite_score": comp,
                "top_residual_up": up[:30],
                "top_residual_down": down[:30],
            }
            runs.append(entry)
            print(
                f"  [{step:2d}/{total_runs}] Cell#{c_idx:<2d} {cond['label']:18s} ({entry['elapsed_s']:4.1f}s) | "
                f"COMP={comp:+.4f} | MHC-I={axis_means['MHC_I_Antigen']:+.4f} IFN={axis_means['IFN_ViralMimicry']:+.4f} "
                f"ICD={axis_means['ICD_Adhesion']:+.4f} | B2M={tracked.get('B2M',0):+.2f} IRF1={tracked.get('IRF1',0):+.2f} "
                f"CALR={tracked.get('CALR',0):+.2f} SMAD3={tracked.get('SMAD3',0):+.2f}",
                flush=True,
            )

            # Save incremental results after each run
            OUT_JSON.write_text(json.dumps({"cells": COLD_CELL_INDICES, "runs": runs}, indent=2), encoding="utf-8")
            torch.cuda.empty_cache()

    # Aggregate 3-cell means, SDs, HSA & Additive Synergy, and emergent combo-only genes
    summary: dict[str, dict] = {}
    for cond in CONDITIONS:
        cid = cond["id"]
        sub = [r for r in runs if r["cond_id"] == cid]
        comps = [r["composite_score"] for r in sub]
        ax_m = {
            ak: round(float(np.mean([r["axis_means"][ak] for r in sub])), 5)
            for ak in MARKER_AXES
        }
        kg_m = {
            g: round(float(np.mean([r["tracked_genes"].get(g, 0.0) for r in sub])), 4)
            for g in key_track_genes
        }
        # Genes upregulated in >=2 of 3 cells
        up_counts: dict[str, int] = {}
        dn_counts: dict[str, int] = {}
        for r in sub:
            for g in r["top_residual_up"]:
                up_counts[g] = up_counts.get(g, 0) + 1
            for g in r["top_residual_down"]:
                dn_counts[g] = dn_counts.get(g, 0) + 1
        summary[cid] = {
            "label": cond["label"],
            "composite_mean": round(float(np.mean(comps)), 5),
            "composite_std": round(float(np.std(comps)), 5),
            "axis_means": ax_m,
            "key_gene_means": kg_m,
            "consistent_up_ge2": sorted([g for g, c in up_counts.items() if c >= 2]),
            "consistent_down_ge2": sorted([g for g, c in dn_counts.items() if c >= 2]),
        }

    # Synergy calculations
    pano_m = summary["panobinostat"]["composite_mean"]
    tram_m = summary["trametinib"]["composite_mean"]
    combo_m = summary["combo"]["composite_mean"]
    ruxo_m = summary["ruxolitinib"]["composite_mean"]
    hsa_delta = round(combo_m - max(pano_m, tram_m), 5)
    additive_expected = round(pano_m + tram_m - ruxo_m, 5)
    synergy_delta = round(combo_m - additive_expected, 5)

    # Emergent combo genes: consistent (>=2/3 cells) in combo, NOT consistent in either single agent!
    single_up = set(summary["panobinostat"]["consistent_up_ge2"]) | set(summary["trametinib"]["consistent_up_ge2"])
    emergent_up = sorted(set(summary["combo"]["consistent_up_ge2"]) - single_up)
    shared_all_up = sorted(set(summary["combo"]["consistent_up_ge2"]) & single_up)

    synergy_stats = {
        "hsa_delta": hsa_delta,
        "additive_expected": additive_expected,
        "synergy_delta": synergy_delta,
        "emergent_combo_up_ge2": emergent_up,
        "retained_single_up_ge2": shared_all_up,
    }

    final_payload = {
        "cells": COLD_CELL_INDICES,
        "elapsed_min": round((time.time() - t_all) / 60, 2),
        "summary": summary,
        "synergy": synergy_stats,
        "runs": runs,
    }
    OUT_JSON.write_text(json.dumps(final_payload, indent=2), encoding="utf-8")
    make_combo_chart(runs, summary)

    print(f"\n=== 3-CELL COMBO EXPERIMENT COMPLETE ({final_payload['elapsed_min']} min) ===")
    for cid in ("combo", "panobinostat", "trametinib", "ruxolitinib"):
        s = summary[cid]
        print(f"  {s['label']:18s} | COMP={s['composite_mean']:+.4f} +/- {s['composite_std']:.4f} | axes={s['axis_means']}")
    print(f"  HSA Delta (Combo - Best Single): {hsa_delta:+.4f}")
    print(f"  Additive Synergy Delta:          {synergy_delta:+.4f}")
    print(f"  Emergent Combo-Only UP (>=2/3):  {emergent_up[:15]}")


if __name__ == "__main__":
    main()
