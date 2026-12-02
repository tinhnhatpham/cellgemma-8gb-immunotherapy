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

# 8 diverse clinical/FDA oncology compounds with canonical SMILES (0.5 uM)
DRUG_PANEL = [
    {
        "name": "Panobinostat",
        "class": "HDAC inhibitor",
        "role": "Epigenetic chromatin derepression & ICD",
        "smiles": "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1",
        "conc": "0.5 uM",
    },
    {
        "name": "Silmitasertib",
        "class": "CK2 inhibitor (CX-4945)",
        "role": "Kinase immunotherapy sensitizer",
        "smiles": "O=C(O)c1ccc2c(c1)nc(Nc1cccc(Cl)c1)c1cccnc21",
        "conc": "0.5 uM",
    },
    {
        "name": "Decitabine",
        "class": "DNMT inhibitor",
        "role": "DNA demethylation / viral mimicry",
        "smiles": "Nc1nc(=O)n([C@H]2C[C@H](O)[C@@H](CO)O2)cn1",
        "conc": "0.5 uM",
    },
    {
        "name": "Trametinib",
        "class": "MEK1/2 inhibitor",
        "role": "MAPK blockade -> MHC-I induction",
        "smiles": "CC(=O)Nc1cccc(-n2c(=O)n(C3CC3)c(=O)c3c(Nc4ccc(I)cc4F)n(C)c(=O)c(C)c32)c1",
        "conc": "0.5 uM",
    },
    {
        "name": "Palbociclib",
        "class": "CDK4/6 inhibitor",
        "role": "Cell-cycle arrest & viral mimicry",
        "smiles": "CC(=O)c1c(C)c2cnc(Nc3ccc(N4CCNCC4)cn3)nc2n(C2CCCC2)c1=O",
        "conc": "0.5 uM",
    },
    {
        "name": "Bortezomib",
        "class": "Proteasome inhibitor",
        "role": "ER stress / unfolded protein response",
        "smiles": "CC(C)C[C@H](NC(=O)[C@H](Cc1ccccc1)NC(=O)c1cnccn1)B(O)O",
        "conc": "0.5 uM",
    },
    {
        "name": "Doxorubicin",
        "class": "Anthracycline (Topo II)",
        "role": "Immunogenic cell death benchmark",
        "smiles": "COc1cccc2c1C(=O)c1c(O)c3c(c(O)c1C2=O)C[C@@](O)(C(=O)CO)C[C@@H]3O[C@H]1C[C@H](N)[C@H](O)[C@H](C)O1",
        "conc": "0.5 uM",
    },
    {
        "name": "Ruxolitinib",
        "class": "JAK1/2 inhibitor (Neg. Ctrl)",
        "role": "Blocks JAK-STAT interferon signaling",
        "smiles": "N#CC[C@H](C1CCCC1)n1cc(-c2ncnc3[nH]ccc23)cn1",
        "conc": "0.5 uM",
    },
]

# 4 biological axes for scoring tumor immune visibility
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
RESULTS_JSON = OUT_DIR / "immunotherapy_screen_results.json"


def score_axes(pred_lfc: np.ndarray, gene_to_idx: dict[str, int]) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    axis_means: dict[str, float] = {}
    axis_genes: dict[str, dict[str, float]] = {}
    for axis, glist in MARKER_AXES.items():
        vals = {}
        for g in glist:
            if g in gene_to_idx:
                vals[g] = round(float(pred_lfc[gene_to_idx[g]]), 4)
        axis_genes[axis] = vals
        # Sum of positive shifts + net mean for sensitive ranking across sparse single-cell LFCs
        axis_means[axis] = round(float(np.mean(list(vals.values()))) if vals else 0.0, 5)
    return axis_means, axis_genes


def make_plots(results: list[dict], cell_id: str):
    # Sort drugs by composite immune visibility score (MHC_I + IFN + ICD - 0.35 * Escape_Survival)
    ranked = sorted(results, key=lambda r: r["composite_score"], reverse=True)
    names = [f"{r['name']}\n({r['class']})" for r in ranked]
    mhc = [r["axis_means"]["MHC_I_Antigen"] * 1000 for r in ranked]
    ifn = [r["axis_means"]["IFN_ViralMimicry"] * 1000 for r in ranked]
    icd = [r["axis_means"]["ICD_Adhesion"] * 1000 for r in ranked]
    comp = [r["composite_score"] * 1000 for r in ranked]

    plt.style.use("dark_background")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.4), gridspec_kw={"width_ratios": [1.15, 1.35]})
    fig.patch.set_facecolor("#0f141d")
    for ax in (ax1, ax2):
        ax.set_facecolor("#151c28")

    # Panel 1: Composite Immunotherapy Visibility Score
    y = np.arange(len(ranked))
    colors = ["#22d3ee" if i < 3 else ("#f87171" if "Neg. Ctrl" in r["class"] else "#60a5fa") for i, r in enumerate(ranked)]
    bars = ax1.barh(y, comp, color=colors, edgecolor="#0f141d", height=0.64)
    ax1.axvline(0, color="#94a3b8", linewidth=1, linestyle="--")
    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=9, color="#e2e8f0")
    ax1.invert_yaxis()
    ax1.set_xlabel("Composite Immune Visibility Score (×10⁻³ mean Δ log1p)", fontsize=10, color="#cbd5e1")
    ax1.set_title(f"CellGemma Virtual Drug Screen\n(Immune-Cold Tumor Cell {cell_id}, 0.5 uM)", fontsize=11.5, fontweight="bold", color="#f8fafc", pad=12)
    for bar, val in zip(bars, comp):
        ax1.text(val + (1.2 if val >= 0 else -1.2), bar.get_y() + bar.get_height() / 2, f"{val:+.1f}",
                 va="center", ha="left" if val >= 0 else "right", fontsize=9, fontweight="bold", color="#f8fafc")
    ax1.grid(axis="x", alpha=0.18, color="#64748b")

    # Panel 2: Key Immune Marker Heatmap (drugs x key genes)
    key_genes = [
        "HLA-A", "HLA-B", "HLA-C", "B2M", "TAP1", "PSMB8",
        "STAT1", "IRF1", "ISG15", "IFITM3",
        "CALR", "HSP90AA1", "HSP90B1", "HSPA5", "ICAM1", "CD274", "SMAD3",
    ]
    mat = np.zeros((len(ranked), len(key_genes)), dtype=np.float32)
    for i, r in enumerate(ranked):
        flat = {}
        for d in r["axis_genes"].values():
            flat.update(d)
        for j, g in enumerate(key_genes):
            mat[i, j] = flat.get(g, 0.0)

    vmax = max(0.08, float(np.percentile(np.abs(mat), 97)))
    im = ax2.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax2.set_xticks(np.arange(len(key_genes)))
    ax2.set_xticklabels(key_genes, rotation=45, ha="right", fontsize=8.5, color="#e2e8f0")
    ax2.set_yticks(np.arange(len(ranked)))
    ax2.set_yticklabels([r["name"] for r in ranked], fontsize=9.5, color="#e2e8f0")
    ax2.set_title("Predicted Gene Expression Shift (Δ log1p) Across Immune Markers", fontsize=11.5, fontweight="bold", color="#f8fafc", pad=12)
    cbar = fig.colorbar(im, ax=ax2, fraction=0.042, pad=0.03)
    cbar.set_label("Δ log1p expression", color="#cbd5e1", fontsize=9)
    cbar.ax.yaxis.set_tick_params(color="#cbd5e1")
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="#cbd5e1", fontsize=8)

    # Annotate notable shifts (|val| >= 0.025)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            if abs(v) >= 0.025:
                txt_col = "#0f172a" if abs(v) > vmax * 0.55 else "#f8fafc"
                ax2.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=7.2, fontweight="bold", color=txt_col)

    plt.tight_layout(pad=1.8)
    chart_path = OUT_DIR / "immunotherapy_screen_chart.png"
    plt.savefig(chart_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved chart to {chart_path}")


def main():
    t_start = time.time()
    print("Loading Tahoe decoder and google/cellgemma-e4b (4-bit NF4 + FileSeek PLE)...")
    decoder, mean_deltas = load_decoder("tahoe")
    tokenizer, model = load_cellgemma_4bit(torch.bfloat16)
    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")

    controls_all = load_hf_json("controls_sample.json")
    tahoe = controls_all["tahoe"]
    genes = [g.upper() for g in tahoe["genes"]]
    gene_to_idx = {g: i for i, g in enumerate(genes)}

    # Immune-cold baseline tumor cell #32 (lowest MHC-I expression across all 100 Tahoe cells)
    cell_idx = 32
    cell_id = tahoe["cells"][cell_idx].get("cell_id", f"cell_{cell_idx}")
    ctrl_expr = np.array(tahoe["cells"][cell_idx]["expression"], dtype=np.float32)
    mean_vec = np.array([mean_deltas[g] for g in genes], dtype=np.float32)
    baseline = np.maximum(0.0, ctrl_expr + mean_vec)

    # Compute mean-shift-only baseline score for scientific comparison!
    base_lfc = baseline - ctrl_expr
    base_axes, base_genes = score_axes(base_lfc, gene_to_idx)
    print(f"Target cell: #{cell_idx} ({cell_id}) | Mean-shift baseline axes: {base_axes}")

    results: list[dict] = []
    for idx, drug in enumerate(DRUG_PANEL, 1):
        t0 = time.time()
        pert_text = (
            f"Drug name: {drug['name']}\n"
            f"Drug SMILES: {drug['smiles']}\n"
            f"Concentration: {drug['conc']}"
        )
        prompt = build_prompt(pert_text, genes, ctrl_expr, baseline)
        inputs = tokenizer(
            f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n",
            return_tensors="pt",
            add_special_tokens=False,
        ).to("cuda:0")

        torch.manual_seed(42 + idx)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=420,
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
        axis_means, axis_genes = score_axes(pred_lfc, gene_to_idx)

        # Composite immune visibility score: rewards MHC-I + IFN + ICD induction and penalizes tumor survival/escape (SMAD3/MYC/CD47/TGFB1/VEGFA)
        escape_bad = [axis_genes["Checkpoint_Escape"].get(g, 0.0) for g in ("CD47", "TGFB1", "VEGFA", "MYC", "SMAD3")]
        escape_mean = float(np.mean(escape_bad)) if escape_bad else 0.0
        composite = (
            1.5 * axis_means["MHC_I_Antigen"]
            + 1.2 * axis_means["IFN_ViralMimicry"]
            + 1.0 * axis_means["ICD_Adhesion"]
            - 0.4 * escape_mean
        )

        top_up_idx = np.argsort(pred_lfc)[::-1][:25]
        top_dn_idx = np.argsort(pred_lfc)[:25]

        entry = {
            "name": drug["name"],
            "class": drug["class"],
            "role": drug["role"],
            "smiles": drug["smiles"],
            "conc": drug["conc"],
            "cell_idx": cell_idx,
            "cell_id": cell_id,
            "tokens_generated": int(len(gen_tokens)),
            "elapsed_s": round(time.time() - t0, 1),
            "n_up_residual": len(up),
            "n_down_residual": len(down),
            "top_residual_up": up[:30],
            "top_residual_down": down[:30],
            "top_lfc_up": [[genes[i], round(float(pred_lfc[i]), 4)] for i in top_up_idx],
            "top_lfc_down": [[genes[i], round(float(pred_lfc[i]), 4)] for i in top_dn_idx],
            "axis_means": axis_means,
            "axis_genes": axis_genes,
            "composite_score": round(composite, 5),
        }
        results.append(entry)
        print(
            f"[{idx}/{len(DRUG_PANEL)}] {drug['name']:14s} ({entry['elapsed_s']:5.1f}s, {entry['tokens_generated']} tok) | "
            f"MHC-I={axis_means['MHC_I_Antigen']:+.4f} IFN={axis_means['IFN_ViralMimicry']:+.4f} "
            f"ICD={axis_means['ICD_Adhesion']:+.4f} COMP={composite:+.4f} | "
            f"Top5 UP: {[g for g,_ in entry['top_lfc_up'][:5]]}",
            flush=True,
        )

        # Save incremental progress after every single drug
        RESULTS_JSON.write_text(
            json.dumps(
                {
                    "model": "google/cellgemma-e4b (4-bit NF4 + FileSeek PLE)",
                    "dataset": "tahoe",
                    "cell_idx": cell_idx,
                    "cell_id": cell_id,
                    "mean_shift_baseline_axes": base_axes,
                    "drugs": results,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        torch.cuda.empty_cache()

    make_plots(results, cell_id)
    print(f"\nALL {len(results)} DRUGS COMPLETED in {(time.time() - t_start)/60:.1f} min!")
    ranked = sorted(results, key=lambda r: r["composite_score"], reverse=True)
    print("\n=== FINAL RANKING ===")
    for rank, r in enumerate(ranked, 1):
        print(f"  #{rank} {r['name']:14s} ({r['class']:26s}) | Composite={r['composite_score']:+.4f} | MHC-I={r['axis_means']['MHC_I_Antigen']:+.4f} | IFN={r['axis_means']['IFN_ViralMimicry']:+.4f} | ICD={r['axis_means']['ICD_Adhesion']:+.4f}")


if __name__ == "__main__":
    main()
