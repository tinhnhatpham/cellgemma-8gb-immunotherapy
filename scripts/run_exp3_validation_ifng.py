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
from scipy import stats
import torch

from cellgemma_8gb import (
    build_prompt,
    load_cellgemma_4bit,
    load_decoder,
    load_hf_json,
    reconstruct_expression,
)

PANO_BLOCK = (
    "Drug name: Panobinostat\n"
    "Drug SMILES: Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1\n"
    "Concentration: 0.5 uM"
)
SILMI_BLOCK = (
    "Drug name: Silmitasertib\n"
    "Drug SMILES: O=C(O)c1ccc2c(c1)nc(Nc1cccc(Cl)c1)c1cccnc21\n"
    "Concentration: 0.5 uM"
)
RUXO_BLOCK = (
    "Drug name: Ruxolitinib\n"
    "Drug SMILES: N#CC[C@H](C1CCCC1)n1cc(-c2ncnc3[nH]ccc23)cn1\n"
    "Concentration: 0.5 uM"
)

# 7 NEW independent immune-cold Tahoe tumor cells (paired with #32, #94, #3 from Exp 2 -> n = 10 total!)
NEW_COLD_CELLS = [51, 97, 33, 46, 90, 92, 96]
IFNG_CELLS = [32, 94, 3]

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

TRACK_GENES = [
    "HLA-A", "HLA-B", "HLA-C", "B2M", "TAP1", "PSMB8",
    "STAT1", "IRF1", "JAK1", "ISG15", "CALR", "HSP90AA1",
    "HSP90B1", "HSPA5", "CD274", "SMAD3", "EGFR", "MYC", "H1-0", "H3-3B",
]

OUT_DIR = ROOT / "results"
OUT_DIR.mkdir(exist_ok=True)
OUT_JSON = OUT_DIR / "validation_n10_and_ifng_results.json"


def score_axes(pred_lfc: np.ndarray, gene_to_idx: dict[str, int]):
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


def run_one(model, tokenizer, eot_id, decoder, genes, gene_to_idx, ctrl_expr, baseline, pert_text: str, seed: int, max_new_tokens: int = 280):
    t0 = time.time()
    prompt = build_prompt(pert_text, genes, ctrl_expr, baseline)
    inputs = tokenizer(
        f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n",
        return_tensors="pt",
        add_special_tokens=False,
    ).to("cuda:0")
    torch.manual_seed(seed)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=[tokenizer.eos_token_id, eot_id],
        )
    gen_tokens = outputs[0, inputs["input_ids"].shape[1]:]
    text = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
    up, down, _, pred_lfc = reconstruct_expression(text, genes, gene_to_idx, ctrl_expr, baseline, decoder)
    axis_means, axis_genes, comp = score_axes(pred_lfc, gene_to_idx)
    tracked = {g: round(float(pred_lfc[gene_to_idx[g]]), 4) for g in TRACK_GENES if g in gene_to_idx}
    torch.cuda.empty_cache()
    return {
        "elapsed_s": round(time.time() - t0, 1),
        "tokens_generated": int(len(gen_tokens)),
        "axis_means": axis_means,
        "axis_genes": axis_genes,
        "tracked_genes": tracked,
        "composite_score": comp,
        "top_residual_up": up[:30],
        "top_residual_down": down[:30],
    }


def paired_stats(a: list[float], b: list[float]) -> dict:
    arr_a = np.array(a, dtype=np.float64)
    arr_b = np.array(b, dtype=np.float64)
    diff = arr_a - arr_b
    t_stat, t_p = stats.ttest_rel(arr_a, arr_b)
    try:
        w_stat, w_p = stats.wilcoxon(diff)
    except ValueError:
        w_stat, w_p = 0.0, 1.0
    sd_diff = float(np.std(diff, ddof=1)) if len(diff) > 1 else 1e-9
    cohens_d = float(np.mean(diff) / sd_diff) if sd_diff > 1e-12 else 0.0
    return {
        "n": int(len(diff)),
        "mean_a": round(float(np.mean(arr_a)), 5),
        "sd_a": round(float(np.std(arr_a, ddof=1)), 5),
        "mean_b": round(float(np.mean(arr_b)), 5),
        "sd_b": round(float(np.std(arr_b, ddof=1)), 5),
        "mean_diff": round(float(np.mean(diff)), 5),
        "ttest_p": float(f"{t_p:.3e}"),
        "wilcoxon_p": float(f"{w_p:.3e}"),
        "cohens_d": round(cohens_d, 2),
        "wins": int(np.sum(diff > 0)),
    }


def make_validation_chart(n10_pairs: list[dict], stat_summary: dict, ifng_runs: list[dict]):
    plt.style.use("dark_background")
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.6), gridspec_kw={"width_ratios": [1.15, 1.15, 1.2]})
    fig.patch.set_facecolor("#0f141d")
    for ax in (ax1, ax2, ax3):
        ax.set_facecolor("#151c28")

    # Panel 1: Paired slopegraph across n=10 independent cold tumor cells (Ruxolitinib Ctrl vs Panobinostat)
    rux_c = [p["ruxolitinib"]["composite_score"] * 1000 for p in n10_pairs]
    pan_c = [p["panobinostat"]["composite_score"] * 1000 for p in n10_pairs]
    for r, p in zip(rux_c, pan_c):
        col = "#22d3ee" if p > r else "#f87171"
        ax1.plot([0, 1], [r, p], color=col, alpha=0.65, lw=1.8)
    ax1.scatter([0] * len(rux_c), rux_c, color="#f87171", edgecolor="#0f172a", s=55, zorder=5, label="Ruxolitinib (Neg. Ctrl)")
    ax1.scatter([1] * len(pan_c), pan_c, color="#22d3ee", edgecolor="#0f172a", s=55, zorder=5, label="Panobinostat (0.5 uM)")
    ax1.errorbar([0, 1], [np.mean(rux_c), np.mean(pan_c)], yerr=[np.std(rux_c, ddof=1), np.std(pan_c, ddof=1)],
                 fmt="D", color="#f8fafc", ecolor="#f8fafc", capsize=6, ms=7, lw=2.0, zorder=6)
    st = stat_summary["composite"]
    ax1.set_xticks([0, 1])
    ax1.set_xticklabels(["Ruxolitinib\n(Neg. Ctrl)", "Panobinostat\n(HDACi 0.5 uM)"], fontsize=9.5, color="#e2e8f0")
    ax1.set_xlim(-0.35, 1.35)
    ax1.set_ylabel("Composite Immune Visibility (×10⁻³ Δ log1p)", fontsize=9.5, color="#cbd5e1")
    ax1.set_title(
        f"Paired Validation (n=10 Cold Tumor Cells)\nWilcoxon p={st['wilcoxon_p']:.2e} · d={st['cohens_d']:+.2f} ({st['wins']}/10)",
        fontsize=10.5, fontweight="bold", color="#f8fafc", pad=10,
    )
    ax1.grid(axis="y", alpha=0.18, color="#64748b")

    # Panel 2: Paired Key Marker Shifts (n=10 cells: Panobinostat vs Ruxolitinib)
    markers = ["CALR", "HSP90AA1", "HSP90B1", "HSPA5", "SMAD3"]
    x = np.arange(len(markers))
    w = 0.34
    pan_m = [stat_summary[m]["mean_a"] for m in markers]
    pan_s = [stat_summary[m]["sd_a"] for m in markers]
    rux_m = [stat_summary[m]["mean_b"] for m in markers]
    rux_s = [stat_summary[m]["sd_b"] for m in markers]
    ax2.bar(x - w / 2, pan_m, width=w, yerr=pan_s, capsize=3, color="#22d3ee", label="Panobinostat (n=10)", edgecolor="#0f141d")
    ax2.bar(x + w / 2, rux_m, width=w, yerr=rux_s, capsize=3, color="#f87171", label="Ruxolitinib Ctrl (n=10)", edgecolor="#0f141d")
    ax2.axhline(0, color="#94a3b8", lw=0.9, ls="--")
    ax2.set_xticks(x)
    ax2.set_xticklabels(markers, fontsize=9, color="#e2e8f0")
    ax2.set_ylim(-0.27, 0.31)
    ax2.set_ylabel("Mean Δ log1p Expression (± SD)", fontsize=9.5, color="#cbd5e1")
    ax2.set_title("Reproducible ICD & Escape Markers (n=10)", fontsize=10.5, fontweight="bold", color="#f8fafc", pad=10)
    ax2.legend(fontsize=8, loc="upper right", facecolor="#0f141d", edgecolor="#334155")
    ax2.grid(axis="y", alpha=0.18, color="#64748b")
    for i, m in enumerate(markers):
        pv = stat_summary[m]["wilcoxon_p"]
        stars = "***" if pv < 0.005 else "**" if pv < 0.01 else "*" if pv < 0.05 else "ns"
        top_y = max(pan_m[i] + pan_s[i], rux_m[i] + rux_s[i], 0) + 0.020
        if pan_m[i] < 0 and rux_m[i] >= 0:
            top_y = pan_m[i] - pan_s[i] - 0.028
        ax2.text(i, top_y, stars, ha="center", va="center", fontsize=10, fontweight="bold", color="#fbbf24")

    # Panel 3: IFN-gamma Primed Context Test (3 cold cells)
    ifng_conds = ["ifng_alone", "ifng_silmi", "ifng_pano"]
    ifng_lbls = ["IFNG\nalone", "IFNG +\nSilmitasertib", "IFNG +\nPanobinostat"]
    ifng_cols = ["#a78bfa", "#34d399", "#f59e0b"]
    ix = np.arange(len(ifng_conds))
    comp_m, comp_s, mhc_m, icd_m = [], [], [], []
    for cid in ifng_conds:
        sub = [r for r in ifng_runs if r["cond_id"] == cid]
        c_vals = [r["composite_score"] * 1000 for r in sub]
        comp_m.append(float(np.mean(c_vals)))
        comp_s.append(float(np.std(c_vals, ddof=1)) if len(c_vals) > 1 else 0.0)
        mhc_m.append(float(np.mean([r["axis_means"]["MHC_I_Antigen"] * 1000 for r in sub])))
        icd_m.append(float(np.mean([r["axis_means"]["ICD_Adhesion"] * 1000 for r in sub])))

    bars3 = ax3.bar(ix, comp_m, yerr=comp_s, capsize=5, width=0.52, color=ifng_cols, alpha=0.88, edgecolor="#0f141d")
    for i, cid in enumerate(ifng_conds):
        pts = [r["composite_score"] * 1000 for r in ifng_runs if r["cond_id"] == cid]
        jitter = np.linspace(-0.1, 0.1, len(pts))
        ax3.scatter(i + jitter, pts, color="#ffffff", edgecolor="#0f172a", s=44, zorder=5)
    ax3.axhline(0, color="#94a3b8", lw=0.9, ls="--")
    ax3.set_xticks(ix)
    ax3.set_xticklabels(ifng_lbls, fontsize=9, color="#e2e8f0")
    ax3.set_ylim(0, 88)
    ax3.set_ylabel("Composite Immune Visibility (×10⁻³ Δ log1p)", fontsize=9.5, color="#cbd5e1")
    ax3.set_title("IFN-γ Primed Context (n=3 Cold Cells)", fontsize=10.5, fontweight="bold", color="#f8fafc", pad=10)
    ax3.grid(axis="y", alpha=0.18, color="#64748b")
    for bar, m, s in zip(bars3, comp_m, comp_s):
        ax3.text(bar.get_x() + bar.get_width() / 2, m + s + 1.8, f"{m:+.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#f8fafc")

    plt.tight_layout(pad=1.6)
    out_png = OUT_DIR / "validation_n10_and_ifng_chart.png"
    plt.savefig(out_png, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved validation chart: {out_png}")


def main():
    t_start = time.time()
    decoder, mean_deltas = load_decoder("tahoe")
    kg = load_hf_json("kg_sentences.json")
    ifng_block = kg["IFNG"].strip()
    tokenizer, model = load_cellgemma_4bit(torch.bfloat16)
    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")

    controls_all = load_hf_json("controls_sample.json")
    tahoe = controls_all["tahoe"]
    genes = [g.upper() for g in tahoe["genes"]]
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    mean_vec = np.array([mean_deltas[g] for g in genes], dtype=np.float32)

    # Load existing 3 cold cells (#32, #94, #3) from Exp 2 so we reuse them cleanly for n=10!
    exp2 = json.loads((OUT_DIR / "combo_synergy_results.json").read_text(encoding="utf-8"))
    n10_pairs: list[dict] = []
    for c_idx in [32, 94, 3]:
        p_run = next(r for r in exp2["runs"] if r["cell_idx"] == c_idx and r["cond_id"] == "panobinostat")
        r_run = next(r for r in exp2["runs"] if r["cell_idx"] == c_idx and r["cond_id"] == "ruxolitinib")
        n10_pairs.append({"cell_idx": c_idx, "cell_id": p_run["cell_id"], "source": "exp2", "panobinostat": p_run, "ruxolitinib": r_run})

    # Part 3A: 7 NEW independent immune-cold tumor cells -> n = 10 total paired samples!
    print("=== PART 3A: Expanding Panobinostat vs Ruxolitinib to n=10 Immune-Cold Tumor Cells ===", flush=True)
    for k, c_idx in enumerate(NEW_COLD_CELLS, 1):
        cell = tahoe["cells"][c_idx]
        cell_id = cell.get("cell_id", f"cell_{c_idx}")
        ctrl_expr = np.array(cell["expression"], dtype=np.float32)
        baseline = np.maximum(0.0, ctrl_expr + mean_vec)

        p_res = run_one(model, tokenizer, eot_id, decoder, genes, gene_to_idx, ctrl_expr, baseline, PANO_BLOCK, seed=300 + c_idx)
        r_res = run_one(model, tokenizer, eot_id, decoder, genes, gene_to_idx, ctrl_expr, baseline, RUXO_BLOCK, seed=400 + c_idx)
        n10_pairs.append({"cell_idx": c_idx, "cell_id": cell_id, "source": "exp3a", "panobinostat": p_res, "ruxolitinib": r_res})
        print(
            f"  [{k}/7] Cell#{c_idx:<2d} ({cell_id}) | "
            f"Pano COMP={p_res['composite_score']:+.4f} (CALR={p_res['tracked_genes']['CALR']:+.2f}, SMAD3={p_res['tracked_genes']['SMAD3']:+.2f}) vs "
            f"Ruxo COMP={r_res['composite_score']:+.4f} (CALR={r_res['tracked_genes']['CALR']:+.2f}, SMAD3={r_res['tracked_genes']['SMAD3']:+.2f})",
            flush=True,
        )
        OUT_JSON.write_text(json.dumps({"n10_pairs": n10_pairs, "ifng_runs": []}, indent=2), encoding="utf-8")

    # Part 3B: IFN-gamma Primed Context Study (IFNG alone vs IFNG+Silmitasertib vs IFNG+Panobinostat)
    print("\n=== PART 3B: IFN-gamma Context Priming (IFNG alone vs IFNG+Silmitasertib vs IFNG+Panobinostat) ===", flush=True)
    ifng_conds = [
        ("ifng_alone", "IFNG alone", ifng_block),
        ("ifng_silmi", "IFNG + Silmitasertib", f"{ifng_block}\n{SILMI_BLOCK}"),
        ("ifng_pano", "IFNG + Panobinostat", f"{ifng_block}\n{PANO_BLOCK}"),
    ]
    ifng_runs: list[dict] = []
    step = 0
    for c_idx in IFNG_CELLS:
        cell = tahoe["cells"][c_idx]
        cell_id = cell.get("cell_id", f"cell_{c_idx}")
        ctrl_expr = np.array(cell["expression"], dtype=np.float32)
        baseline = np.maximum(0.0, ctrl_expr + mean_vec)
        for cid, lbl, pert in ifng_conds:
            step += 1
            res = run_one(model, tokenizer, eot_id, decoder, genes, gene_to_idx, ctrl_expr, baseline, pert, seed=500 + c_idx * 10 + step)
            res.update({"cell_idx": c_idx, "cell_id": cell_id, "cond_id": cid, "label": lbl})
            ifng_runs.append(res)
            print(
                f"  [{step}/9] Cell#{c_idx:<2d} {lbl:22s} ({res['elapsed_s']:4.1f}s) | "
                f"COMP={res['composite_score']:+.4f} | MHC-I={res['axis_means']['MHC_I_Antigen']:+.4f} "
                f"IFN={res['axis_means']['IFN_ViralMimicry']:+.4f} ICD={res['axis_means']['ICD_Adhesion']:+.4f} | "
                f"B2M={res['tracked_genes']['B2M']:+.2f} CALR={res['tracked_genes']['CALR']:+.2f} SMAD3={res['tracked_genes']['SMAD3']:+.2f}",
                flush=True,
            )
            OUT_JSON.write_text(json.dumps({"n10_pairs": n10_pairs, "ifng_runs": ifng_runs}, indent=2), encoding="utf-8")

    # Compute formal paired statistics across n=10 independent cold tumor cells
    stat_summary = {
        "composite": paired_stats(
            [p["panobinostat"]["composite_score"] for p in n10_pairs],
            [p["ruxolitinib"]["composite_score"] for p in n10_pairs],
        ),
        "ICD_Adhesion": paired_stats(
            [p["panobinostat"]["axis_means"]["ICD_Adhesion"] for p in n10_pairs],
            [p["ruxolitinib"]["axis_means"]["ICD_Adhesion"] for p in n10_pairs],
        ),
        "Checkpoint_Escape": paired_stats(
            [p["panobinostat"]["axis_means"]["Checkpoint_Escape"] for p in n10_pairs],
            [p["ruxolitinib"]["axis_means"]["Checkpoint_Escape"] for p in n10_pairs],
        ),
    }
    for g in ("CALR", "HSP90AA1", "HSP90B1", "HSPA5", "SMAD3", "B2M", "H1-0"):
        stat_summary[g] = paired_stats(
            [p["panobinostat"]["tracked_genes"].get(g, 0.0) for p in n10_pairs],
            [p["ruxolitinib"]["tracked_genes"].get(g, 0.0) for p in n10_pairs],
        )

    ifng_summary = {}
    for cid, lbl, _ in ifng_conds:
        sub = [r for r in ifng_runs if r["cond_id"] == cid]
        ifng_summary[cid] = {
            "label": lbl,
            "composite_mean": round(float(np.mean([r["composite_score"] for r in sub])), 5),
            "composite_std": round(float(np.std([r["composite_score"] for r in sub], ddof=1)), 5),
            "mhc_mean": round(float(np.mean([r["axis_means"]["MHC_I_Antigen"] for r in sub])), 5),
            "ifn_mean": round(float(np.mean([r["axis_means"]["IFN_ViralMimicry"] for r in sub])), 5),
            "icd_mean": round(float(np.mean([r["axis_means"]["ICD_Adhesion"] for r in sub])), 5),
            "calr_mean": round(float(np.mean([r["tracked_genes"]["CALR"] for r in sub])), 4),
            "b2m_mean": round(float(np.mean([r["tracked_genes"]["B2M"] for r in sub])), 4),
            "smad3_mean": round(float(np.mean([r["tracked_genes"]["SMAD3"] for r in sub])), 4),
        }

    final = {
        "elapsed_min": round((time.time() - t_start) / 60, 2),
        "n10_stats": stat_summary,
        "ifng_summary": ifng_summary,
        "n10_pairs": n10_pairs,
        "ifng_runs": ifng_runs,
    }
    OUT_JSON.write_text(json.dumps(final, indent=2), encoding="utf-8")
    make_validation_chart(n10_pairs, stat_summary, ifng_runs)

    print(f"\n=== EXPERIMENT 3 COMPLETE ({final['elapsed_min']} min) ===")
    print("Paired n=10 Statistics (Panobinostat vs Ruxolitinib):")
    for k, v in stat_summary.items():
        print(f"  {k:18s} | Pano={v['mean_a']:+.4f} vs Ruxo={v['mean_b']:+.4f} | Wilcoxon p={v['wilcoxon_p']:.2e} | t-test p={v['ttest_p']:.2e} | d={v['cohens_d']:+.2f} | wins={v['wins']}/10")
    print("\nIFN-gamma Primed Context (n=3 cold cells):")
    for cid, v in ifng_summary.items():
        print(f"  {v['label']:22s} | COMP={v['composite_mean']:+.4f} +/- {v['composite_std']:.4f} | MHC={v['mhc_mean']:+.4f} | ICD={v['icd_mean']:+.4f} | CALR={v['calr_mean']:+.2f} | B2M={v['b2m_mean']:+.2f} | SMAD3={v['smad3_mean']:+.2f}")


if __name__ == "__main__":
    main()
