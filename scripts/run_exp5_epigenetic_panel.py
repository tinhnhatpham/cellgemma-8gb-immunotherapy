import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import json
import sys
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
ENTI_BLOCK = (
    "Drug name: Entinostat\n"
    "Drug SMILES: Nc1ccccc1NC(=O)c1ccc(CNC(=O)OCc2cccnc2)cc1\n"
    "Concentration: 0.5 uM"
)
ROMI_BLOCK = (
    "Drug name: Romidepsin\n"
    "Drug SMILES: C/C=C1\\NC(=O)[C@H]2CSSCC/C=C/[C@H](CC(=O)N[C@H](C(C)C)C(=O)N2)OC(=O)[C@H](C(C)C)NC1=O\n"
    "Concentration: 0.5 uM"
)
AZA_BLOCK = (
    "Drug name: Azacitidine\n"
    "Drug SMILES: Nc1ncn([C@@H]2O[C@H](CO)[C@@H](O)[C@H]2O)c(=O)n1\n"
    "Concentration: 0.5 uM"
)

NEW_CONDITIONS = [
    {"id": "entinostat", "label": "Entinostat (HDAC1/3)", "pert": ENTI_BLOCK},
    {"id": "romidepsin", "label": "Romidepsin (HDAC1/2)", "pert": ROMI_BLOCK},
    {"id": "azacitidine", "label": "Azacitidine (DNMTi)", "pert": AZA_BLOCK},
    {"id": "pano_aza", "label": "Pano + Aza Combo", "pert": f"{PANO_BLOCK}\n{AZA_BLOCK}"},
]

COLD_CELLS = [32, 94, 3]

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
    "B2M", "HLA-A", "IRF1", "CALR", "HSP90AA1", "HSP90B1", "HSPA5",
    "SMAD3", "EGFR", "H1-0", "H3-3B", "CD274", "MYC",
]

OUT_DIR = ROOT / "results"
OUT_JSON = OUT_DIR / "exp5_epigenetic_panel_results.json"


def score_axes(pred_lfc: np.ndarray, gene_to_idx: dict[str, int]):
    axis_means = {}
    axis_genes = {}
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


def make_exp5_chart(all_runs: list[dict], summary: dict):
    order = ["pano_aza", "panobinostat", "romidepsin", "entinostat", "vorinostat_5", "azacitidine", "ruxolitinib"]
    labels = {
        "pano_aza": "Pano + Aza\n(HDACi+DNMTi)",
        "panobinostat": "Panobinostat\n(Pan-HDAC)",
        "romidepsin": "Romidepsin\n(HDAC1/2)",
        "entinostat": "Entinostat\n(HDAC1/3)",
        "vorinostat_5": "Vorinostat\n(5 uM HDAC)",
        "azacitidine": "Azacitidine\n(DNMTi)",
        "ruxolitinib": "Ruxolitinib\n(Neg. Ctrl)",
    }
    cols = {
        "pano_aza": "#f59e0b",
        "panobinostat": "#22d3ee",
        "romidepsin": "#38bdf8",
        "entinostat": "#60a5fa",
        "vorinostat_5": "#a78bfa",
        "azacitidine": "#34d399",
        "ruxolitinib": "#f87171",
    }

    plt.style.use("dark_background")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.8), gridspec_kw={"width_ratios": [1.25, 1.15]})
    fig.patch.set_facecolor("#0f141d")
    for ax in (ax1, ax2):
        ax.set_facecolor("#151c28")

    x = np.arange(len(order))
    means = [summary[k]["composite_mean"] * 1000 for k in order]
    stds = [summary[k]["composite_std"] * 1000 for k in order]
    bars = ax1.bar(x, means, yerr=stds, capsize=4, width=0.60, color=[cols[k] for k in order], alpha=0.88, edgecolor="#0f141d")
    for i, k in enumerate(order):
        pts = [r["composite_score"] * 1000 for r in all_runs if r["cond_id"] == k]
        ax1.scatter(i + np.linspace(-0.1, 0.1, len(pts)), pts, color="#ffffff", edgecolor="#0f172a", s=38, zorder=5)
    ax1.axhline(0, color="#94a3b8", lw=0.9, ls="--")
    ax1.set_xticks(x)
    ax1.set_xticklabels([labels[k] for k in order], fontsize=8.2, color="#e2e8f0")
    ax1.set_ylim(-6, max(means) + max(stds) + 18)
    ax1.set_ylabel("Composite Immune Visibility (×10⁻³ Δ log1p)", fontsize=9.5, color="#cbd5e1")
    ax1.set_title("HDAC Isoform Selectivity & Epigenetic Combo (n=3 Cold Cells)", fontsize=10.8, fontweight="bold", color="#f8fafc", pad=10)
    ax1.grid(axis="y", alpha=0.18, color="#64748b")
    for b, m, s in zip(bars, means, stds):
        ax1.text(b.get_x() + b.get_width() / 2, max(m + s, 0) + 2.0, f"{m:+.1f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#f8fafc")

    genes_show = ["CALR", "HSP90AA1", "HSP90B1", "HSPA5", "H1-0", "H3-3B", "SMAD3", "B2M"]
    mat = np.zeros((len(order), len(genes_show)), dtype=np.float32)
    for i, k in enumerate(order):
        for j, g in enumerate(genes_show):
            mat[i, j] = summary[k]["gene_means"].get(g, 0.0)
    vmax = max(0.14, float(np.max(np.abs(mat))))
    im = ax2.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax2.set_xticks(np.arange(len(genes_show)))
    ax2.set_xticklabels(genes_show, rotation=40, ha="right", fontsize=8.5, color="#e2e8f0")
    ax2.set_yticks(np.arange(len(order)))
    ax2.set_yticklabels([labels[k].replace("\n", " ") for k in order], fontsize=8.3, color="#e2e8f0")
    ax2.set_title("Epigenetic Class Marker Shifts (Mean n=3)", fontsize=10.8, fontweight="bold", color="#f8fafc", pad=10)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            if abs(v) >= 0.02:
                txt_col = "#0f172a" if abs(v) > vmax * 0.55 else "#f8fafc"
                ax2.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=7.6, fontweight="bold", color=txt_col)
    cbar = fig.colorbar(im, ax=ax2, fraction=0.045, pad=0.03)
    cbar.set_label("Mean Δ log1p", color="#cbd5e1", fontsize=8.5)

    plt.tight_layout(pad=1.6)
    out_png = OUT_DIR / "exp5_epigenetic_panel_chart.png"
    plt.savefig(out_png, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved chart: {out_png}")


def main():
    t_all = time.time()
    decoder, mean_deltas = load_decoder("tahoe")
    tokenizer, model = load_cellgemma_4bit(torch.bfloat16)
    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")

    controls = load_hf_json("controls_sample.json")["tahoe"]
    genes = [g.upper() for g in controls["genes"]]
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    mean_vec = np.array([mean_deltas[g] for g in genes], dtype=np.float32)

    all_runs: list[dict] = []
    done_keys: set[tuple[int, str]] = set()
    if OUT_JSON.exists():
        for r in json.loads(OUT_JSON.read_text(encoding="utf-8")).get("runs", []):
            key = (int(r["cell_idx"]), str(r["cond_id"]))
            if key not in done_keys:
                all_runs.append(r)
                done_keys.add(key)

    # Pull reference Panobinostat, Ruxolitinib, and Vorinostat 5 uM on cells #32, #94, #3 from Exp 2 & Exp 4
    exp2 = json.loads((OUT_DIR / "combo_synergy_results.json").read_text(encoding="utf-8"))
    for r in exp2["runs"]:
        if r["cond_id"] in ("panobinostat", "ruxolitinib") and (int(r["cell_idx"]), r["cond_id"]) not in done_keys:
            all_runs.append(dict(r))
            done_keys.add((int(r["cell_idx"]), r["cond_id"]))
    exp4 = json.loads((OUT_DIR / "exp4_dose_hdac_results.json").read_text(encoding="utf-8"))
    for r in exp4["runs"]:
        if r["cond_id"] == "vori_5.0" and (int(r["cell_idx"]), "vorinostat_5") not in done_keys:
            rc = dict(r)
            rc["cond_id"] = "vorinostat_5"
            rc["label"] = "Vorinostat 5.0 uM"
            all_runs.append(rc)
            done_keys.add((int(r["cell_idx"]), "vorinostat_5"))

    step = 0
    total = len(COLD_CELLS) * len(NEW_CONDITIONS)
    for c_idx in COLD_CELLS:
        cell = controls["cells"][c_idx]
        cell_id = cell.get("cell_id", f"cell_{c_idx}")
        ctrl_expr = np.array(cell["expression"], dtype=np.float32)
        baseline = np.maximum(0.0, ctrl_expr + mean_vec)

        for cond in NEW_CONDITIONS:
            step += 1
            if (c_idx, cond["id"]) in done_keys:
                print(f"  [{step:2d}/{total}] Cell#{c_idx:<2d} {cond['label']:22s} (cached)", flush=True)
                continue
            t0 = time.time()
            prompt = build_prompt(cond["pert"], genes, ctrl_expr, baseline)
            inputs = tokenizer(f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n", return_tensors="pt", add_special_tokens=False).to("cuda:0")
            torch.manual_seed(900 + c_idx * 10 + step)
            with torch.no_grad():
                out = model.generate(
                    **inputs,
                    max_new_tokens=280,
                    do_sample=True,
                    temperature=0.7,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=[tokenizer.eos_token_id, eot_id],
                )
            gen_tokens = out[0, inputs["input_ids"].shape[1]:]
            text = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
            up, down, _, pred_lfc = reconstruct_expression(text, genes, gene_to_idx, ctrl_expr, baseline, decoder)
            axis_means, axis_genes, comp = score_axes(pred_lfc, gene_to_idx)
            tracked = {g: round(float(pred_lfc[gene_to_idx[g]]), 4) for g in TRACK_GENES if g in gene_to_idx}

            entry = {
                "cell_idx": c_idx,
                "cell_id": cell_id,
                "cond_id": cond["id"],
                "label": cond["label"],
                "elapsed_s": round(time.time() - t0, 1),
                "tokens_generated": int(len(gen_tokens)),
                "axis_means": axis_means,
                "axis_genes": axis_genes,
                "tracked_genes": tracked,
                "composite_score": comp,
                "top_residual_up": up[:30],
                "top_residual_down": down[:30],
            }
            all_runs.append(entry)
            done_keys.add((c_idx, cond["id"]))
            print(
                f"  [{step:2d}/{total}] Cell#{c_idx:<2d} {cond['label']:22s} ({entry['elapsed_s']:4.1f}s) | "
                f"COMP={comp:+.4f} | ICD={axis_means['ICD_Adhesion']:+.4f} | "
                f"CALR={tracked['CALR']:+.2f} HSP90B1={tracked['HSP90B1']:+.2f} H1-0={tracked['H1-0']:+.2f} SMAD3={tracked['SMAD3']:+.2f}",
                flush=True,
            )
            OUT_JSON.write_text(json.dumps({"cells": COLD_CELLS, "runs": all_runs}, indent=2), encoding="utf-8")
            torch.cuda.empty_cache()

    summary = {}
    for cid in ("pano_aza", "panobinostat", "romidepsin", "entinostat", "vorinostat_5", "azacitidine", "ruxolitinib"):
        sub = [r for r in all_runs if r["cond_id"] == cid]
        comps = [r["composite_score"] for r in sub]
        summary[cid] = {
            "label": sub[0]["label"],
            "composite_mean": round(float(np.mean(comps)), 5),
            "composite_std": round(float(np.std(comps, ddof=1)), 5),
            "icd_mean": round(float(np.mean([r["axis_means"]["ICD_Adhesion"] for r in sub])), 5),
            "gene_means": {g: round(float(np.mean([r["tracked_genes"].get(g, 0.0) for r in sub])), 4) for g in TRACK_GENES},
        }

    OUT_JSON.write_text(
        json.dumps({"elapsed_min": round((time.time() - t_all) / 60, 2), "cells": COLD_CELLS, "summary": summary, "runs": all_runs}, indent=2),
        encoding="utf-8",
    )
    make_exp5_chart(all_runs, summary)
    print(f"\n=== EXPERIMENT 5 COMPLETE ({(time.time()-t_all)/60:.1f} min) ===")
    for cid in ("pano_aza", "panobinostat", "romidepsin", "entinostat", "vorinostat_5", "azacitidine", "ruxolitinib"):
        s = summary[cid]
        gm = s["gene_means"]
        print(f"  {s['label']:22s} | COMP={s['composite_mean']:+.4f} +/- {s['composite_std']:.4f} | CALR={gm['CALR']:+.2f} HSP90B1={gm['HSP90B1']:+.2f} H1-0={gm['H1-0']:+.2f} SMAD3={gm['SMAD3']:+.2f}")


if __name__ == "__main__":
    main()
