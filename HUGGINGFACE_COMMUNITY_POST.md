# Running `google/cellgemma-e4b` on an 8 GB Consumer GPU (RTX 2080 / Windows) + Open Immunotherapy Screen

Hi everyone! Sharing an open-source Apache 2.0 loader and reproducible benchmark for anyone trying to run **`google/cellgemma-e4b`** locally without a 24 GB+ GPU:

**GitHub Repo (code, JSON data, charts):** https://github.com/tinhnhatpham/cellgemma-8gb-immunotherapy  
**Zenodo Permanent DOI:** https://doi.org/10.5281/zenodo.24736448

### 1. How it fits in 3.5 GB Base / 5.6 GB Peak VRAM (zero `os error 1455` on Windows)
- `model.embed_tokens_per_layer.weight` is **6.07 GB** (`282,240 × 10,752` BF16). On 16 GB RAM Windows machines, mapping all 3 `.safetensors` shards simultaneously triggers `OSError: os error 1455` / `MemoryError`, and casting Gemma 4 to `float16` overflows logits to `NaN`.
- `cellgemma_8gb.py` streams all 664 non-PLE tensors one-by-one into `bitsandbytes` 4-bit NF4 (`bfloat16` compute, `<200 MB` loading RAM) and serves the PLE table directly from SSD via a zero-`mmap` `FileSeekScaledEmbedding` (only reading the active 21 KB token rows, preserving the exact `sqrt(256) = 16.0` scale factor).
- Tested on **Windows 11 + NVIDIA RTX 2080 (8 GB VRAM) + 16 GB RAM** at `~4.7–5.1 tok/s` (`55–82s` per cell with `tahoe` `ExpressionDecoder`).

### 2. Reproducible 117-Prediction Cancer Immunotherapy & Causal Dissection Study (`tahoe` + `k562` decoders, Dual-GPU RTX 2080 + Colab L4)
As a biological validation of the 4-bit + FileSeek pipeline on the 10 lowest-MHC-I ("immune-cold") cells in `controls_sample.json["tahoe"]` plus K562 CRISPRi knockdowns:
- **Panobinostat (`0.5 uM`) vs. Ruxolitinib (`0.5 uM`, JAK1/2 negative control) across `n = 10` paired cold tumor cells:**
  - Composite immune-visibility score: **10/10 cells** (Wilcoxon `p = 1.95e-03`, paired t-test `p = 9.72e-06`, Cohen's `d = +2.80`)
  - **`SMAD3` suppression (TGF-β immune exclusion):** **10/10 cells** (`-0.180` vs `+0.037`, `p = 2.67e-09`, `d = -7.26`)
  - **`CALR` (Calreticulin):** **9/10 cells** (`+0.130` vs `+0.047`, `p = 1.27e-04`, `d = +2.02`); **10/10** on `HSP90B1`, `HSPA5`, `H1-0` (Reactome `R-HSA-381183`, *ATF6 activates chaperone genes*, `FDR = 3.34e-06`).
- **Native 16-Bit `bfloat16` Fidelity Benchmark (Colab L4, `15.4 GB` VRAM vs. RTX 2080 4-bit, `3.5 GB` VRAM):** Re-running the exact `n = 10` paired study in full native 16-bit BF16 confirmed **`10/10` Panobinostat wins** (`t-test p = 6.61e-08`, `Cohen's d = +5.04`, `r = 0.543`), matching 4-bit marker means closely (`HSP90AA1: +0.1817 vs +0.1814`, `SMAD3: -0.1800 vs -0.1755`, `CALR: +0.1300 vs +0.1478`, `B2M: +0.0577 vs +0.0577`).
- **Combinatorial Epistasis (`Panobinostat + Trametinib`, `Panobinostat + Azacitidine`, `IFNG` Priming, `n = 3`):** Simultaneous co-dosing cut variance (`SD 8.0` vs `18.9`), while Panobinostat epistatically masked Trametinib's acute `JAK1`/`B2M` boost — pointing toward sequential dosing. `IFNG + Panobinostat` scored highest overall (`+0.0681 ± 0.0094`).
- **Chemical + Genetic Causal Dissection (Exp 4–6, Falsifying Single-Isoform HDAC6):** Panobinostat peaks at `0.5 uM` (`+59.9`) and plateaus at `5.0 uM` (`+49.0`). Neither Class-I inhibitors (`Romidepsin`, `Entinostat`), selective **HDAC6 inhibitors** (`Ricolinostat`, `Tubastatin A`), nor **native BF16 K562 CRISPRi knockdowns** (`HDAC1`, `HDAC2`, `HDAC3`, `HDAC6`, and dual `HDAC1+HDAC6`, with verified on-target `HDAC1 -0.22` and `MYC -0.23` controls) reproduced Panobinostat's concerted `CALR / HSP90B1 / H1-0 / -SMAD3` program. Instead, `HDAC6 KD` triggered an **ATF4/CHOP/TRIB3 integrated stress response** + **`HSPA1A/TUBA1A`**, pointing to acute multi-class catalytic HDAC blockade (plus an important seen-vs-unseen SMILES calibration caveat when screening novel drugs in CellGemma). Two 1-click Colab L4 notebooks are included in the repo!

*(Research-only computational hypotheses; feedback from computational & wet-lab biologists very welcome!)*
