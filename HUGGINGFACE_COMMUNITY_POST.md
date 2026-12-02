# Running `google/cellgemma-e4b` on an 8 GB Consumer GPU (RTX 2080 / Windows) + Open Immunotherapy Screen

Hi everyone! Sharing an open-source Apache 2.0 loader and reproducible benchmark for anyone trying to run **`google/cellgemma-e4b`** locally without a 24 GB+ GPU:

**GitHub Repo (code, JSON data, charts):** https://github.com/tinhnhatpham/cellgemma-8gb-immunotherapy  
**Zenodo Permanent DOI:** https://doi.org/10.5281/zenodo.24736448

### 1. How it fits in 3.5 GB Base / 5.6 GB Peak VRAM (zero `os error 1455` on Windows)
- `model.embed_tokens_per_layer.weight` is **6.07 GB** (`282,240 × 10,752` BF16). On 16 GB RAM Windows machines, mapping all 3 `.safetensors` shards simultaneously triggers `OSError: os error 1455` / `MemoryError`, and casting Gemma 4 to `float16` overflows logits to `NaN`.
- `cellgemma_8gb.py` streams all 664 non-PLE tensors one-by-one into `bitsandbytes` 4-bit NF4 (`bfloat16` compute, `<200 MB` loading RAM) and serves the PLE table directly from SSD via a zero-`mmap` `FileSeekScaledEmbedding` (only reading the active 21 KB token rows, preserving the exact `sqrt(256) = 16.0` scale factor).
- Tested on **Windows 11 + NVIDIA RTX 2080 (8 GB VRAM) + 16 GB RAM** at `~4.7–5.1 tok/s` (`55–82s` per cell with `tahoe` `ExpressionDecoder`).

### 2. Reproducible 43-Run Cancer Immunotherapy Pilot (`tahoe` decoder, `n = 10` cold tumor cells)
As a biological validation of the 4-bit + FileSeek pipeline on the 10 lowest-MHC-I ("immune-cold") cells in `controls_sample.json["tahoe"]`:
- **Panobinostat (`0.5 uM`) vs. Ruxolitinib (`0.5 uM`, JAK1/2 negative control) across `n = 10` paired cold tumor cells:**
  - Composite immune-visibility score: **10/10 cells** (Wilcoxon `p = 1.95e-03`, paired t-test `p = 9.72e-06`, Cohen's `d = +2.80`)
  - **`SMAD3` suppression (TGF-β immune exclusion):** **10/10 cells** (`-0.180` vs `+0.037`, `p = 2.67e-09`, `d = -7.26`)
  - **`CALR` (Calreticulin):** **9/10 cells** (`+0.130` vs `+0.047`, `p = 1.27e-04`, `d = +2.02`); **10/10** on `HSP90B1`, `HSPA5`, `H1-0` (Reactome `R-HSA-381183`, *ATF6 activates chaperone genes*, `FDR = 3.34e-06`).
- **Combinatorial Epistasis (`Panobinostat + Trametinib`, `n = 3`):** Simultaneous co-dosing cut cell-to-cell variance in half (`SD 8.0` vs `18.9`) and boosted `HSP90AA1`/`HSP90B1`, while Panobinostat epistatically masked Trametinib's acute `JAK1`/`B2M` shift — suggesting sequential rather than simultaneous dosing as a testable hypothesis.
- **`IFNG` Primed Context (`n = 3`):** `IFNG + Panobinostat` scored highest overall (`+0.0681 ± 0.0094`), while `IFNG + Silmitasertib` selectively tripled `B2M` (`+0.06 → +0.18`) on Cell `#94`.
- **Dose-Response & HDAC Class Check (`n = 3`, 55 total predictions):** Panobinostat shows a clean pharmacological threshold and plateau (`0.05 uM`: `+0.011` → **`0.5 uM` peak: `+0.060`** → `5.0 uM` plateau: `+0.049`), while weaker FDA-approved HDACi **Vorinostat** rises monotonically from `0.5 uM` (`-0.001`) to `5.0 uM` (`+0.014`, 3/3 cells), matching their real-world ~10–30× potency difference!

*(Research-only computational hypotheses; feedback from computational & wet-lab biologists very welcome!)*
