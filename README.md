# CellGemma Chemistry & Combinatorial Benchmark (v2.0 — 772 GPU Runs @ 8,192 Tokens)

An open-source, zero-dependency-verifiable evaluation of Google DeepMind's [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b) across **772 `bfloat16` GPU simulations** at the official **`max_new_tokens = 8,192`** budget (`NVIDIA RTX PRO 6000 Blackwell`, `Peak VRAM = 86.97 GB`), auditing:

1. **SMILES Canonicalization Sensitivity (`RDKit Aromatic` vs. `PubChem / EmeraldBay Kekulé`)** across `tahoe`, `sciplex`, and `emeraldbay`
2. **`8,192`-Token EOS/EOT Runaway & Stage-2 Tail Sign-Inversion Rescue** against *Norman et al. (Science 2019)* Perturb-seq (`n = 131` CRISPRa pairs)
3. **A549 Small-Molecule Conditioning & 29-Candidate Decoy-Ranked Wet-Lab RNA-seq Evaluation**
4. **Combinatorial Prompt-Order Sensitivity** across `20` real [`tahoebio/EmeraldBay`](https://huggingface.co/datasets/tahoebio/EmeraldBay) two-drug oncology regimens vs. `131` *Norman 2019* CRISPRa gene pairs

## Quickstart (Zero Dependencies, ~0.5 Seconds)

`scripts/evaluate_benchmark.py` uses **only the Python 3 standard library** (`gzip`, `json`, `math`, `os`, `collections`) and reproduces every table below directly from the 772 raw GPU outputs:

```bash
git clone https://github.com/dsugurtuna/cellgemma-chemistry-bench.git
cd cellgemma-chemistry-bench
python3 scripts/evaluate_benchmark.py
```

To re-run all GPU simulations from scratch on Colab / Blackwell / A100, open [`notebooks/CellGemma_v2_Definitive_8192_Bench.ipynb`](notebooks/CellGemma_v2_Definitive_8192_Bench.ipynb).

---

## Summary of Findings

### 1. Passing PubChem or `EmeraldBay` Kekulé SMILES Silently Degrades CellGemma (`8/8` Drugs, `p = 0.0078`)

CellGemma was trained on **RDKit-canonicalized aromatic SMILES** (lowercase aromatic atoms, e.g., `c1ccccc1`), whereas **PubChem** and the official [`tahoebio/EmeraldBay`](https://huggingface.co/datasets/tahoebio/EmeraldBay) `drug_metadata.parquet` table store **Kekulé SMILES** (uppercase alternating bonds, e.g., `C1=CC=CC=C1`). Feeding Kekulé SMILES for the exact same molecule rotates or collapses predicted transcriptional residuals across **8/8 tested aromatic compounds** (`temperature = 0.7`, `3` seeds each, `max_new_tokens = 8,192`):

| Condition (`decoder:drug`) | Within-Format Cosine (`RDKit`) | Within-Format Cosine (`Kekulé`) | Cross-Format Cosine (`RDKit` vs. `Kekulé`) | Similarity Drop |
|---|---:|---:|---:|---:|
| `tahoe:Panobinostat` *(model-card example)* | `+0.909` | `+0.770` | **`+0.297`** | `-0.543` |
| `tahoe:Menadione` *(in-Tahoe reference)* | `+0.892` | `+0.805` | **`+0.006`** | `-0.842` |
| `tahoe:NVP-BHG712` *(paper CAR-T lead)* | `+0.790` | `+0.545` | **`+0.239`** | `-0.428` |
| `emeraldbay:Sotorasib` *(FDA KRAS G12C)* | `+0.591` | `+0.585` | **`+0.065`** | `-0.523` |
| `emeraldbay:Dabrafenib` *(FDA BRAF)* | `+0.708` | `+0.574` | **`+0.215`** | `-0.426` |
| `emeraldbay:Adagrasib` *(FDA KRAS G12C)* | `+0.687` | `+0.621` | `+0.608` | `-0.046` |
| `tahoe:Nutlin-3a` *(unseen in Tahoe)* | `+0.763` | `+0.792` | `+0.434` | `-0.343` |
| `sciplex:Nutlin-3a` *(in-SciPlex)* | `+0.807` | `+0.772` | `+0.344` | `-0.446` |
| **Mean across 8 aromatic conditions** | **`+0.742`** | **`+0.708`** | **`+0.276`** | **`-0.450` (`p = 0.0078`)** |

> **Practical recommendation:** Always canonicalize user-supplied, PubChem, or `EmeraldBay` SMILES through `Chem.MolToSmiles(Chem.MolFromSmiles(s), isomericSmiles=True, canonical=True)` before building CellGemma prompts.

---

### 2. `8,192`-Token EOS Runaway & Stage-2 Tail Sign-Inversion Rescue (`Norman 2019`, `n = 131` Pairs)

Across all 772 runs at the documented `max_new_tokens = 8,192` cap, **15.1% to 29.3% of runs reach 8,192 tokens without emitting `<eos>` or `<turn|>`**:

| Suite (`max_new_tokens = 8,192`) | Runs Capped Without EOS/EOT | Median Tokens | Max `-GENE` Tail Flip (`> 0`) |
|---|---:|---:|---:|
| `Tahoe / SciPlex` Single-Drug Screen (`T = 0.7`) | `14 / 93` (`15.1%`) | `1,389` | `+0.150` |
| Aromatic SMILES Ablation Panel (`T = 0.7`) | `9 / 48` (`18.8%`) | `1,115` | `+0.167` |
| `EmeraldBay` 2-Drug Oncology Regimens (`T = 0.7` & `Sym`) | `41 / 140` (`29.3%`) | `1,933` | `+0.391` |
| `Norman 2019` CRISPRa Pairs & Singles (`Greedy` & `Sym`) | `107 / 491` (`21.8%`) | `1,193` | **`+0.601`** |

When Stage 1 generates ~4,000 genes up to token `8,192`, the Stage-2 `ExpressionDecoder` MLP extrapolates outside its training rank distribution in the list tail and assigns large **positive deltas (up to `+0.601`) to `-GENE` downregulated tokens**. Enforcing a one-line directional sign clamp (`+GENE >= 0`, `-GENE <= 0`) substantially improves all-gene wet-lab `Pearson Δ` across all 131 *Norman 2019* CRISPRa pairs (`Table M.4` preprocessing: `k = 3`, `S = 12,441`, alignment with official `decoders/norman/mean_delta_global.json` `r = +0.9594`):

| Token Cutoff (`<= K`) | Standard `ExpressionDecoder` (`Pearson Δ` All) | Sign-Clamped Decoder (`+GENE >= 0, -GENE <= 0`) | Top-200 True DEG `Pearson Δ` |
|---:|---:|---:|---:|
| `256` tokens | `+0.5381` | **`+0.5811`** | `+0.6751` |
| `512` tokens | `+0.5079` | `+0.5692` | `+0.6506` |
| `1,024` tokens | `+0.4945` | `+0.5604` | `+0.6536` |
| `2,048` tokens | `+0.4928` | `+0.5559` | `+0.6617` |
| `4,096` tokens | `+0.4984` | `+0.5570` | `+0.6740` |
| `8,192` tokens | `+0.5016` | **`+0.5560`** | **`+0.6766`** |

---

### 3. A549 Small-Molecule Conditioning & 29-Candidate Decoy-Ranked Wet-Lab Evaluation

Once SMILES strings are properly canonicalized with RDKit and evaluated at `8,192` tokens (`3` seeds per condition on native `A549_tahoe_pb`):

- **Name-blinding:** Replacing compound names with `Compound X1` / `Compound X2` preserves transcriptional residuals (`res_cos = +0.782` and `+0.926`, matching within-seed reproducibility `0.686–0.850`).
- **Wet-lab-inert controls & matched pairs:** Wet-lab-silent terpenes (`Beta-Elemene`, `alpha-Santonin`) cluster near vehicle `Dimethyl sulfoxide` (`res_cos = +0.673` and `+0.429`), while `+2 H` warhead-reduced pairs diverge below within-seed consistency (`res_cos = +0.409` to `+0.630`).
- **Glycoside scaffold aliasing:** Saponin `alpha-Hederin` still aligns more strongly with cardiac glycosides `Ouabain` (`+0.709`) and `Digoxin` (`+0.547`) than with its own triterpenoid aglycone `Hederagenin` (`+0.311`).
- **Matched-cell recovery vs. cross-line decoy baseline:** On matched `A549` Hederagenin RNA-seq (`GSE186218`), RDKit-canonicalized `tahoe:Hederagenin` ranks **`#1 / 29`** (`r_deg = +0.198` vs. `DMSO +0.133` and `tahoe_mean_delta_global +0.130` at `#19/29`). By contrast, on all four cross-cell-line `MCF-7` sesquiterpene lactone datasets (`ITCM_*`), `tahoe_mean_delta_global` ranks **`#1 / 29`**, demonstrating why candidate decoy ranking and `mean_delta_global` are mandatory baselines alongside `DMSO`.

---

### 4. Combinatorial Order Sensitivity: `EmeraldBay` Drug Regimens vs. `Norman 2019` CRISPRa Pairs

- **20 real `EmeraldBay` clinical two-drug oncology regimens (`emeraldbay` decoder, `T = 0.7`, `3` seeds, RDKit SMILES, `8,192` tokens):** Swapping prompt order (`Drug A + Drug B` vs. `Drug B + Drug A`) drops residual cosine similarity from **`+0.594` (same-order) to `+0.408` (reverse-order)** (`gap = +0.186`, Wilcoxon `p = 2.67e-5`), with severe order asymmetry on clinical combinations such as `Adagrasib + LY3200882` (`+0.605` vs. `+0.088`), `Trifluridine + Tipiracil` (`+0.647` vs. `+0.166`), `Sotorasib + LY3200882` (`+0.567` vs. `+0.140`), and `Encorafenib + Trametinib` (`+0.592` vs. `+0.238`).
- **131 *Norman 2019* CRISPRa gene pairs (`norman` decoder, `8,192` tokens):** Step-wise logit averaging (`SymmetrizedComboLogitsProcessor`) enforces exact permutation invariance (`AB == BA`) without improving wet-lab accuracy (`+0.4984` vs. single-order `+0.5016`), whereas **post-hoc ensemble averaging `0.5 * (f(A,B) + f(B,A))` improves wet-lab `Pearson Δ` to `+0.5325`**. Controlling for single-gene accuracy, response magnitude (`L2`), and token length yields a modest Top-200 DEG order-consistency calibration signal (`partial Spearman ρ = +0.283`, `p = 0.0010`; all-gene `partial ρ = +0.114`, `p = 0.196`).

---

## Repository Structure

```text
cellgemma-chemistry-bench/
├── LICENSE                                                # Apache License 2.0
├── README.md
├── data/
│   ├── a549_tahoe_pb_baseline.json                        # Native Tahoe-100M A549 control pseudobulk
│   ├── compounds_manifest.json                            # PubChem CIDs, SMILES, and training-set notes
│   ├── mean_deltas/                                       # Official tahoe & sciplex mean_delta_global vectors
│   └── wetlab_benchmarks.json                             # 8 wet-lab differential expression benchmarks
├── notebooks/
│   ├── CellGemma_v2_Definitive_8192_Bench.ipynb           # Full v2.0 772-run reproduction notebook (8,192 tok)
│   └── CellGemma_A549_Chemistry_Bench.ipynb               # v1.0 58-run A549 chemistry notebook
├── results/
│   ├── v2_772runs_8192tok.json.gz                         # All 772 raw Stage-1/Stage-2 outputs @ 8,192 tokens
│   ├── a549_58runs_merged.json                            # v1.0 archival 58-run outputs (@ 2,048 tokens)
│   └── benchmark_summary.json                             # Deterministic output of scripts/evaluate_benchmark.py
└── scripts/
    └── evaluate_benchmark.py                              # Zero-dependency Python 3 stdlib evaluator (~0.5s)
```

## License

Released under the [Apache License 2.0](LICENSE). `google/cellgemma-e4b` weights and `mean_delta_global.json` reference vectors are copyright Google DeepMind under Apache License 2.0.
