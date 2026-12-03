# CellGemma Chemistry & Combinatorial Benchmark (v2.1 — 900 Verified Runs)

An open-source, zero-dependency-verifiable diagnostic & calibration evaluation of Google DeepMind's [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b) across **772 `bfloat16` GPU simulations** at **`max_new_tokens = 8,192`** (`NVIDIA RTX PRO 6000 Blackwell`) plus **128 Apple M6 `bfloat16` calibration runs**, auditing:

1. **SMILES String Non-Invariance (`RDKit Canonical Aromatic` vs. `Kekulé` vs. `Random-Atom-Order Aromatic` + `Name-Only`)** across `tahoe`, `sciplex`, `emeraldbay`, and a `16 × 16` FDA targeted oncology panel
2. **Stage-2 `ExpressionDecoder` Sign Inversion (Normal EOS Outputs, Short Lists & `8,192`-Token Cap) and `N`-Sensitivity** against *Norman et al. (Science 2019)* Perturb-seq (`n = 131` CRISPRa pairs)
3. **A549 Small-Molecule Conditioning & 29-Candidate Decoy-Ranked Wet-Lab RNA-seq Evaluation**
4. **Combinatorial Prompt-Order Sensitivity** across `20` real [`tahoebio/EmeraldBay`](https://huggingface.co/datasets/tahoebio/EmeraldBay) two-drug oncology regimens vs. `131` *Norman 2019* CRISPRa gene pairs

## Quickstart (Zero Dependencies, ~0.8 Seconds)

`scripts/evaluate_benchmark.py` uses **only the Python 3 standard library** (`gzip`, `json`, `math`, `os`, `collections`) and reproduces every table below directly from the raw outputs:

```bash
git clone https://github.com/dsugurtuna/cellgemma-chemistry-bench.git
cd cellgemma-chemistry-bench
python3 scripts/evaluate_benchmark.py
```

To re-run the `8,192`-token GPU simulations from scratch on Colab / Blackwell / A100, open [`notebooks/CellGemma_v2_Definitive_8192_Bench.ipynb`](notebooks/CellGemma_v2_Definitive_8192_Bench.ipynb).

---

## Summary of Findings

### 1. SMILES Character-String Fragility: Kekulé, Atom-Order Enumeration, and Zero `Drug name:` Fallback

![CellGemma SMILES Character-String Fragility](figures/fig1_smiles_fragility.png)

CellGemma was trained on **RDKit-canonicalized aromatic SMILES** (`Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)`), whereas **PubChem** and [`tahoebio/EmeraldBay`](https://huggingface.co/datasets/tahoebio/EmeraldBay)'s `drug_metadata.parquet` store **Kekulé SMILES**. Feeding Kekulé SMILES for the exact same molecule degrades predicted transcriptional residuals across **8/8 tested aromatic compounds** (`temperature = 0.7`, `3` seeds each, `max_new_tokens = 8,192`):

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

**v2.1 `16 × 16` FDA Targeted Oncology Panel (`80` runs, `128` tokens, `A549` Tahoe baseline):** Testing 16 canonical oncology drugs (`Nutlin-3a`, `Panobinostat`, `Dabrafenib`, `Trametinib`, `Sotorasib`, `Osimertinib`, `Lapatinib`, `Alpelisib`, `AZD8055`, `Palbociclib`, `Olaparib`, `Bortezomib`, `(+)-JQ1`, `Venetoclax`, `Luminespib`, `Alisertib`) shows that sensitivity extends beyond Kekulé bond notation to **atom traversal order within valid lowercase aromatic RDKit SMILES** (`Chem.MolToRandomSmilesVect`), and that `Drug name:` provides no fallback when SMILES is omitted or altered:

| `16 × 16` Retrieval Comparison (Discrete Residual) | Top-1 Match | `AUROC` | Same-Drug Cosine | Different-Drug Cosine |
|---|---:|---:|---:|---:|
| `Named (Name + RDKit SMILES)` ↔ `Blinded RDKit SMILES` | **`16 / 16`** | `1.000` | `+0.938` | `+0.118` |
| `Named (Name + RDKit SMILES)` ↔ `Name-Only (no SMILES)` | **`0 / 16`** | `0.556` | `+0.194` | `+0.196` |
| `Blinded RDKit SMILES` ↔ `Blinded Kekulé SMILES` | `7 / 16` | `0.761` | `+0.364` | `+0.164` |
| `Blinded RDKit SMILES` ↔ `Blinded Random-Atom-Order Aromatic SMILES` | **`3 / 16`** | `0.562` | `+0.214` | `+0.172` |

> **Practical recommendation:** CellGemma keys on the exact canonical RDKit SMILES character sequence rather than an atom-permutation-invariant molecular graph. Always canonicalize inputs with RDKit (`Chem.MolToSmiles(Chem.MolFromSmiles(s), isomericSmiles=True, canonical=True)`) before prompting.

---

### 2. Stage-2 `ExpressionDecoder` Sign Inversion (Normal EOS Runs & Short Outputs) + `8,192`-Token Runaway

![Stage-2 ExpressionDecoder Sign Inversion and Norman 2019 Sign-Clamp Recovery](figures/fig2_decoder_sign_clamp.png)

- **Sign inversion occurs in normal natural-EOS outputs, not only `8,192`-token runaways:** Using the official `README.md` `reconstruct()` implementation (`[is_up, rank, len(up), len(down)] + task_oh`, `{0.0, 1.0}` sign encoding verified against `bn0.running_mean[0] = 0.5379` in `norman` and `0.5680` in `tahoe`; note minor paper text discrepancy stating `±1` in Section M.1.3), across the **`601 / 772` runs that terminated naturally before `8,192` tokens**, **`50.8%` of `+GENE` tokens decode to negative deltas** and **`31.9%` of `-GENE` tokens decode to positive deltas**, placing **`24.1%` of total `|residual|` L1 mass in the inverted direction**.
- **Short-sequence `N` sensitivity (`n = 48` Norman pairs @ `256` tokens, `N ≈ 64`):** Passing short list counts `(len(up), len(down)) ≈ 64` causes `decoders/norman` to invert `+GENE` from rank ~19 and `-GENE` from rank ~34 (**`58.7%` of emitted genes inverted**). Sign-clamping (`+GENE >= 0`, `-GENE <= 0`) raises pure residual correlation `r_res` from `+0.1736` to `+0.2451` and `Pearson Δ` (`r_all`) from `+0.5572` to `+0.5845`. Fixing `(N_up, N_down)` to `bn0.running_mean[2:4] = (454.1, 428.7)` further raises `r_res` to `+0.3317` (`p = 3.81e-12`), though it over-scales residual magnitude relative to `mean_delta_global` (`r_all = +0.5163`).
- **`8,192`-token EOS/EOT runaway:** Across all 772 `max_new_tokens = 8,192` runs, **15.1% to 29.3% reach 8,192 tokens without emitting `<eos>` or `<turn|>`**, with tail `-GENE` flips up to `+0.601`:

| Suite (`max_new_tokens = 8,192`) | Runs Capped Without EOS/EOT | Median Tokens | Max `-GENE` Tail Flip (`> 0`) |
|---|---:|---:|---:|
| `Tahoe / SciPlex` Single-Drug Screen (`T = 0.7`) | `14 / 93` (`15.1%`) | `1,389` | `+0.150` |
| Aromatic SMILES Ablation Panel (`T = 0.7`) | `9 / 48` (`18.8%`) | `1,115` | `+0.167` |
| `EmeraldBay` 2-Drug Oncology Regimens (`T = 0.7` & `Sym`) | `41 / 140` (`29.3%`) | `1,933` | `+0.391` |
| `Norman 2019` CRISPRa Pairs & Singles (`Greedy` & `Sym`) | `107 / 491` (`21.8%`) | `1,193` | **`+0.601`** |

Enforcing directional sign clamping (`+GENE >= 0`, `-GENE <= 0`) on single-pass *Norman 2019* (`n = 131` pairs; note single-pass greedy evaluation vs. the paper's multi-cell `T = 0.7` `cell-eval` protocol) recovers wet-lab `Pearson Δ` above the `mean_delta_global` baseline:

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

Once SMILES strings are canonicalized with RDKit and evaluated at `8,192` tokens (`3` seeds per condition on native `A549_tahoe_pb`):

- **Name-blinding:** Replacing compound names with `Compound X1` / `Compound X2` while keeping canonical RDKit SMILES preserves transcriptional residuals (`res_cos = +0.782` and `+0.926`, matching within-seed reproducibility `0.686–0.850`).
- **Wet-lab-inert controls & matched pairs:** Wet-lab-silent terpenes (`Beta-Elemene`, `alpha-Santonin`) cluster near vehicle `Dimethyl sulfoxide` (`res_cos = +0.673` and `+0.429`), while `+2 H` warhead-reduced pairs diverge below within-seed consistency (`res_cos = +0.409` to `+0.630`).
- **Glycoside scaffold aliasing:** Saponin `alpha-Hederin` aligns more strongly with cardiac glycosides `Ouabain` (`+0.709`) and `Digoxin` (`+0.547`) than with its own triterpenoid aglycone `Hederagenin` (`+0.311`).
- **Matched-cell recovery vs. cross-line decoy baseline:** On matched `A549` Hederagenin RNA-seq (`GSE186218`), RDKit-canonicalized `tahoe:Hederagenin` ranks **`#1 / 29`** (`r_deg = +0.198` vs. `DMSO +0.133` and `tahoe_mean_delta_global +0.130` at `#19/29`). On all four cross-cell-line `MCF-7` sesquiterpene lactone datasets (`ITCM_*`), `tahoe_mean_delta_global` ranks **`#1 / 29`**, showing why decoy ranking and `mean_delta_global` are required baselines alongside `DMSO`.

---

### 4. Combinatorial Order Sensitivity: `EmeraldBay` Drug Regimens vs. `Norman 2019` CRISPRa Pairs

- **20 real `EmeraldBay` clinical two-drug oncology regimens (`emeraldbay` decoder, `T = 0.7`, `3` seeds, RDKit SMILES, `8,192` tokens):** Swapping prompt order (`Drug A + Drug B` vs. `Drug B + Drug A`) drops residual cosine similarity from **`+0.594` (same-order) to `+0.408` (reverse-order)** (`gap = +0.186`, Wilcoxon `p = 2.67e-5`), including `Adagrasib + LY3200882` (`+0.605` vs. `+0.088`), `Trifluridine + Tipiracil` (`+0.647` vs. `+0.166`), `Sotorasib + LY3200882` (`+0.567` vs. `+0.140`), and `Encorafenib + Trametinib` (`+0.592` vs. `+0.238`).
- **131 *Norman 2019* CRISPRa gene pairs (`norman` decoder, `8,192` tokens):** Step-wise logit averaging (`SymmetrizedComboLogitsProcessor`) enforces exact permutation invariance (`AB == BA`) without improving wet-lab accuracy (`+0.4984` vs. single-order `+0.5016`), whereas **post-hoc ensemble averaging `0.5 * (f(A,B) + f(B,A))` reaches `+0.5325`**. Controlling for single-gene accuracy, response magnitude (`L2`), and token length yields a modest Top-200 DEG order-consistency signal (`partial Spearman ρ = +0.283`, `p = 0.0010`; all-gene `partial ρ = +0.114`, `p = 0.196`).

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
├── figures/
│   ├── fig1_smiles_fragility.png                          # SMILES Kekulé & 16×16 atom-order retrieval audit
│   └── fig2_decoder_sign_clamp.png                        # Stage-2 sign inversion & Norman 2019 clamp curve
├── notebooks/
│   ├── CellGemma_v2_Definitive_8192_Bench.ipynb           # Full v2.0 772-run reproduction notebook (8,192 tok)
│   └── CellGemma_A549_Chemistry_Bench.ipynb               # v1.0 58-run A549 chemistry notebook
├── results/
│   ├── v2_772runs_8192tok.json.gz                         # All 772 raw Stage-1/Stage-2 outputs @ 8,192 tokens
│   ├── v2_1_smiles_and_decoder_audit.json.gz              # v2.1 16x16 SMILES enumeration & decoder N-calibration archive
│   ├── a549_58runs_merged.json                            # v1.0 archival 58-run outputs (@ 2,048 tokens)
│   └── benchmark_summary.json                             # Deterministic output of scripts/evaluate_benchmark.py
└── scripts/
    ├── evaluate_benchmark.py                              # Zero-dependency Python 3 stdlib evaluator (<1s)
    └── generate_figures.py                                # Reproduces both summary figures from benchmark_summary.json
```

## License

Released under the [Apache License 2.0](LICENSE). `google/cellgemma-e4b` weights and `mean_delta_global.json` reference vectors are copyright Google DeepMind under Apache License 2.0.
