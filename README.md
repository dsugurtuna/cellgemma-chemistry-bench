# CellGemma Chemistry Bench: Matched-Pair, Name-Blinding, and Decoy-Ranked Evaluation in A549

An open-source, offline-reproducible evaluation of Google DeepMind's [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b) testing how its two-stage perturbation pipeline handles **SMILES structure conditioning**, **`+2 H` matched molecular pairs**, **pathway routing against synthetic positive controls**, and **perturbation-level decoy ranking against wet-lab RNA-seq**.

Every run in this benchmark uses an identical baseline cell (`A549_tahoe_pb`, native Tahoe-100M A549 control pseudobulk, 15,572 nonzero genes), concentration (`10 uM`), sampling temperature (`0.7`), token budget (`max_new_tokens = 2048`), and `bfloat16` precision on NVIDIA A100-SXM4-40GB (`58` runs = `29` conditions x `2` stochastic seeds).

## Quickstart (Zero Dependencies, < 2 Seconds)

`scripts/evaluate_benchmark.py` uses only the Python 3 standard library (`json`, `math`, `os`, `collections`) and reproduces every table below directly from the raw run outputs:

```bash
git clone https://github.com/dsugurtuna/cellgemma-chemistry-bench.git
cd cellgemma-chemistry-bench
python3 scripts/evaluate_benchmark.py
```

To re-run all 58 GPU simulations from scratch (~22 minutes on a single Colab A100 using left-padded `batch_size = 8` generation), open `notebooks/CellGemma_A549_Chemistry_Bench.ipynb`.

---

## Summary of Findings

### 1. Stage 1 Reads SMILES Tokens Directly Rather Than Memorizing Drug Names

Replacing compound names in the prompt with generic placeholders (`Compound X1`, `Compound X2`, `Compound X3`) while keeping identical PubChem SMILES strings yields residual cosine similarities matching or exceeding within-compound seed-to-seed reproducibility:

| Comparison (`tahoe` decoder, `10 uM`, `A549_tahoe_pb`) | Residual Cosine | Signed Union Jaccard | Within-Seed Cosine (`A`, `B`) |
|---|---:|---:|---:|
| `Costunolide` vs. `Compound X1` (identical SMILES) | `+0.884` | `0.791` | `(0.821, 0.777)` |
| `Dihydrocostunolide` vs. `Compound X2` (identical SMILES) | `+0.850` | `0.604` | `(0.771, 0.576)` |
| `Dehydrocostus lactone` vs. `Compound X3` (identical SMILES) | `+0.854` | `0.419` | `(0.748, 0.762)` |
| `Compound X1` (blinded Costunolide) vs. `Compound X2` (blinded `+2 H` twin) | `+0.329` | `0.251` | `(0.777, 0.576)` |

### 2. Matched Molecular Pairs (`+2 H`) Separate Cleanly, Driving Inverted Pathway Routing

Selective hydrogenation (`+2 H`) of the reactive exocyclic alpha-methylene-gamma-lactone warhead eliminates covalent thiol reactivity in wet-lab structure-activity studies. Across three matched pairs, CellGemma produces distinct transcriptional residuals (`res_cos = +0.181` to `+0.396`, well below within-condition seed consistency `0.748` to `0.857`):

| Matched Molecular Pair (`Warhead-ON` vs. `+2 H Warhead-OFF`) | Decoder | Residual Cosine | Signed Union Jaccard | Within-Seed Cosine (`ON`, `OFF`) |
|---|---|---:|---:|---:|
| `Costunolide` vs. `Dihydrocostunolide` | `tahoe` | `+0.382` | `0.318` | `(0.821, 0.771)` |
| `Costunolide` vs. `Dihydrocostunolide` | `sciplex` | `+0.396` | `0.274` | `(0.852, 0.823)` |
| `Dehydrocostus lactone` vs. `Mokko lactone` | `tahoe` | `+0.181` | `0.095` | `(0.748, 0.800)` |
| `Parthenolide` vs. `Dihydroparthenolide` | `tahoe` | `+0.227` | `0.077` | `(0.769, 0.857)` |

However, auditing the emitted gene programs in `TP53`-wild-type `A549` against synthetic positive controls reveals an **inverted SMILES-to-pathway assignment** on out-of-distribution scaffolds (`12` canonical p53/DNA-damage targets: `MDM2, CDKN1A, BBC3, FDXR, PPM1D, DDB2, XPC, RRM2B, TNFRSF10B, GDF15, SESN1, POLH`):

| Condition | Biological Role | Canonical p53 Targets (`UP / 12`) | `MDM2` Rank | Cosine vs. `Bardoxolone` | Cosine vs. `DMSO` | Seed-1 Top-4 Upregulated Genes |
|---|---|---:|---:|---:|---:|---|
| `tahoe:Nutlin-3a` | Selective MDM2-p53 activator (unseen in Tahoe) | `1 / 12` | `—` | `+0.331` | `-0.137` | `HSP90AA1, KRT7, KRT18, FTL` |
| `tahoe:Bardoxolone methyl` | Synthetic cyanoenone triterpenoid NRF2 activator | `12 / 12` | `#1, #1` | `+1.000` | `+0.003` | `MDM2, FDXR, RRM2B, SAT1` |
| `tahoe:Dihydroparthenolide` | `+2 H` warhead-reduced twin of Parthenolide | `12 / 12` | `#1, #1` | `+0.666` | `+0.085` | `MDM2, PPM1D, FDXR, DDB2` |
| `tahoe:Parthenolide` | Active covalent sesquiterpene lactone | `2 / 12` | `—` | `+0.150` | `+0.265` | `PLEC, MYH9, LTBP4, PFKFB3` |
| `tahoe:Dihydrocostunolide` | `+2 H` warhead-reduced twin of Costunolide | `6 / 12` | `#1, #1` | `+0.237` | `+0.283` | `MDM2, LTBP4, FDXR, SAMD4A` |
| `tahoe:Compound X2` | Name-blinded `Dihydrocostunolide` SMILES | `8 / 12` | `#1` | `+0.288` | `+0.273` | `MDM2, FDXR, TNFRSF10B, COL7A1` |
| `sciplex:Dihydrocostunolide` | `+2 H` twin decoded with `sciplex` baseline | `6 / 12` | `#1` | `+0.149` | `+0.390` | `PFKFB3, LRP1, PLEC, LTBP4` |
| `tahoe:Costunolide` | Active covalent sesquiterpene lactone | `2 / 12` | `—` | `+0.150` | `+0.186` | `PLEC, MYH9, PFKFB3, MSN` |
| `tahoe:Dimethyl fumarate` | In-Tahoe covalent Michael acceptor | `0 / 12` | `—` | `-0.027` | `+0.488` | `GPI, SPTBN1, SHB, PFKFB3` |
| `tahoe:Sulforaphane` | Isothiocyanate NRF2 electrophile | `1 / 12` | `—` | `+0.085` | `+0.182` | `MT2A, VIM, AHNAK, PFKFB3` |

- Unseen selective MDM2 inhibitor `Nutlin-3a` elicits `1/12` p53 targets (`MDM2`, `CDKN1A`, `BBC3`, `FDXR`, `PPM1D`, and `DDB2` are all absent), whereas non-MDM2 triterpenoid `Bardoxolone methyl` and warhead-reduced `Dihydroparthenolide` both elicit `12/12` canonical p53 targets (`cos = +0.666`), and `Dihydrocostunolide` ranks `MDM2` at `#1` across named, name-blinded, and `sciplex` runs.

### 3. Scaffold Aliasing and Non-Inert Predictions on Wet-Lab Negative Controls

- **Glycoside aliasing:** Triterpenoid saponin `alpha-Hederin` aligns strongly with in-distribution cardiac glycosides `Digoxin` (`res_cos = +0.749`) and `Ouabain` (`+0.610`) rather than its own aglycone `Hederagenin` (`+0.081`).
- **Polycyclic ring aliasing:** `Dehydrocostus lactone` diverges from fellow sesquiterpene lactones (`res_cos = +0.128` vs. `Costunolide`) and aligns with pentacyclic triterpenoids `Oleanolic acid` (`+0.739`) and `Hederagenin` (`+0.725`), including when name-blinded as `Compound X3` (`+0.738` vs. `Oleanolic acid`).
- **Wet-lab-inert controls:** `alpha-Santonin` and `Beta-Elemene` (both transcriptionally near-silent in wet-lab assays) do not cluster with `Dimethyl sulfoxide` (`res_cos = -0.080` and `-0.042`, unlike Tahoe in-distribution `Dimethyl fumarate` at `+0.488`). Instead, they generate large residuals (`avg +382/-214` and `+400/-342` genes; `MeanL2 = 2.14` and `2.48`) aligned with each other (`+0.861`) and with `NVP-BHG712` (`+0.602`, `+0.622`).

### 4. Perturbation-Level Decoy Ranking vs. `DMSO`-Only Comparisons

Comparing a single predicted profile only against `Dimethyl sulfoxide` can suggest apparent zero-shot signal (for example, on matched `A549` Hederagenin RNA-seq `GSE186218`, `tahoe:Hederagenin` reaches `r_deg = +0.133` vs. `DMSO +0.053`). Ranking each target across all **28 `tahoe` candidates** (`27` drug/control conditions + `tahoe_mean_delta_global`) shows that no out-of-distribution natural product outperforms `tahoe_mean_delta_global` and unrelated decoys:

| Wet-Lab Benchmark | Cell Line | Target Condition | Rank (`/ 28`) | Target `r_deg` | `DMSO` `r_deg` | `mean_delta_global` (`Rank`) | Top-1 Candidate (`r_deg`) |
|---|---|---|---:|---:|---:|---:|---|
| `GSE186218_A549_Hederagenin` | `A549` (matched) | `tahoe:Hederagenin` | `#9 / 28` | `+0.133` | `+0.053` | `+0.130` (`#11 / 28`) | `tahoe:Isoalantolactone` (`+0.166`) |
| `KOREMap_A549_Aucklandia_EtOH` | `A549` (matched) | `tahoe:Dehydrocostus lactone` | `#11 / 28` | `+0.010` | `+0.096` | `+0.025` (`#10 / 28`) | `tahoe:Dimethyl sulfoxide` (`+0.096`) |
| `ITCM_MCF7_Costunolide` | `MCF-7` | `tahoe:Costunolide` | `#14 / 28` | `+0.047` | `+0.017` | `+0.089` (`#2 / 28`) | `tahoe:Ouabain` (`+0.089`) |
| `ITCM_MCF7_Dehydrocostus_lactone` | `MCF-7` | `tahoe:Dehydrocostus lactone` | `#28 / 28` | `+0.015` | `+0.045` | `+0.129` (`#1 / 28`) | `tahoe_mean_delta_global` (`+0.129`) |
| `ITCM_MCF7_Alantolactone` | `MCF-7` | `tahoe:Alantolactone` | `#20 / 28` | `+0.049` | `+0.035` | `+0.100` (`#1 / 28`) | `tahoe_mean_delta_global` (`+0.100`) |
| `ITCM_MCF7_Isoalantolactone` | `MCF-7` | `tahoe:Isoalantolactone` | `#16 / 28` | `+0.054` | `+0.035` | `+0.111` (`#1 / 28`) | `tahoe_mean_delta_global` (`+0.111`) |
| `ITCM_MCF7_Beta_Elemene` *(inert)* | `MCF-7` | `tahoe:Beta-Elemene` | `#6 / 28` | `-0.001` | `-0.107` | `-0.056` (`#12 / 28`) | `tahoe:Oleanolic acid` (`+0.143`) |
| `CIGS_MDAMB231_Costunolide` | `MDA-MB-231` | `tahoe:Costunolide` | `#13 / 28` | `+0.011` | `-0.008` | `+0.030` (`#8 / 28`) | `tahoe:Compound X3` (`+0.121`) |

---

## Scope, Biological Context, and Limitations

1. **`A549` `KEAP1` Loss-of-Function Genotype:** `A549` carries a homozygous `KEAP1` (`G333C`) mutation that constitutively activates NRF2 at baseline. In `A549_tahoe_pb`, canonical NRF2-regulated transcripts (`FTH1` rank `#33`, `FTL` `#70`, `TXNRD1` `#126`, `SQSTM1` `#411`, `AKR1C2` `#484`, `NFE2L2` `#585`) already appear inside the top-1,000 `Source:` prompt, while `KEAP1` sits at `#8575`. Accordingly, muted additional NRF2 induction for Tahoe in-distribution `Dimethyl fumarate` (`res_cos = +0.488` vs. `DMSO`) is biologically plausible in `A549`, and cross-cell-line comparisons against `KEAP1`-wild-type `MCF-7` (`ITCM_*`) reflect both model generalization limits and host-genotype differences. By contrast, `A549` is `TP53`-wild-type (`MDM2` baseline rank `#44`), so the `Nutlin-3a` vs. `Bardoxolone methyl` / `Dihydroparthenolide` p53 routing inversion occurs within a competent p53 background.
2. **Dataset Membership of `Nutlin-3a`:** `Nutlin-3a` is present in `SciPlex 3` and `LINCS L1000` rather than `Tahoe-100M`; its evaluation on `tahoe` therefore tests cross-dataset unseen-SMILES generalization rather than in-Tahoe recall.
3. **Sample Size and Single Baseline Context:** Each condition comprises two stochastic draws at `temperature = 0.7` (`max_new_tokens = 2048`) on `A549_tahoe_pb` at `10 uM`. Extending matched-pair benchmarks across `KEAP1`-wild-type / `TP53`-wild-type single-cell baselines and dose series is recommended for broader calibration studies.

---

## Repository Structure

```text
cellgemma-chemistry-bench/
├── LICENSE                                         # Apache License 2.0
├── README.md
├── data/
│   ├── a549_tahoe_pb_baseline.json                 # Native Tahoe-100M A549 control pseudobulk
│   ├── compounds_manifest.json                     # PubChem CIDs, SMILES, roles, training-set notes (29 conditions)
│   ├── mean_deltas/                                # Official tahoe & sciplex mean_delta_global vectors
│   └── wetlab_benchmarks.json                      # 8 wet-lab differential expression benchmarks
├── notebooks/
│   └── CellGemma_A549_Chemistry_Bench.ipynb        # Self-contained 58-run Colab A100 reproduction notebook
├── results/
│   ├── a549_58runs_merged.json                     # Raw Stage-1/Stage-2 outputs for all 58 A100 runs
│   └── benchmark_summary.json                      # Deterministic output of scripts/evaluate_benchmark.py
└── scripts/
    └── evaluate_benchmark.py                       # Zero-dependency Python 3 stdlib evaluator (<2s)
```

## License

Released under the [Apache License 2.0](LICENSE). `google/cellgemma-e4b` weights and `mean_delta_global.json` reference vectors are copyright Google DeepMind under Apache License 2.0.
