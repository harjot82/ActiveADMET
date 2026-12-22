# ActiveADMET

**Budget-aware active learning for experimental molecular property prediction under scaffold shift**

Independent research portfolio | Harjot Kaur

> **Release status: The full benchmark was executed in Google Colab. Complete results, figures, validation checks and reproducibility scripts are included in this repository.** The original exported results are included. A separate post-run audit verified file hashes, splits, acquisitions, final prediction metrics and summary calculations; the models were not independently re-fitted.

## Research question

Can uncertainty, molecular diversity, or their combination reduce predictive error more efficiently than random acquisition under an identical label budget? This retrospective experiment simulates sequential assays by revealing previously measured public labels only after acquisition. It does not perform new experiments, optimize therapeutic activity, or claim selective prodrug activation.

## Data and attribution

[OpenADMET–ExpansionRx challenge dataset](https://huggingface.co/datasets/openadmet/openadmet-expansionrx-challenge-data), [dataset DOI](https://doi.org/10.57967/hf/9687), [Zenodo archive](https://zenodo.org/records/21504733). Dataset copyright/attribution belongs to the original contributors (Expansion Therapeutics and OpenADMET); data are provided under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Original code is MIT licensed separately. No institutional or PhD data are used.

Pinned Hugging Face dataset revision: `6b898ccc43d10d25b230fb09e22a6e30c30022b5`. The prior ADMET-Bench execution reported 5,326 molecules in the original training partition and 2,282 in the challenge test partition. Prior training label counts: LogD 5,039; KSOL 5,128; HLM CLint 3,759; Caco-2 Papp A>B 2,157. The full Colab execution confirmed the training counts: 5,326 unique canonicalized structures, zero invalid SMILES, zero exact duplicates merged, and matching endpoint label counts. The original challenge test count is historical. The original challenge test is not downloaded for modelling.

| Endpoint | Source unit |
|---|---|
| LogD | dimensionless |
| KSOL | µM |
| HLM CLint | mL/min/kg |
| Caco-2 Papp A>B | 10⁻⁶ cm/s |

Source units are as documented by OpenADMET; no conversion or log transformation is applied. The source ML-ready values can contain assay ceilings/floors; no censoring-aware loss is fitted. Toxicity is not included.

## Methods

1. Parse and canonicalize isomeric SMILES with RDKit; remove invalid structures, median-aggregate exact structural duplicates, keep missing targets missing. No salt stripping or tautomer normalization.
2. Generate 20 RDKit descriptors plus 1024-bit radius-2 chirality-aware Morgan fingerprints (1,044 features). Random Forest uses training-only median feature imputation; no scaling required.
3. Split the original training structures once by Bemis–Murcko scaffold using GroupShuffleSplit (seed 2026; 20% of groups, not necessarily 20% of molecules). All acyclic molecules share the ACYCLIC group. One common partition applies across endpoints, with endpoint-specific availability filtering. Exact structure and scaffold overlap must be zero.
4. For each endpoint and seed, initialize the same 50 random pool labels for all four strategies. Fit a 64-tree Random Forest (sqrt feature subsampling, minimum leaf size 2, bootstrap on; fixed hyperparameters). Each round evaluates on the independent test set and then acquires 25 unused pool molecules. Stop at 500 total labels, including the initial 50. Test labels never affect acquisition or hyperparameters.
5. Repeat with five paired seeds (17, 42, 73, 101, 149). This gives 19 assessments per campaign (50 through 500), 80 paired campaigns and 1,520 model fits. This is repeated active-learning simulation, not K-fold CV.

| Strategy | Acquisition rule |
|---|---|
| Random | Uniform sampling without replacement |
| Uncertainty | Highest standard deviation of individual RF tree predictions |
| Diversity | Greedy max-min Tanimoto distance to labelled and newly selected batch molecules |
| Hybrid | Equal-weight percentile-rank combination of uncertainty and novelty; novelty updated during batch selection |

Uncertainty is a heuristic for ensemble disagreement, not calibrated predictive uncertainty. No acquisition routine receives candidate target labels. The oracle exposes labels only for selected candidates. The known availability of labels defines the retrospective eligible pool; real experiments may fail or be missing.

## Evaluation

Primary: normalized area under the MAE learning curve (trapezoidal integrated MAE divided by the budget span). Lower is better. This measures errors across the entire fixed budget, not only the final round. Secondary: MAE, RMSE, R² and Spearman at each budget, final performance, relative integrated MAE reduction versus paired random sampling, and first observed budget reaching the matched random strategy's final MAE (a retrospective diagnostic; unreached thresholds are missing). Mean ± seed SD describes variability conditional on one fixed scaffold split, not independent experimental replication or confidence intervals. Report all endpoints and strategies, including failures and negative improvements. Compare raw errors within endpoints only.

## Executed results

### Fixed scaffold test and eligible pool

| Endpoint | Pool labels | Test labels | Shared scaffolds |
|---|---:|---:|---:|
| LogD | 4,007 | 1,032 | 0 |
| KSOL | 4,023 | 1,105 | 0 |
| HLM CLint | 2,928 | 831 | 0 |
| Caco-2 Papp A>B | 1,668 | 489 | 0 |

The common partition contains 4,171 pool structures and 1,155 test structures before endpoint-specific filtering. All 80 paired acquisition campaigns completed 19 assessments; no held-out test molecule was acquired. The post-run audit checked all 24 original output hashes, 1,520 metric rows, 40,000 acquisition records and 69,140 final prediction records.

### Integrated MAE (primary endpoint)

Mean normalized area under the MAE learning curve across five seeds, with lower values indicating better data efficiency. Parentheses show sample SD across seeds.

| Endpoint | Random | Uncertainty | Diversity | Hybrid |
|---|---:|---:|---:|---:|
| LogD | **0.7237** (0.0116) | 0.7691 (0.0136) | 0.7454 (0.0135) | 0.7532 (0.0043) |
| KSOL | **85.512** (1.822) | 89.783 (1.506) | 87.513 (1.001) | 87.166 (0.272) |
| HLM CLint | **55.499** (1.745) | 60.478 (1.310) | 58.687 (2.632) | 58.819 (1.205) |
| Caco-2 Papp A>B | **6.952** (0.300) | 7.402 (0.370) | 7.199 (0.260) | 7.271 (0.273) |

### Final MAE at 500 labels

| Endpoint | Random | Uncertainty | Diversity | Hybrid |
|---|---:|---:|---:|---:|
| LogD | **0.6659** | 0.7075 | 0.6753 | 0.6793 |
| KSOL | **80.118** | 86.021 | 82.035 | 81.239 |
| HLM CLint | **53.250** | 58.780 | 56.291 | 56.070 |
| Caco-2 Papp A>B | **6.502** | 6.964 | 6.577 | 6.674 |

### Interpretation

Random acquisition yielded the lowest mean integrated MAE and lowest mean final MAE for every endpoint. Compared with its paired random baseline, uncertainty sampling increased integrated MAE by 5.02–9.05%, diversity by 2.36–5.92%, and hybrid by 1.97–6.06% (mean of seed-wise relative comparisons). Only two of 60 nonrandom endpoint–seed–strategy comparisons improved integrated MAE over their matched random runs (one HLM diversity and one KSOL hybrid). These are descriptive comparisons, not 60 independent statistical replicates. The results do not support a general label-efficiency advantage for these acquisition heuristics under this specific configuration.

A plausible explanation is that disagreement sampling preferentially selects atypical or noisy compounds, and diversity sampling emphasizes chemically distinct examples that may not represent the test distribution. Neither explanation has been tested here. The random baseline can retain a more representative sample of the eligible pool. The fixed scaffold holdout and raw-scale MAE may influence the observed ranking. Future work should evaluate additional scaffold partitions, calibrated uncertainty, alternative model families and cost-aware batch selection without modifying the fixed test set based on these results.

![LogD learning curves with seed SD](figures/01_MAE_learning.png)

![HLM CLint paired integrated MAE improvement](figures/03_efficiency.png)

All twelve original figures and complete seed-level results are included. See [run report](RUN_REPORT.md), [summary table](results/summary.csv) and [post-run checks](verification_report.json). The historical challenge holdout is not the test set used here.

## Run in Google Colab

Upload `ActiveADMET.ipynb`, select CPU, and use Runtime > Run all. Set RUN_MODE to "full" (default) for the research benchmark or "quick" for a one-seed/one-endpoint diagnostic. Full execution may take from tens of minutes to a few hours depending on Colab allocation. A fresh timestamped output folder avoids stale results. At completion, download the generated output ZIP. The notebook is standalone and does not require cloning this repository.

Alternatively install the dependencies and run:
```bash
python -m pip install -r requirements.txt
python active_admet.py --out ActiveADMET_outputs
python -m unittest discover -s tests
```

## Generated outputs

- `results/data_audit.json`, `endpoint_split_counts.csv`, `split_assignments.csv.gz`: data curation and leakage audit.
- `results/learning_curves.csv`, `curve_summary.csv`: individual runs and aggregate curves.
- `results/acquisitions.csv.gz`: unique selected molecule IDs, rounds and acquisition scores (scale varies by strategy).
- `results/final_predictions.csv.gz`: measured versus predicted test values at budget 500.
- `results/paired_efficiency.csv`, `summary.csv`: matched-seed comparisons.
- `results/provenance.json`: dataset revision, versions, seeds and validated invariants.
- `figures/`: MAE and R² learning curves with seed SD, paired integrated-error reduction (12 PNGs for full run, 300 DPI).
- `RUN_REPORT.md`, `run_status.json`, `sha256.json`: real run report, completion state and file integrity hashes.

Compressed tables can be read directly with pandas. The bundled test log is explicitly synthetic and is not research evidence. The included real-data results come from the completed Colab run. To reproduce the post-run audit, run `python verify_outputs.py` from the repository root. The audit is recorded in `verification_report.json`. Exact executed package versions are recorded in provenance and `requirements-executed.txt` (direct dependencies, not a complete dependency lock).

## Limitations

The fixed scaffold partition is not a temporal or prospective evaluation; other partitions may yield different performance. Exact canonicalization does not remove all near-duplicates or salts. Differences in test distributions and assay coverage may affect apparent generalization. Raw-scale clearance and solubility may be skewed; censored values and nonrandom missingness can bias comparisons. Forest tree disagreement is not a validated estimate of epistemic or aleatoric uncertainty; similarity-based novelty ignores assay cost heterogeneity. Batch selection uses equal cost per observed label, not lab time or synthesis feasibility. Fixed model settings are not optimized. No claim of statistical superiority is inferred from five seeds. The source data were used in ADMET-Bench, so this is not a new independent external data source. AI-assisted code was developed for the author's review, execution and learning.

## Related research

- Reker and Schneider, *Active-learning strategies in computer-assisted drug discovery*, Drug Discovery Today (2015), DOI: 10.1016/j.drudis.2014.12.004.
- Hirschfeld et al., *Uncertainty Quantification Using Neural Networks for Molecular Property Prediction* (2020), https://arxiv.org/abs/2005.10036.
- Dataset challenge tutorial: https://github.com/OpenADMET/ExpansionRx-Challenge-Tutorial.

MIT applies to original project code; CC BY 4.0 and original attribution apply to source data and derived tables containing source measurements/structures.
