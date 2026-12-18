# ML4FG expanded rerun status

Last verified 2026-11-06 at 11:48 p.m. America/New_York. This is an execution status report, not a completed benchmark.

Notebook: https://colab.research.google.com/drive/1VCYC1PECOTU8cyMM4IT84larqpgTW1Cz

Saved run folder: https://drive.google.com/drive/folders/1heI7Lbs-EC2CCJ4pKFzearKWeG6tTMvy

Drive is mounted. The A100 runtime has 40 GB GPU memory and 83 GB system RAM. Both isolated Python 3.11 environments passed CUDA import checks. No existing ML4FG counts/results were found in the mounted Drive, so the run fetched fresh source data. No repository credentials were copied to Colab.

## Verified execution

| Work | Last verified state |
|---|---|
| Brisc | Completed on 20,000 sampled AIDA/OneK1K cells; coordinates, plots, cell metadata and manifest saved under brisc_exploratory. |
| scGPT | Fresh embeddings completed: 330,681 cells × 512 features, finite values. Settings A–D evaluation is running; last log is fitting the train-only EUR PCA comparator. |
| TranscriptFormer | Environment ready; TF-Sapiens and TF-Metazoa queued after scGPT. No new TF results verified yet. |
| CIMA | RNA H5AD download running; last visible progress 5.74 GB of 47.61 GB. Raw-count preparation and both model evaluations queued. |
| Japanese catalog | Single-donor Colab reader check passed, including author-reported RNA UMI totals. Full 88-donor RNA preparation running; both model evaluations queued. |
| OASIS | Blocked: user does not yet have approved RNA access. |

Brisc uses a joint exploratory fit and is not the train-only PCA benchmark. Output folder: https://drive.google.com/drive/folders/1sojqnoi1zPySZxmDI94Wt7K5lPxvx-lo

Jobs run inside the live Colab runtime and depend on that runtime remaining connected. Daemon threads are not an independent cloud scheduler. Status JSON and logs are saved to Drive. Safari screen capture failed after these checks; Drive reads confirmed that the final code patch was saved. No completed model metrics are claimed.

## RNA cohort definitions

### CIMA

Resource: https://db.cngb.org/trueblood/cima/resource

The public release has 6,484,974 RNA cells and 36,326 genes. The study total is 428 people, while the RNA file and modality metadata contain 421 RNA donors. The separate ATAC release has 3,762,242 cells across 401 donors. These modalities must not be counted as 10 million RNA cells.

Preparation uses integer-valued raw UMI counts from layers/counts, not normalized X, and samples at most 300 cells per RNA donor with seed 0. Unambiguous cell-type labels map to the existing ML4FG classes; excluded labels are reported. TranscriptFormer maps symbols to unique Census Ensembl IDs and uses an actual checkpoint-supported assay or explicit unknown token. It must fail rather than falsely call DNBelab C4 a 10x assay.

### Japanese catalog

Paper: https://www.nature.com/articles/s42003-026-10518-z

Processed release: https://ddbj.nig.ac.jp/public/ddbj_database/gea/experiment/E-GEAD-1000/E-GEAD-1053/

The published supplementary sample table contains 143 sample records for 105 unique participants, including repeat visits. Intersecting its RNA flags with available per-sample TARs produces 88 canonical donors with downloadable RNA and per-cell annotation. The included JSON manifest records the exact subset; results must be described as an 88-donor subset, not all 105 participants. One visit per donor prevents repeated visits from being treated as independent donors.

The 346.8 GB outer ZIP exceeds the runtime disk. The reader uses HTTP ranges and streams individual TARs, retains RNA counts and cell annotations, and skips ATAC entries. It verifies nonnegative integer counts, barcode alignment, duplicate identities and agreement with the authors' nCount_RNA totals before taking at most 300 cells per donor. The Colab streaming compatibility fix passed a 10-cell donor check; the full cohort has not yet completed.

### OASIS

Paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC12339405/

OASIS includes 235 Japanese participants: 147 healthy participants and 88 COVID-19 patients. EGA EGAS00001008016 is its genotype release. The RNA releases require controlled access, including JGAS000783 / JGAD000925 and earlier component releases. The user confirmed that access has not been obtained. No OASIS RNA model evaluation has been run or represented by genotype/eQTL data.

## Reproducibility and limitations

Source notebooks come from repository commit 4b3b46034e97e671c1f332cc57acfa5abe7226c2. Saved notebook outputs were stripped. The runner executes the original scientific cells and Settings A–D, omits ad hoc debug overrides and the independent optional MS benchmark, preserves both TF models, and leaves uncertain TF pretraining exposure marked UNKNOWN.

External cohorts are held out from source probe training. Source donor train/validation splits select probe regularization. External outputs include row identities, label coverage, predictions, metrics and donor bootstrap intervals when execution completes. These are label-transfer evaluations; cohort, assay and population differences should not be interpreted as causal ancestry effects.

All packaged Python scripts passed syntax checks. Runtime evidence is limited to the stages described above; a successful syntax check or single-donor check does not establish a successful full benchmark. No changes have been pushed to GitHub.
