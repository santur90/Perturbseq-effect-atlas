# Genome-scale Perturb-seq Effect Atlas

A reproducible computational framework for modeling CRISPR perturbation effects, identifying functional gene modules, and benchmarking phenotype-based functional prioritization, held-out response prediction and cross-cell-line transfer from genome-scale Perturb-seq data.

**Project focus:** Perturb-seq · CRISPR screens · single-cell genomics · perturbation modeling · functional genomics · network analysis · dimensionality reduction · protein complexes · cross-cell-line transfer · benchmarking · reproducible bioinformatics

This project analyzes the K562 genome-scale CRISPRi Perturb-seq dataset from Replogle et al. to quantify transcriptional perturbation effects and ask a practical functional-genomics question:

> **Can transcriptome-wide perturbation phenotypes recover known gene-function relationships, prioritize held-out CORUM complex annotations, and help predict the response of withheld genes?**

The workflow combines perturbation-aware quality control, technical-confounder correction, dimensionality reduction, cosine-similarity networks, Leiden clustering, independent validation against curated CORUM protein complexes, a held-out response-prediction benchmark, and a comparison of linear (PCA) and nonlinear (autoencoder) representations.

A final extension asks whether a perturbation response measured in one cell line predicts the response to the same perturbation in another: the K562-essential and RPE1-essential screens from the same study are aligned and evaluated in both directions.

---

## Key results

- Processed **11,258 perturbation profiles**; initial QC catalogued approximately **9,867 unique target identifiers**. This is not a count of successfully modeled genes: some identifiers could not be parsed, and downstream analyses apply additional eligibility filters.
- Identified a strong dependency between naïve transcriptome-wide effect magnitude and perturbation cell count (Spearman ρ = -0.860), and corrected it using non-targeting controls (ρ = 0.038 after adjustment).
- Recovered coherent functional modules including ribosome, mitochondrial ribosome, proteasome, RNA polymerase II, respiratory complex I, and RNA exosome perturbations.
- Constructed gene-level perturbation embeddings for **2,670 responsive genes**, of which **928** have curated CORUM annotations across **491 retained CORUM complexes**.
- **Functional neighbor recovery.** A same-complex gene was the top-ranked neighbor for **42.2%** of query genes (0.58% under 100 gene-label permutations), and appeared within the top 5 / 10 / 20 neighbors for **60.8% / 65.7% / 71.4%**.
- **Held-out complex prioritization.** Top-1 / Top-5 / Top-10 accuracy of **41.6% / 62.4% / 67.1%**, MRR **0.50**.
- **Pairwise same-complex prediction.** AUROC **0.820**, average precision **0.378** at 1.73% positive prevalence (**21.8×** over prevalence).
- **Held-out response prediction.** Using only CORUM membership as features, predicted responses of withheld genes had Pearson correlation **0.433** (ridge) versus **0.299** for a training-mean baseline (paired difference +0.134, 95% CI 0.124 to 0.144). No gene-specific generalization was found when all complexes of a test gene were withheld.
- **Representation comparison.** A 50-dimensional denoising autoencoder was comparable to slightly better than 50-dimensional PCA on the CORUM benchmark (pairwise AP +0.020, 95% CI 0.010 to 0.030); several other metrics were not distinguishable from PCA.
- **Cross-cell-line transfer (K562-essential and RPE1-essential).** On 1,790 shared perturbed genes and 7,226 shared response genes, a PCA-to-PCA ridge mapping predicted the gene-specific part of the response in the other cell line with residual cosine **0.510** (K562 to RPE1) and **0.413** (RPE1 to K562), versus 0.017 and 0.020 for a control with shuffled gene correspondence. Gains in raw Pearson correlation over the target-line mean response were smaller (+0.057 and +0.139), because the shared response accounts for much of the raw correlation.
- 76 unit tests on small synthetic datasets and a CI workflow cover the benchmark, split, bootstrap, adjustment and cross-cell logic.

The held-out complex benchmark ranks CORUM annotations by similarity-weighted votes from phenotype neighbors. The query's CORUM annotation is used to score the ranking, not to generate it. This is a held-out complex-prioritization benchmark, not a claim of de novo or unknown gene-function discovery.

---

## Benchmark summary

![CORUM benchmark](results/figures/07_portfolio_summary.png)

Perturbation-effect similarity substantially outperformed permuted gene labels for recovery of curated protein-complex relationships.

The pairwise benchmark is highly imbalanced, with only 1.73% positive gene pairs. For this reason, average precision is emphasized alongside AUROC. The observed AP of 0.378 corresponds to approximately **21.8-fold enrichment over positive prevalence**.

The held-out complex-prioritization benchmark withholds each query's CORUM annotation from the neighbor vote and evaluates the ranked complexes against that annotation. Since the candidate labels come from curated, annotated neighbors, this evaluates recovery and prioritization of known complex membership; it does not establish function for genes with no known annotation.

---

## Biological effect landscape

![Perturbation modules](results/figures/04_perturbation_modules.png)

Genome-scale perturbation phenotypes form structured neighborhoods in transcriptional-effect space. Known functional gene groups occupy distinct regions of the embedding, including cytosolic ribosome, mitochondrial ribosome, proteasome, respiratory complex I, RNA polymerase II and RNA exosome.

These gene-name groups are used as biological sanity checks. Formal benchmarking is performed independently using curated CORUM protein-complex annotations. Many weakly responsive perturbations occupy a central region that Leiden clustering splits into large, mostly non-functional clusters, so the cluster count is not reported as a number of functional modules.

---

## Why perturbation-effect QC matters

A naïve transcriptome-wide effect score (L2 norm of the effect vector) showed a strong dependency on the number of cells contributing to each perturbation profile:

**Spearman ρ = -0.860**

Non-targeting controls followed the same curve, so raw effect magnitude could not be interpreted directly as biological perturbation strength. I modeled the non-targeting-control background as a smooth function of cell count and computed a cell-count-adjusted effect score. After adjustment:

**Spearman ρ = 0.038**

![Adjusted effect score](results/figures/03_adjusted_effect_score.png)

This prevents low-cell-count perturbations from being systematically prioritized simply because their estimated profiles are noisier. The adjusted score is a descriptive perturbation-strength metric rather than an inferential statistical z-score; a large fraction of targeting perturbations exceed a score of 3, so it is not used as a significance threshold.

---

## Strong transcriptional effects improve functional recovery

Known-complex perturbations that were recovered within coherent transcriptional neighborhoods had substantially larger adjusted effects than members that remained scattered.

![Recovered versus scattered](results/figures/05_in_module_vs_scattered.png)

Median adjusted effect score:

- recovered / in-module members: **20.74**
- scattered members: **5.11**
- Mann–Whitney P = **3.4 × 10⁻¹⁴**

The corresponding groups did not differ comparably in target knockdown efficiency or in the number of cells contributing to the profile. Within this benchmark, recovery of known functional relationships is therefore associated with the strength of the measured transcriptional phenotype rather than greater cell coverage or detectably stronger target knockdown.

---

## Analysis workflow

```text
Replogle et al. genome-scale Perturb-seq
                    │
                    ▼
          Perturbation-level QC
                    │
                    ▼
      Detect technical confounding
                    │
                    ▼
 Non-targeting-control background model
                    │
                    ▼
  Cell-count-adjusted effect strength
                    │
                    ▼
     PCA / autoencoder representation
                    │
                    ▼
        Cosine similarity / kNN
                    │
        ┌───────────┼────────────┐
        ▼           ▼            ▼
 Leiden modules  Gene neighbors  CORUM-feature
        │           │            response model
        ▼           ▼            │
  Known-complex  Held-out        ▼
    recovery     complex      Held-out response
                 prioritization   prediction
        └───────────┬────────────┘
                    ▼
             CORUM benchmark

K562-essential + RPE1-essential screens
                    │
                    ▼
   Align shared genes and response genes
                    │
                    ▼
   Cross-cell transfer, residual metrics
```

---

## Data

The main analysis uses the genome-scale K562 CRISPRi Perturb-seq resource from Replogle et al. (see References). It starts from the processed genome-wide K562 bulk perturbation matrices rather than reprocessing raw sequencing reads:

```text
11,258 perturbation profiles × 8,248 measured genes
```

The normalized matrix contained non-finite values affecting 73 genes. These genes were excluded from downstream analysis rather than imputed as zero. Perturbation-level metadata (filtered cell number, target-expression fold change, leverage score, energy-test P value and others) are provided with the matrices. Energy-test P values are reported with a floor of 1e-4, so they are not used to rank perturbations against one another.

CORUM annotations are the Human core set. Complexes were retained if they had 3 to 50 members and at least 3 members represented in the responsive Perturb-seq set (491 complexes, 928 annotated genes).

The cross-cell-line analysis uses different input files (K562-essential and RPE1-essential single-cell data, processed separately); see its section below.

Large source matrices are not stored in this repository.

---

## Methods

### Perturbation embedding

Each perturbation is represented by its transcriptome-wide response. Responsive perturbations used for the functional benchmarks satisfy:

```text
adjusted effect score >= 5
energy-test P <= 0.001
QC pass (>= 25 filtered cells)
```

These thresholds define the analysis subset and are analysis choices, not genome-wide statistical significance thresholds. Multiple promoter-specific perturbations of the same gene are collapsed to one median embedding so that P1/P2 perturbations of one gene cannot appear as each other's functional neighbors.

### Network and modules

A cosine k-nearest-neighbor graph is built on the PCA embedding and partitioned with Leiden clustering. A resolution sweep (0.5 to 8) on the responsive-only graph showed that mean family recovery plateaued above resolution 4 (mean best F1 0.504 at 4, 0.516 at 8), so I did not tune further. Module analysis is exploratory; CORUM provides the independent quantitative benchmark.

### CORUM benchmark

CORUM annotations are not used to construct the embeddings or neighbor graph.

- **Nearest-neighbor recovery:** a neighbor is a hit if it shares at least one retained CORUM complex with the query.
- **Held-out complex prioritization:** neighbors vote for their complexes, weighted by cosine similarity; the query's own annotation is used only for scoring. Ties between equally supported complexes are broken by complex ID so results are reproducible.
- **Pairwise benchmark:** cosine similarity is evaluated as a classifier of shared-complex membership (7,460 positive and 422,668 sampled negative pairs).
- **Permutation baseline:** gene identities are permuted across fixed embeddings (100 permutations).

| Metric | Score |
|---|---:|
| Top-1 accuracy | 0.416 |
| Top-5 accuracy | 0.624 |
| Top-10 accuracy | 0.671 |
| MRR | 0.50 |
| Pairwise AP (prevalence 0.0173) | 0.378 |
| Pairwise AUROC | 0.820 |

| k | Perturb-seq hit rate | Permuted baseline (mean ± SD) |
|---:|---:|---:|
| 1 | 0.422 | 0.0058 ± 0.0026 |
| 5 | 0.608 | 0.0294 ± 0.0061 |
| 10 | 0.657 | 0.0571 ± 0.0090 |
| 20 | 0.714 | 0.1095 ± 0.0115 |

---

## Held-out perturbation-response prediction

![Held-out prediction](results/figures/08_heldout_prediction.png)

In the bottom-right panel, the ridge correlation (about 0.12) arises because all test genes receive the same constant offset vector; it is not gene-specific.

Using only curated CORUM complex membership as features (no phenotype of the held-out gene), I predicted the transcriptome-wide response (8,175 genes) of withheld genes in 5-fold cross-validation over 928 annotated genes. Models were a training-mean baseline, a Jaccard-weighted complex-neighbor average, ridge regression (regularization chosen by cross-validation within the training set), and ridge with row-shuffled features as a negative control.

**Gene holdout.** Both models outperformed the training-mean baseline:

| Method | Pearson | Difference vs. mean (95% bootstrap CI) | Genes improved | Top-100 gene overlap |
|---|---:|---|---:|---:|
| Training mean | 0.299 | n/a | n/a | 0.172 |
| Complex-neighbor mean | 0.423 | +0.124 (0.111 to 0.137) | 70% | 0.349 |
| Ridge (CORUM features) | 0.433 | +0.134 (0.124 to 0.144) | 76% | 0.336 |
| Ridge (shuffled features) | 0.299 | 0.000 (-0.0001 to 0.0002) | 51% | 0.171 |

Correlation after removing the training mean was 0.352 for neighbor averaging and 0.347 for ridge, indicating signal beyond the shared stress response. The two models were not compared against each other. Prediction was more accurate for genes with stronger transcriptional effects (ridge Pearson 0.25, 0.44 and 0.61 across effect-strength tertiles). Absolute gain over the baseline also rose with effect strength, but the ratio to the baseline was similar across tertiles (about 1.3 to 1.4), consistent with higher signal-to-noise for strong perturbations rather than evidence that the model learns more for them.

**Complex-disjoint holdout.** When no member of a test gene's complexes was present in training, neighbor averaging reduced exactly to the training mean. Ridge showed a small Pearson gain (+0.013) but almost no gain in top-100 overlap (+0.003), and improved only 49% of genes. In a 3-fold check, its predictions were a single constant vector across test genes (standard deviation about 1e-6), so I do not interpret this as gene-specific generalization.

This model performs imputation within known complexes. It does not generalize to functional modules without known members, and it is not a virtual-cell model.

---

## Linear versus nonlinear representation

![Autoencoder vs PCA](results/figures/09_autoencoder_vs_pca.png)

I replaced the 50-dimensional PCA embedding with a 50-dimensional denoising autoencoder (PyTorch), trained without CORUM labels on the same QC-passing perturbations, and re-ran the identical CORUM evaluation on the same 2,670 genes. Hyperparameters were not tuned on the benchmark. Early stopping used reconstruction error on a held-out 10% of perturbations. The y-axes in the figure do not start at zero; the differences between PCA and the autoencoder are small (see the intervals below).

| Representation | Top-1 hit | Top-20 hit | Held-out Top-10 | Pairwise AP | Pairwise AUROC |
|---|---:|---:|---:|---:|---:|
| Autoencoder-50 (5 seeds, mean ± SD) | 0.436 ± 0.007 | 0.729 ± 0.006 | 0.688 ± 0.009 | 0.398 ± 0.007 | 0.830 ± 0.004 |
| PCA-50 (single run) | 0.422 | 0.714 | 0.671 | 0.378 | 0.820 |
| Raw effect vector, cosine | 0.384 | 0.708 | 0.660 | 0.245 | 0.802 |

In a paired gene-level bootstrap (500 draws; autoencoder averaged over seeds minus PCA), the 95% interval excluded zero for pairwise AP (+0.020; 0.010 to 0.030), held-out Top-10 (+0.017; 0.005 to 0.029), Top-20 hit rate (+0.014; 0.003 to 0.026) and held-out MRR (+0.012; 0.002 to 0.021), but included zero for Top-1 hit rate (+0.014; -0.002 to 0.030) and held-out Top-1 (+0.008; -0.006 to 0.021). Every individual seed was above PCA on Top-1 hit rate and pairwise AP.

These intervals treat genes as independent although genes in the same complex are correlated, and metrics were not corrected for multiple comparisons, so the intervals are likely too narrow. I interpret the result as comparable to slightly better than PCA, not as a clear improvement. Cosine similarity on the raw effect vector was lower (pairwise AP 0.245).

---

## Case studies: genes reported in Replogle et al. 2022

![Case studies](results/figures/11_case_studies.png)

As a consistency check, I asked whether five genes reported in the original study have nearest neighbors in the perturbation-effect embedding that are enriched for the matching reference set: CCDC86, ZNF236 and SPATA5L1 (ribosome biogenesis), C7orf26 (transcription) and TMEM242 (mitochondrial respiration). The pairings were fixed before testing. Reference sets were the GO ribosome-biogenesis set (MSigDB `GOBP_RIBOSOME_BIOGENESIS`, ribosomal-protein genes removed; none of the three case genes is a member), the Integrator complex (INTS genes) and the respiratory chain (NDUF, UQCR, COX, SDH and ATP5 genes). The case gene was excluded from its own reference set.

Because strongly responding genes share part of their response, I added a sensitivity analysis after seeing the first results. In it, random comparison sets were drawn to match the reference set's distribution of effect strength (10 quantile bins).

| Gene | Reference set (members in embedding) | Top-20 neighbors in set | Expected, matched null | P (matched) |
|---|---|---:|---:|---:|
| CCDC86 | GO ribosome biogenesis (181) | 13 | 2.7 | <= 0.0001 |
| ZNF236 | GO ribosome biogenesis (181) | 11 | 3.0 | <= 0.0001 |
| SPATA5L1 | GO ribosome biogenesis (181) | 9 | 1.6 | <= 0.0001 |
| C7orf26 | Integrator (14) | 3 | 0.16 | 0.0006 |
| TMEM242 | Respiratory chain (55) | 7 | 0.45 | <= 0.0001 |

P-values come from 10,000 permutations and cannot be smaller than 0.0001; they vary slightly between runs. The pre-specified tests without effect-strength matching were also significant (P <= 0.003, Bonferroni threshold 0.01 for 5 tests).

- **Specificity.** No other gene and reference-set pair was enriched among the top-20 neighbors (matched overlap P >= 0.48), apart from the full-set version of the ribosome-biogenesis test, which is the same test as the primary one without removing ribosomal proteins.
- **C7orf26 is the weakest case.** Its result rests on three Integrator subunits (INTS10, INTS13 and INTS14), and its mean-similarity test did not meet the corrected threshold under the matched null (P = 0.020 versus 0.01).
- **TMEM242.** The respiratory-chain neighbors among its 15 nearest genes were all ATP synthase genes, together with several mitochondrial ribosomal-protein genes. The signal is therefore not evidence for the whole respiratory chain.
- **Mean similarity is not specific.** Even with matching, CCDC86, ZNF236 and SPATA5L1 were more similar to cytosolic ribosomal proteins than matched random sets were (z 11 to 14), yet 0, 2 and 1 of those proteins were among their 20 nearest neighbors. Specificity is therefore judged from nearest-neighbor overlap, not from mean similarity.

These assignments come from the same dataset the original paper analyzed, the matched null was added after inspecting results, and some reference sets are defined by gene-name prefix. This is a consistency check, not an independent replication, and it does not establish gene function.

### Reference gene set (not included in this repository)

The ribosome-biogenesis case study uses the MSigDB human gene set `GOBP_RIBOSOME_BIOGENESIS` (GO:0042254), release v2026.2.Hs. Download it from the [MSigDB gene set page](https://www.gsea-msigdb.org/gsea/msigdb/geneset_page.jsp?geneSetName=GOBP_RIBOSOME_BIOGENESIS) (free registration) and save it as `data/reference/GOBP_RIBOSOME_BIOGENESIS.v2026.2.Hs.gmt`. The file is git-ignored. Cite Subramanian et al. 2005 and Liberzon et al. 2011/2015 as described on the MSigDB site.

---

## Cross-cell-line transfer: K562-essential and RPE1-essential

![Cross-cell-line transfer](results/figures/13_cross_cell_transfer.png)

This extension asks whether a perturbation response measured in one cell line can predict the response to the **same held-out perturbation** in the other cell line. It uses the K562-essential and RPE1-essential screens from Replogle et al., processes both from single cells with the same pseudobulk pipeline, and restricts evaluation to shared perturbed genes and shared measured response genes. The K562-essential data are a separate input from the genome-wide K562 matrices analyzed above.

It is a cross-cell-context transfer benchmark on shared **DepMap-essential** perturbations. It is not a genome-wide RPE1 evaluation, prediction for perturbation identities without a source-line response, or a virtual-cell model.

### Data (not included in this repository)

Download the scPerturb v1.4 files `ReplogleWeissman2022_K562_essential.h5ad` and `ReplogleWeissman2022_rpe1.h5ad` from Zenodo record 13350497 (CC BY 4.0). The download script verifies the published MD5 checksums.

```bash
bash scripts/download_cross_cell_data.sh data/raw
python scripts/12_prepare_cross_cell_matrices.py \
  --k562-h5ad data/raw/ReplogleWeissman2022_K562_essential.h5ad \
  --rpe1-h5ad data/raw/ReplogleWeissman2022_rpe1.h5ad
python scripts/13_cross_cell_line_transfer.py \
  --k562-matrix data/processed/k562_essential_effects.npz \
  --rpe1-matrix data/processed/rpe1_essential_effects.npz
```

### Setup

- **Alignment.** K562-essential: 2,003 retained perturbations × 8,563 response genes. RPE1-essential: 2,122 retained perturbations × 8,749 response genes. After alignment: **1,790 shared perturbed genes × 7,226 shared response genes**, with no further genes dropped for non-finite values.
- **Models.** (1) Target-line training mean; (2) source response used directly; (3) per-response-gene calibration; (4) source-line k-nearest-neighbor transfer (20 neighbors); (5) PCA-to-PCA ridge mapping (50 components per cell line); (6) the same ridge with shuffled gene correspondence, as a negative control.
- **Fitting.** Within each fold, the target training mean, both PCAs and the ridge mapping (penalty fixed at 10, not tuned on the test folds) are fitted on the training genes only; test genes are only transformed. The shuffled-correspondence control permutes the training genes' target responses relative to their source responses before fitting, while the test inputs and test truths are left intact.
- **Evaluation.** 5-fold cross-validation split by perturbed gene (358 test genes per fold), so a test gene never appears in model fitting. The perturbed gene's own expression coordinate is excluded from scoring. Confidence intervals are 95% bootstrap intervals over genes (1,000 draws). Run settings are written to `results/tables/cross_cell_run_metadata.json`.
- **Primary metric: residual cosine.** The target-line training mean alone already correlates with held-out responses (raw Pearson 0.491 for K562 to RPE1 and 0.244 for RPE1 to K562), because essential-gene knockdowns share part of their response. I therefore subtract the target-line training mean from both the observed and the predicted response and compute cosine similarity of the remainders. The training mean scores 0 by definition, so a model earns credit only for gene-specific signal. A residual cosine of 0.5 means the predicted and observed gene-specific vectors point in similar directions; it is not the fraction of variance explained.

### Results

Residual cosine, mean with 95% bootstrap interval over genes (1,790 genes):

| Method | K562 to RPE1 | RPE1 to K562 |
|---|---:|---:|
| Target training mean | 0 (by definition) | 0 (by definition) |
| Source response used directly | 0.245 (0.227 to 0.263) | 0.162 (0.155 to 0.171) |
| Per-response-gene calibration | 0.268 (0.259 to 0.277) | 0.241 (0.234 to 0.250) |
| Source-line kNN transfer | 0.268 (0.244 to 0.290) | 0.303 (0.289 to 0.319) |
| **PCA-to-PCA ridge** | **0.510 (0.493 to 0.527)** | **0.413 (0.401 to 0.425)** |
| PCA-to-PCA ridge, shuffled gene correspondence | 0.017 (-0.000 to 0.033) | 0.020 (0.010 to 0.030) |

Raw Pearson correlation, mean (difference from the target training mean):

| Method | K562 to RPE1 | RPE1 to K562 |
|---|---:|---:|
| Target training mean | 0.491 | 0.244 |
| Source response used directly | 0.193 (-0.298) | 0.193 (-0.051) |
| Per-response-gene calibration | 0.507 (+0.016) | 0.292 (+0.048) |
| Source-line kNN transfer | 0.538 (+0.046) | 0.364 (+0.120) |
| **PCA-to-PCA ridge** | **0.548 (+0.057)** | **0.383 (+0.139)** |
| PCA-to-PCA ridge, shuffled gene correspondence | 0.486 (-0.006) | 0.226 (-0.017) |

Top-100 response-gene overlap and sign agreement, listed as overlap / sign agreement (both are computed on residuals, i.e. response minus the target-line training mean, and exclude the perturbed gene's own coordinate, leaving 7,225 genes). **Overlap** is the fraction of the 100 genes with the largest absolute observed residual that are also among the 100 genes with the largest absolute predicted residual; the sign is ignored and chance is about 0.014 (100 of 7,225). **Sign agreement** is the fraction of those 100 observed genes for which the predicted residual has the same sign (chance is about 0.5):

| Method | K562 to RPE1 | RPE1 to K562 |
|---|---:|---:|
| Source response used directly | 0.352 / 0.677 | 0.127 / 0.668 |
| Per-response-gene calibration | 0.266 / 0.699 | 0.184 / 0.706 |
| Source-line kNN transfer | 0.380 / 0.666 | 0.251 / 0.731 |
| **PCA-to-PCA ridge** | **0.441 / 0.847** | **0.278 / 0.831** |
| PCA-to-PCA ridge, shuffled gene correspondence | 0.232 / 0.507 | 0.124 / 0.516 |

The training mean predicts no residual, so these two metrics are not meaningful for it; the shuffled control is the reference.

- **The learned mapping was best on every metric in both directions**, and the shuffled control was near zero on residual cosine and at about chance on sign agreement (0.51 to 0.52). The gene-specific signal therefore depends on the true correspondence between source and target responses.
- **Reusing the source response directly was weaker**, and in raw Pearson it was below the target training mean in both directions. Transfer needed a learned mapping.
- **Gains in raw Pearson were modest in the K562 to RPE1 direction (+0.057)** even though the gene-specific component was predicted with residual cosine 0.51, because the shared response dominates the raw correlation there. Both views are reported so the two are not confused.
- **Overlap of top-100 genes ignores sign and should be read against the shuffled control (0.23 and 0.12), not against zero or the training mean.** The shuffled model is far above the chance level of about 0.014, probably because genes with large loadings in the target-line PCA are also the genes that respond most strongly (I did not test this). Sign agreement, which is at chance for the shuffled control (0.51 to 0.52), is the more informative of the two. The training mean has an all-zero residual, so its overlap reflects an arbitrary fixed gene set and its sign agreement is 0 by construction.
- **Transfer was asymmetric** (0.510 versus 0.413), and the baselines differ between directions (raw Pearson of the target mean 0.491 versus 0.244). I did not investigate the cause.

### Conservation of functional neighborhoods

For each of the 1,790 shared genes, I compared its 20 nearest perturbation neighbors in K562 with those in RPE1. On average 3.7 neighbors were shared (mean Jaccard 0.118) versus a Jaccard of 0.0058 under random pairing (95% interval 0.0052 to 0.0064), about 20-fold higher. The permutation P was 0.001, the smallest value 1,000 permutations can give. The mean per-gene correlation between the two cell lines' observed responses was 0.205 (median 0.168). Neighborhood structure is therefore partly conserved, and the two cell lines are related but not equivalent. Panel B shows the per-gene K562–RPE1 Pearson correlation used in the transfer benchmark, with the perturbed gene's own expression coordinate excluded (mean 0.193). Because Pearson correlation is symmetric, the same quantity applies to both transfer directions and is shown once. Panel C uses the correlation computed for the neighborhood-conservation analysis (mean 0.205), which includes the perturbed gene's own expression coordinate.

### Limitations specific to this analysis

- Only shared DepMap-essential perturbations are covered, measured at one time point; this is not a genome-wide RPE1 evaluation.
- A test gene needs a measured response in the source cell line, so this is not prediction for unseen perturbation identities.
- Folds are random by gene, so genes from the same protein complex can appear on both sides of a split. A complex-disjoint version of this benchmark is not reported here.
- Bootstrap intervals are over genes and do not account for correlation between genes in the same complex, so they are probably too narrow.
- The cause of the asymmetry between the two directions was not investigated.

---

## Repository structure

```text
perturbseq-effect-atlas/
├── config/
├── data/
│   ├── raw/                 # downloaded matrices, not tracked
│   ├── processed/           # derived matrices, not tracked
│   └── reference/           # CORUM table (MSigDB gene set not tracked)
├── results/
│   ├── figures/
│   └── tables/
├── scripts/
│   ├── 01_qc.py
│   ├── 02_effect_matrix.py
│   ├── 03_adjust_effect_score.py
│   ├── 04_network.py
│   ├── 05_module_diagnostics.py
│   ├── 06_corum_benchmark.py
│   ├── 07_make_portfolio_figures.py
│   ├── 08_heldout_perturbation_prediction.py
│   ├── 09_autoencoder_benchmark.py
│   ├── 10_paired_bootstrap.py
│   ├── 11_case_studies.py
│   ├── download_cross_cell_data.sh
│   ├── 12_prepare_cross_cell_matrices.py
│   └── 13_cross_cell_line_transfer.py
├── src/perturbseq_atlas/
│   └── cross_cell.py
├── tests/
├── .github/workflows/ci.yml
├── CITATION.cff
├── LICENSE
├── environment.yml
├── pyproject.toml
├── Makefile
└── README.md
```

---

## Reproduce the analysis

### 1. Environment

```bash
conda create -n perturbseq python=3.11 -y
conda activate perturbseq
pip install -e ".[dev,deep,network]"
```

Run every command below, including the tests, inside this environment. Outside it the PyTorch, Scanpy and AnnData imports fail.

### 2. Data

Download the K562 genome-wide matrices from the Replogle et al. resource ([https://gwps.wi.mit.edu/](https://gwps.wi.mit.edu/)) and place them in `data/raw/`:

```text
K562_gwps_raw_bulk_01.h5ad
K562_gwps_normalized_bulk_01.h5ad
```

The CORUM Human core table is stored at `data/reference/corum_human_core.csv` (retrieved with `BioPlex::getCorum(set = "core", organism = "Human")`).

The cross-cell-line files are downloaded by `scripts/download_cross_cell_data.sh` (see the cross-cell section above).

### 3. Run

```bash
python scripts/01_qc.py
python scripts/02_effect_matrix.py
python scripts/03_adjust_effect_score.py
python scripts/04_network.py
python scripts/05_module_diagnostics.py
python scripts/06_corum_benchmark.py --n-permutations 100
python scripts/08_heldout_perturbation_prediction.py
python scripts/09_autoencoder_benchmark.py
python scripts/10_paired_bootstrap.py
python scripts/11_case_studies.py --gmt data/reference/GOBP_RIBOSOME_BIOGENESIS.v2026.2.Hs.gmt \
    --gmt-term GOBP_RIBOSOME_BIOGENESIS
bash scripts/download_cross_cell_data.sh data/raw
python scripts/12_prepare_cross_cell_matrices.py \
    --k562-h5ad data/raw/ReplogleWeissman2022_K562_essential.h5ad \
    --rpe1-h5ad data/raw/ReplogleWeissman2022_rpe1.h5ad
python scripts/13_cross_cell_line_transfer.py \
    --k562-matrix data/processed/k562_essential_effects.npz \
    --rpe1-matrix data/processed/rpe1_essential_effects.npz
python scripts/07_make_portfolio_figures.py
```

### 4. Test

```bash
python -m pytest -q    # use `python -m` so the active environment's interpreter is used
make lint              # ruff: syntax errors and undefined names only
```

The unit tests use small synthetic datasets, so they run without the source matrices. Several tests deliberately fail if a known safeguard is removed, such as the complex-disjoint split leaking shared complexes, the cell-count adjustment being dropped, or tie-breaking depending on Python hash order.

---

## Main outputs

**Figures:** `results/figures/01_*.png` through `13_cross_cell_transfer.png`

**Benchmark tables** (`results/tables/`):

```text
corum_benchmark_comparison.csv
corum_complex_prediction_summary.csv
corum_pairwise_metrics.csv
corum_query_metrics.csv
corum_complexes_retained.csv
heldout_prediction_summary.csv
heldout_prediction_vs_mean.csv
heldout_prediction_per_gene.csv
autoencoder_vs_pca_summary.csv
autoencoder_minus_pca_bootstrap.csv
case_study_matrix.csv
cross_cell_summary.csv
cross_cell_per_gene_metrics.csv
cross_cell_neighborhood_conservation.csv
cross_cell_neighborhood_summary.json
cross_cell_alignment.csv
cross_cell_run_metadata.json
```

---

## Design principles

- **Perturbation-aware QC.** Target knockdown, perturbation coverage, non-targeting controls and phenotype strength are considered separately from generic transcriptomic QC.
- **Explicit confounder modeling.** A strong cell-count dependency was identified before ranking perturbations.
- **Leakage-aware evaluation.** Promoter-level perturbations of one gene are collapsed; CORUM labels never enter embedding construction; the complex-disjoint split removes every training gene that shares any complex with a test gene; shuffled-feature and shuffled-correspondence controls check for leakage.
- **Baselines and uncertainty.** Every model is compared with a simple baseline, and differences are reported with bootstrap intervals or seed variability.
- **Gene-specific metrics.** Where a mean response alone gives a high raw correlation (cross-cell transfer), the primary metric removes it, and raw correlation is reported alongside.
- **Metrics suited to class imbalance.** Average precision is reported alongside AUROC.
- **Negative results are reported.** Complex-disjoint prediction and several autoencoder-versus-PCA comparisons did not show gene-specific or clear gains, and are described as such.

---

## Limitations

- The approximately 9,867 initial QC target identifiers are not the number of successfully parsed or modeled genes; the reported gene-level embeddings include **2,670 responsive genes**, and the CORUM benchmarks use **928** annotated genes.
- The CORUM benchmark evaluates recovery of curated protein-complex relationships. It does not test discovery of unknown gene functions. CORUM complexes overlap, so complex-level Top-k metrics may be somewhat optimistic.
- Results are restricted to perturbations with a measurable transcriptional response; weak perturbations are hard to place in functional neighborhoods.
- The adjusted effect score is descriptive, not an inferential statistical z-score, and the responsiveness thresholds are analysis choices.
- The response-prediction model uses only complex membership. It imputes within known complexes and does not generalize to unseen modules.
- Bootstrap intervals resample genes independently, ignoring correlation within complexes, and are probably too narrow. PCA was evaluated once while the autoencoder was averaged over 5 seeds.
- The case-study check uses the same dataset as the original paper, partly name-prefix reference sets, and a matched null added after the first results, so it is not an independent replication.
- The main analysis uses one genome-wide K562 CRISPRi dataset, processed to perturbation-level profiles rather than single cells. The cross-cell analysis adds RPE1 only for shared essential-gene perturbations at one time point, and has its own limitations listed above. Genome-wide RPE1, other cell types, doses, time points and drug perturbations are not covered.

---

## References

If you use the underlying Perturb-seq dataset, please cite:

Replogle JM, Saunders RA, Pogson AN, et al. Mapping information-rich genotype-phenotype landscapes with genome-scale Perturb-seq. *Cell*. 2022;185(14):2559–2575.e28. [doi:10.1016/j.cell.2022.05.013](https://doi.org/10.1016/j.cell.2022.05.013)

The K562-essential and RPE1-essential matrices come from the scPerturb collection (Zenodo record 13350497, CC BY 4.0); cite scPerturb as described on that record.

For CORUM annotations, cite:

Tsitsiridis G, Steinkamp R, Giurgiu M, et al. CORUM: the comprehensive resource of mammalian protein complexes—2022. *Nucleic Acids Research*. 2023;51(D1):D539–D545. [doi:10.1093/nar/gkac1015](https://doi.org/10.1093/nar/gkac1015)
