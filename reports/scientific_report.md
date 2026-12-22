# NeuroVision · Scientific Report

## Executive Summary

NeuroVision investigates 3D brain tumour segmentation using a residual U-Net trained on multimodal MRI from the Medical Segmentation Decathlon (MSD Task01).

On an internal test set of 72 scans, the model achieved a **mean Whole Tumour Dice of 88.5%** and a **mean absolute volume error of 9.42 mL**.

The model also segmented the Tumour Core and Enhancing Tumour, achieving mean Dice scores of 77.8% and 72.4%, respectively.

Sensitivity analysis excluding detected near-duplicates retained a Whole Tumour Dice of **87.0% across 44 scans**. This modest reduction suggests that Whole Tumour overlap remained relatively stable under the examined exclusion criteria.

The project also evaluated radiomic agreement, boundary accuracy and exploratory neuroanatomical mapping.

These results describe an internal, scan-level experiment. Verified patient identifiers were unavailable, and independent clinical generalisation remains unestablished.

---

## 1. Objective and Dataset

The objective was to develop and evaluate an automated pipeline for three-dimensional tumour segmentation on multimodal brain MRI.

The study examined how closely model predictions reproduced reference annotations in terms of

- Spatial overlap
- Boundary distance
- Tumour volume
- Radiomic characteristics
- Approximate anatomical location

### Dataset

The study used 484 labelled scans from the public MSD Task01 BrainTumour training release.

| Partition | Scans |
|---|---:|
| Training | 339 |
| Validation | 73 |
| Internal test | 72 |
| **Total** | **484** |

Scan identifiers were used as patient proxies. Verified patient identities were unavailable, so patient-level independence could not be established.

The official unlabelled MSD challenge test set was not used.

### MRI sequences

The model processed four MRI modalities.

| Sequence | Role in the pipeline |
|---|---|
| FLAIR | Provides information about hyperintense tissue and the broader tumour-associated region |
| T1 | Provides anatomical contrast |
| T1gd | Provides contrast-enhanced information relevant to enhancing tumour |
| T2 | Provides complementary information about tissue and fluid-related signal |

### Segmentation targets

Three overlapping regions were evaluated.

| Region | Definition | Reference labels |
|---|---|---|
| WT · Whole Tumour | Entire annotated tumour-associated region | 1–3 |
| TC · Tumour Core | Core component | 2–3 |
| ET · Enhancing Tumour | Enhancing component | 3 |

The regions were predicted through independent output channels.

---

## 2. Methods

### Model architecture and training

A residual 3D U-Net was trained from scratch using PyTorch and MONAI.

Training was performed on a Kaggle Tesla T4 GPU for 100 epochs. The checkpoint from epoch 90 was selected using validation performance.

The pipeline included

1. Per-scan MRI intensity normalisation
2. Three-dimensional patch-based training
3. Validation-based checkpoint selection
4. Checkpoint saving and training resume
5. Local inference using the selected checkpoint
6. Quantitative evaluation against reference masks

### Inference

Local inference used CPU FP32 computation with

- 128³-voxel patches
- 50% sliding-window overlap
- Gaussian blending
- A probability threshold above 0.5
- Independent WT, TC and ET output channels

### Evaluation protocol

The evaluation protocol and selected checkpoint were frozen before the internal test inference.

Whole Tumour Dice and absolute Whole Tumour volume error were the primary endpoints.

Confidence intervals were estimated using 1,000 bootstrap resamples of scan identifiers.

The bootstrap intervals describe variability across the available scans. Dependence between similar scans may make these intervals narrower than the uncertainty associated with genuinely independent patients.

---

## 3. Segmentation Results

### Main results

| Region | Mean Dice [95% CI] | Mean absolute volume error [95% CI] | Mean HD95 | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| WT | 88.5% [86.7–90.1] | 9.42 mL [7.33–11.80] | 11.00 mm | 87.1% | 91.3% |
| TC | 77.8% [73.4–81.9] | 6.04 mL [4.54–7.95] | 11.05 mm | 79.1% | 81.1% |
| ET | 72.4% [65.5–78.5] | 2.86 mL [1.79–4.18] | 7.41 mm | 74.7% | 77.8% |

WT and TC boundary distances were available for all 72 scans. ET HD95 was available for 69 scans.

Whole Tumour achieved the highest mean spatial overlap.

The lower mean Dice for TC and ET indicates greater difficulty in reproducing the internal tumour components.

### How to read the metrics

| Metric | What it measures | Interpretation |
|---|---|---|
| Dice | Spatial overlap between prediction and reference | Higher is better |
| Precision | Fraction of predicted positive voxels belonging to the reference | Higher indicates fewer false-positive voxels relative to the predicted region |
| Recall | Fraction of reference-positive voxels recovered by the model | Higher indicates fewer missed reference voxels |
| HD95 | A robust measure of distance between segmentation boundaries | Lower is better |
| Absolute volume error | Absolute difference between predicted and reference volume | Lower is better |
| Signed volume bias | Predicted volume minus reference volume | Positive indicates overestimation |
| ICC | Agreement between paired quantitative measurements | Higher generally indicates stronger agreement |

These metrics describe complementary properties of segmentation quality.

### Dice similarity coefficient

Dice was used as the primary overlap metric.

For a predicted mask P and reference mask R,

**Dice = 2 × |P ∩ R| / (|P| + |R|)**

A value of 1 indicates perfect overlap. A value of 0 indicates no overlap when at least one mask contains positive voxels.

The WT mean Dice of 0.885 indicates substantial average overlap between the predicted and reference masks in this internal dataset.

Dice was calculated separately for each scan and then averaged.

It was treated as missing when both masks were empty. When the reference was empty and the prediction contained positive voxels, Dice was 0.

Dice is sensitive to region size. A small boundary displacement can produce a large change in overlap for a small structure. This is particularly relevant to ET.

See [Metrics Reloaded](https://doi.org/10.1038/s41592-023-02151-z) and [Understanding metric-related pitfalls](https://doi.org/10.1038/s41592-023-02150-0).

### Precision and recall

Precision measures the proportion of predicted positive voxels that are present in the reference mask.

**Precision = TP / (TP + FP)**

Recall measures the proportion of reference-positive voxels recovered by the prediction.

**Recall = TP / (TP + FN)**

For WT, mean precision was 87.1% and mean recall was 91.3%.

Both were calculated using the binary predictions produced at the fixed probability threshold above 0.5.

Dice, precision and recall were calculated per scan and averaged separately. Their reported means therefore do not need to satisfy the harmonic-mean identity exactly.

For example, the harmonic mean of the reported ET precision and recall is approximately 76.2%. The reported mean ET Dice is 72.4% because it is an average of scan-level Dice values, with some precision and recall values also unavailable.

### Boundary distance

HD95 measures the 95th percentile of distances between segmentation surfaces.

The implementation calculates directed nearest-surface distances in both directions and reports the larger of the two 95th percentiles.

Distances are expressed in millimetres.

| Region | Median HD95 | Mean HD95 | Valid scans |
|---|---:|---:|---:|
| WT | 5.00 mm | 11.00 mm | 72 |
| TC | 7.07 mm | 11.05 mm | 72 |
| ET | 3.46 mm | 7.41 mm | 69 |

The median is the primary descriptive summary for HD95 because the distributions are asymmetric.

For WT, the median of 5.00 mm and mean of 11.00 mm indicate that scans with larger boundary distances increase the mean.

HD95 is available only when both masks contain positive voxels. Its interpretation therefore depends on the number of valid scans.

### Volume agreement

The absolute volume error is the absolute difference between predicted and reference volumes.

For WT,

- Mean absolute error was 9.42 mL.
- Median absolute error was 5.62 mL.
- Mean signed bias was +3.91 mL.
- Median signed bias was +1.78 mL.

The positive mean bias indicates a tendency towards overestimation in this sample.

Volume agreement alone cannot establish spatial agreement. Two masks can have similar volumes while occupying different locations.

### Relative volume error

Relative volume error was calculated as

**100 × (predicted volume − reference volume) / reference volume**

| Region | Mean relative error | Median relative error |
|---|---:|---:|
| WT | 7.62% | 1.90% |
| TC | 33.92% | −0.96% |
| ET | 43.36% | 0.26% |

The median is the primary descriptive summary for this metric.

Relative errors become unstable when the reference volume is very small. A modest absolute difference can produce a large percentage error.

Mean relative errors are therefore supplementary and should be interpreted alongside absolute errors and reference volumes.

---

## 4. Small Regions and Hierarchical Consistency

### Enhancing tumour by reference volume

| ET reference volume | Scans | Mean Dice |
|---|---:|---:|
| Absent | 3 | 0.0% |
| Present, below 1 mL | 9 | 29.4% |
| At least 1 mL | 60 | 82.4% |

All three scans with absent reference ET contained predicted ET. These cases received a Dice of zero.

The nine scans with ET below 1 mL also showed low mean overlap.

The overall ET Dice of 72.4% reflects both the performance on larger regions and the difficulties associated with absent or very small reference regions.

The subgroup sizes are limited, particularly for absent and small ET.

### Hierarchical consistency

The reference regions have a nested definition.

**ET ⊆ TC ⊆ WT**

The model predicted the three channels independently.

In the internal test set,

- TC predictions contained voxels outside WT in 63 scans.
- ET predictions contained voxels outside TC in 2 scans.

No hierarchy correction was applied.

These findings identify a concrete modelling limitation. Future work could evaluate hierarchical output constraints and measure their effect on overlap, volume and boundary accuracy.

---

## 5. Sensitivity Analysis

Highly similar images were identified across the original data partitions.

Candidate pairs were screened on a fixed grid and compared using all voxels of the four MRI sequences.

A centred cosine similarity of at least 0.995 in three sequences was used to flag near-duplicates.

The screening identified 24 training–test pairs and four validation–test pairs in this category.

### Sensitivity cohorts

| Cohort | Scans | WT Dice [95% CI] | WT absolute error [95% CI] | TC Dice | ET Dice |
|---|---:|---:|---:|---:|---:|
| Original internal test | 72 | 88.5% [86.7–90.1] | 9.42 mL [7.33–11.80] | 77.8% | 72.4% |
| A · Near-duplicates excluded | 44 | 87.0% [84.6–89.0] | 9.13 mL [6.33–12.48] | 72.6% | 62.5% |
| B · Additional possible repeats excluded | 36 | 87.0% [84.1–89.5] | 9.55 mL [6.24–13.26] | 74.5% | 64.0% |
| C · Additional post-freeze screening | 29 | 87.0% [83.4–90.0] | 8.54 mL [5.40–12.25] | 75.6% | 64.2% |
| Near-overlap group | 28 | 90.9% [88.8–92.8] | 9.87 mL [6.55–14.14] | 86.0% | 87.9% |

Analyses A and B were fixed before test inference. Analysis C added a post-freeze FLAIR support screen.

Group B also linked pairs with one sequence at or above 0.995 similarity, or two sequences at or above 0.90.

The reduced cohorts excluded connected components touching training or validation and retained one identifier per component.

### Interpretation

WT mean Dice decreased from 88.5% to 87.0% after excluding detected near-duplicates.

The 1.5 percentage-point reduction suggests relative stability of WT overlap across the examined cohorts.

TC and ET showed larger changes. ET Dice decreased from 72.4% to 62.5% in cohort A.

The near-overlap group achieved higher mean Dice values than the reduced cohorts. Differences in cohort composition may contribute to this pattern.

The screening reduces the influence of detected image matches. It cannot establish patient identity or exclude every possible repeat.

The sensitivity analysis therefore supports the technical WT finding within this study while leaving independent patient-level generalisation unresolved.

---

## 6. Radiomic Analysis

Radiomic analysis examined whether predicted masks preserved quantitative properties measured from the reference masks.

PyRadiomics extracted ten features for WT on FLAIR and ET on T1gd.

Images were normalised per scan, with a bin width of 0.25.

The analysis compared complete pairs using

- Absolute-agreement ICC(A,1)
- Mean absolute error
- Mean signed difference
- Limits of agreement

There were 36 missing values among 2,880 paired feature values. Some ET masks were absent or too small for particular measurements.

### Selected results

| Region | Feature | N | ICC [95% CI] |
|---|---|---:|---:|
| WT | Voxel volume | 72 | 0.974 [0.957–0.986] |
| WT | Surface area | 72 | 0.852 [0.780–0.903] |
| WT | Sphericity | 72 | 0.602 [0.494–0.694] |
| WT | Entropy | 72 | 0.972 [0.952–0.986] |
| ET | Voxel volume | 72 | 0.952 [0.921–0.984] |
| ET | Surface area | 68 | 0.911 [0.859–0.947] |
| ET | Sphericity | 68 | 0.686 [0.542–0.776] |
| ET | Entropy | 68 | 0.909 [0.836–0.972] |

### Interpreting ICC

The Intraclass Correlation Coefficient assesses agreement between paired measurements.

A commonly used interpretive framework from Koo and Li is

| ICC | Indicative interpretation |
|---|---|
| Below 0.50 | Poor |
| 0.50–0.75 | Moderate |
| 0.75–0.90 | Good |
| Above 0.90 | Excellent |

These categories are approximate. Interpretation should consider the confidence interval, ICC formulation and intended use.

The WT voxel-volume ICC of 0.974 indicates excellent agreement under this framework.

WT sphericity had an ICC of 0.602, indicating moderate agreement based on the point estimate. Its confidence interval extends below 0.50.

The results suggest that volume was reproduced more consistently than sphericity.

High ICC can coexist with meaningful individual differences, particularly when the sample contains substantial variation in the underlying measurements.

See [Koo and Li, 2016](https://doi.org/10.1016/j.jcm.2016.02.012).

### Limits of agreement

| Region | Mean volume bias | Limits of agreement |
|---|---:|---:|
| WT | +3.91 mL | −22.85 to +30.67 mL |
| ET | −0.47 mL | −11.88 to +10.94 mL |

For WT, the limits describe the approximate range of individual predicted-minus-reference volume differences under the agreement model.

The positive upper limit indicates that some predictions may substantially overestimate reference volume. The negative lower limit indicates possible underestimation.

These limits are not confidence intervals for the mean bias. Their interpretation depends on the distribution of paired differences.

Volume agreement should therefore be considered together with the absolute errors, overlap metrics and boundary distances.

---

## 7. Neuroanatomical Mapping

The project explored anatomical registration using SRI24 and the LPBA40 parcellation.

Rigid transformations were used to map images and segmentations into a common anatomical space.

### Registration checks

Six slices were reviewed for each of the 73 validation registrations.

Technical checks assessed the saved labels, rigid transformations and the ordering of 27 bilateral centroids.

The review identified local discrepancies and differences in anatomical coverage.

| Geometric measure | Validation | Internal test |
|---|---:|---:|
| Median T1 support Dice against resampled template | 0.939 | 0.937 |
| Median proportion of atlas labels with zero T1 signal | 6.67% | 6.09% |

Zero T1 signal may reflect internal regions or differences in image coverage.

These geometric measures describe broad image support and coverage. They do not establish the accuracy of local anatomical correspondence.

Three independently verified landmark pairs within 3 mm per case were unavailable.

All 73 validation and 72 test registrations therefore remain candidates for exploratory visualisation. No lobar estimates were approved.

Mass effect and individual anatomical variation may further limit rigid atlas alignment.

---

## 8. Interactive 3D Visualisation

NeuroVision includes a local viewer and a public browser-based explorer.

The visualisation supports

- Axial, coronal and sagittal MRI planes
- FLAIR, T1, T1gd and T2 sequences
- WT, TC and ET masks
- Reference and prediction comparisons
- True-positive, false-positive and false-negative layers
- Rotatable 3D surfaces
- Spatial coordinates

### Public explorer

[Launch NeuroVision 3D MRI Viewer](https://neurovision-mri.pages.dev/)

The public explorer displays study-derived group maps in approximate SRI24 space.

MRI intensities were normalised per scan and averaged where T1 support covered at least half the group.

Reference and prediction maps were thresholded at 10% of the respective group.

Error layers compare the thresholded group maps. They do not represent the average of individual scan-level errors.

The visualisations are post-hoc and use candidate registrations without independent landmark approval.

Individual scans, predictions and model weights remain outside the public repository.

---

## 9. Discussion

The residual 3D U-Net achieved the highest mean overlap for Whole Tumour, with a Dice of 88.5% on the internal test set.

WT overlap remained at 87.0% across the reduced sensitivity cohorts. This provides evidence of relative stability under the specific image-similarity exclusions examined.

Performance was lower for TC and ET. Small enhancing regions were particularly challenging, and the model sometimes predicted ET when the reference was empty.

Boundary distances and volume errors added information beyond overlap. The WT median HD95 of 5.00 mm and mean of 11.00 mm show that some scans had larger boundary discrepancies.

Radiomic measurements also varied in agreement. Voxel volume showed strong agreement, while sphericity was less consistent.

The anatomical mapping enabled exploratory visualisation in a common space. Independent landmark review remains necessary before using the maps to support precise anatomical localisation.

### Reference annotation uncertainty

MSD reports that annotations were limited to a single human rater, with variation in annotation procedures across the dataset.

A reference mask is therefore an observed annotation with its own uncertainty.

Differences between prediction and reference may reflect model error, annotation variability or both. This study did not include repeated independent annotations to estimate inter-rater agreement.

See [The Medical Segmentation Decathlon](https://doi.org/10.1038/s41467-022-30695-9).

### Generalisation and clinical scope

The internal split contained highly similar images across partitions.

Although sensitivity analyses excluded detected matches, verified patient identifiers were unavailable.

An independent evaluation would require

1. Verified patient-level grouping
2. An external cohort
3. Independent anatomical landmark review
4. Assessment of annotation variability
5. Evaluation under the intended clinical conditions

The present findings support further technical investigation of segmentation and quantitative measurement. Clinical effectiveness has not been established.

---

## 10. Conclusions

NeuroVision demonstrated a complete technical workflow for multimodal 3D brain MRI segmentation, quantitative evaluation, radiomic analysis and interactive visualisation.

The principal findings were

- **88.5% mean WT Dice** across 72 internal test scans
- **87.0% mean WT Dice** after excluding detected near-duplicates
- **9.42 mL mean absolute WT volume error**
- **0.974 WT voxel-volume ICC**
- Greater difficulty with small enhancing regions and shape measurements
- A need for verified patient-level evaluation and independent anatomical review

The model is technically promising on the examined internal split. The results remain exploratory at scan level and do not establish independent clinical generalisation.

---

## 11. Reproducibility

The project uses the `final01` training run.

The selected checkpoint has the following SHA-256 digest

`d671416d130e49ff399be2c2f86af58bd7233c1e44b61f8ef08d447ce14853dd`

The repository contains

- Training and inference code
- Kaggle notebooks
- Evaluation and sensitivity analysis
- Radiomic analysis
- Anatomical mapping tools
- Local 3D viewer
- Public group visualisation
- Scientific documentation

Individual scan tables, predictions, review panels, checkpoints and execution logs remain private.

See [Reproduction Guide](../docs/REPRODUCTION.md) for the local workflow.

---

## References

1. Antonelli et al. (2022). [The Medical Segmentation Decathlon](https://doi.org/10.1038/s41467-022-30695-9).

2. Maier-Hein et al. (2024). [Metrics Reloaded: Recommendations for Image Analysis Validation](https://doi.org/10.1038/s41592-023-02151-z).

3. Maier-Hein et al. (2024). [Understanding Metric-Related Pitfalls in Image Analysis Validation](https://doi.org/10.1038/s41592-023-02150-0).

4. van Griethuysen et al. (2017). [Computational Radiomics System to Decode the Radiographic Phenotype](https://doi.org/10.1158/0008-5472.CAN-17-0339).

5. Koo and Li (2016). [A Guideline of Selecting and Reporting Intraclass Correlation Coefficients](https://doi.org/10.1016/j.jcm.2016.02.012).

6. Rohlfing et al. (2010). [SRI24 Multichannel Atlas](https://doi.org/10.1002/hbm.20906).

7. Shattuck et al. (2008). [Construction of a 3D Probabilistic Atlas of Human Cortical Structures](https://doi.org/10.1016/j.neuroimage.2007.09.031).

8. [Medical Segmentation Decathlon](https://medicaldecathlon.com/).
