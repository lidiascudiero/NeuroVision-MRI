# NeuroVision · Scientific report

Exploratory internal study on MSD Task01 BrainTumour. Results from final01.

> The 72-scan original split contains highly similar images across partitions. Results are exploratory. Patient independence and clinical utility remain unverified.

## Objective and data

We compare automatic and reference masks for spatial, volume and radiomic measurements. The study uses 484 labelled scans from the public Task01 training release. The internal split contains 339 training, 73 validation and 72 test scans. Scan IDs serve as patient proxies. The official unlabelled challenge test set was not used.

## Methods and protocol freeze

A residual MONAI 3D U-Net trained from scratch for 100 epochs on a Kaggle Tesla T4. Epoch 90 was selected using validation. FLAIR, T1, T1gd and T2 were normalised per scan. Local CPU FP32 inference used 128³ patches, 50% overlap, Gaussian blending and a threshold above 0.5. WT, TC and ET are independent output channels. The protocol and checkpoint were frozen before the single 72-scan inference.

WT covers labels 1–3, TC labels 2–3 and ET label 3. Primary endpoints are WT Dice and absolute WT volume error in mL. Confidence intervals use 1,000 bootstrap resamples of scan IDs. Dice is missing when both masks are empty. HD95 requires two nonempty masks.

## Results on 72 scans

| Region | Dice mean [95% CI] | Absolute error, mL [95% CI] | HD95, mm (n) | Precision | Recall |
| --- | --- | --- | --- | --- | --- |
| WT | 88.5 [86.7–90.1]% | 9.42 [7.33–11.80] | 11.00 (72) | 87.1% | 91.3% |
| TC | 77.8 [73.4–81.9]% | 6.04 [4.54–7.95] | 11.05 (72) | 79.1% | 81.1% |
| ET | 72.4 [65.5–78.5]% | 2.86 [1.79–4.18] | 7.41 (69) | 74.7% | 77.8% |

Mean WT Dice was 88.5%, with mean absolute error 9.42 mL. Validation WT Dice was 90.7% and mean absolute error 7.34 mL. These are descriptive differences. Mean signed WT bias was 3.91 mL.

Mean Dice decreases from WT to TC and ET. WT mean HD95 is 11.00 mm and the median is 5.00 mm. Boundary distance and volume error describe different aspects of segmentation. Percentage errors can be strongly affected by small reference volumes.

## Metric distributions

| Region | Metric | Valid N | Mean [95% CI] | Median | IQR |
| --- | --- | --- | --- | --- | --- |
| WT | dice | 72/72 | 0.885 [0.867–0.901] | 0.909 | 0.071 |
| WT | abs_error_ml | 72/72 | 9.416 [7.333–11.796] | 5.615 | 9.985 |
| WT | hd95_mm | 72/72 | 10.996 [7.139–15.642] | 5.000 | 6.327 |
| WT | precision | 72/72 | 0.871 [0.844–0.896] | 0.904 | 0.112 |
| WT | recall | 72/72 | 0.913 [0.896–0.929] | 0.938 | 0.081 |
| WT | delta_ml | 72/72 | 3.910 [0.727–7.205] | 1.775 | 12.095 |
| WT | error_pct | 72/72 | 7.621 [2.716–13.189] | 1.904 | 14.202 |
| TC | dice | 72/72 | 0.778 [0.734–0.819] | 0.847 | 0.192 |
| TC | abs_error_ml | 72/72 | 6.037 [4.542–7.949] | 3.805 | 6.135 |
| TC | hd95_mm | 72/72 | 11.048 [7.522–15.701] | 7.071 | 7.703 |
| TC | precision | 72/72 | 0.791 [0.740–0.836] | 0.866 | 0.203 |
| TC | recall | 72/72 | 0.811 [0.770–0.851] | 0.857 | 0.208 |
| TC | delta_ml | 72/72 | 0.685 [-1.511–2.995] | -0.213 | 7.240 |
| TC | error_pct | 72/72 | 33.920 [-0.612–96.256] | -0.955 | 25.816 |
| ET | dice | 72/72 | 0.724 [0.655–0.785] | 0.826 | 0.181 |
| ET | abs_error_ml | 72/72 | 2.858 [1.793–4.179] | 0.968 | 2.493 |
| ET | hd95_mm | 69/72 | 7.406 [5.302–9.714] | 3.464 | 5.874 |
| ET | precision | 72/72 | 0.747 [0.675–0.806] | 0.855 | 0.200 |
| ET | recall | 69/72 | 0.778 [0.724–0.831] | 0.868 | 0.185 |
| ET | delta_ml | 72/72 | -0.473 [-1.743–0.796] | 0.044 | 1.938 |
| ET | error_pct | 69/72 | 43.359 [-4.775–134.148] | 0.255 | 26.710 |

Dice, precision and recall are ratios between 0 and 1. HD95 is measured in mm. Volume errors and signed differences are in mL. error_pct is the percentage difference from positive reference volume. Intervals describe scan IDs and are affected by image dependence.

## Small regions and nesting

| ET reference | N | Both present | Missed | False positives | N Dice | Mean Dice |
| --- | --- | --- | --- | --- | --- | --- |
| absent | 3 | 0 | 0 | 3 | 3 | 0.0% |
| under_1 | 9 | 9 | 0 | 0 | 9 | 29.4% |
| at_least_1 | 60 | 60 | 0 | 0 | 60 | 82.4% |

All three scans with absent reference ET had predicted ET. The under-1-mL group is small and has low mean Dice. ET HD95 is available for 69 scans. Independent channels have TC voxels outside WT in 63 scans and ET outside TC in 2 scans. No hierarchy correction was applied.

## Image overlap and sensitivity analysis

Before inference, highly similar images were found across partitions. Candidate pairs were screened on a fixed grid and compared across all voxels of four sequences. A centred cosine of at least 0.995 in three sequences flags near duplicates. There are 24 training–test and four validation–test pairs in this class. A and B were fixed before inference. B also links pairs with one sequence at least 0.995 or two at least 0.90. C adds a post-freeze FLAIR support screen. Groups exclude connected components touching training or validation and retain one ID per component. These checks cannot establish patient identity.

| Group | N | WT Dice [95% CI] | WT error mL [95% CI] | TC Dice | ET Dice |
| --- | --- | --- | --- | --- | --- |
| Original test | 72 | 88.5 [86.7–90.1]% | 9.42 [7.33–11.80] | 77.8% | 72.4% |
| A · near duplicates excluded | 44 | 87.0 [84.6–89.0]% | 9.13 [6.33–12.48] | 72.6% | 62.5% |
| B · possible repeats also excluded | 36 | 87.0 [84.1–89.5]% | 9.55 [6.24–13.26] | 74.5% | 64.0% |
| C · extra screen after freeze | 29 | 87.0 [83.4–90.0]% | 8.54 [5.40–12.25] | 75.6% | 64.2% |
| Near-overlap group | 28 | 90.9 [88.8–92.8]% | 9.87 [6.55–14.14] | 86.0% | 87.9% |

The 28 scans linked by near-duplicate screening have higher mean WT Dice than the reduced cohorts. Differences in cohort composition can affect this comparison. The intervals do not capture all uncertainty from dependent scans. No subgroup constitutes external validation.

## Paired radiomics

PyRadiomics extracted 10 measurements for WT on FLAIR and ET on T1gd using scan-normalised intensities, bin width 0.25 and native grids. Complete pairs were compared with absolute-agreement ICC(A,1), mean difference, absolute error and limits of agreement. There are 36 missing values out of 2880. Some ET masks were absent or too small. Voxel-count volume remains available.

| Region | Feature | N | ICC [95% CI] | MAE | Bias |
| --- | --- | --- | --- | --- | --- |
| WT | VoxelVolume | 72 | 0.974 [0.957–0.986] | 9.416 | 3.910 |
| WT | MeshVolume | 72 | 0.974 [0.956–0.986] | 9415.266 | 4066.325 |
| WT | SurfaceArea | 72 | 0.852 [0.780–0.903] | 4001.403 | -3473.679 |
| WT | Sphericity | 72 | 0.602 [0.494–0.694] | 0.104 | 0.097 |
| WT | Mean | 72 | 0.912 [0.830–0.963] | 0.126 | -0.027 |
| WT | Median | 72 | 0.870 [0.726–0.951] | 0.138 | -0.040 |
| WT | Variance | 72 | 0.967 [0.928–0.985] | 0.147 | -0.020 |
| WT | Entropy | 72 | 0.972 [0.952–0.986] | 0.081 | -0.016 |
| WT | Contrast | 72 | 0.966 [0.946–0.983] | 0.553 | 0.290 |
| WT | JointEntropy | 72 | 0.973 [0.945–0.992] | 0.133 | -0.003 |
| ET | VoxelVolume | 72 | 0.952 [0.921–0.984] | 2.858 | -0.473 |
| ET | MeshVolume | 68 | 0.949 [0.919–0.981] | 2989.104 | -466.842 |
| ET | SurfaceArea | 68 | 0.911 [0.859–0.947] | 1959.288 | -1806.191 |
| ET | Sphericity | 68 | 0.686 [0.542–0.776] | 0.091 | 0.087 |
| ET | Mean | 68 | 0.935 [0.871–0.968] | 0.187 | 0.049 |
| ET | Median | 68 | 0.936 [0.876–0.968] | 0.188 | 0.041 |
| ET | Variance | 68 | 0.960 [0.917–0.981] | 0.185 | -0.003 |
| ET | Entropy | 68 | 0.909 [0.836–0.972] | 0.141 | 0.048 |
| ET | Contrast | 68 | 0.943 [0.876–0.978] | 2.483 | 1.943 |
| ET | JointEntropy | 68 | 0.901 [0.823–0.963] | 0.293 | 0.121 |

Voxel-volume ICC is 0.974 for WT and 0.952 for ET. Sphericity ICC is 0.602 and 0.686. Agreement depends on sample variability. High volume agreement does not guarantee equivalent boundaries or shape.

Voxel-volume WT bias is 3.91 mL, with limits of agreement -22.85 to 30.67 mL. ET bias is -0.47 mL, with limits -11.88 to 10.94 mL. MAE and bias use each feature's units. MeshVolume is in mm³, SurfaceArea in mm² and Sphericity is dimensionless.

## Anatomical registration

Six slices were reviewed for each of the 73 SRI24/LPBA40 validation registrations. Rigid transforms reproduce the saved labels and preserve the order of 27 bilateral centroids. Technical review identified local discrepancies and differences in coverage. Three independent landmark pairs verified within 3 mm per case are unavailable. All 73 validation and 72 test maps remain candidates. No lobar estimates were approved. Test geometry checks were automated.

Median nonzero T1 support Dice against the resampled template is 0.939 in validation and 0.937 in test. Median proportions of atlas labels with zero T1 signal are 6.67% and 6.09%. Zero signal can include internal areas and coverage differences. These geometric checks do not validate local anatomical correspondence.

## Limitations and conclusions

Image overlap and missing verified patient identifiers limit independent generalisation estimates. Sensitivity analyses reduce detected matches and may miss other repeats. The findings support technical study of segmentation and measurement agreement. Verified subject grouping and an external cohort are needed for independent evaluation. Clinical effectiveness has not been established.

## Group visualisation

The rendered previews show mean MRI intensities and aggregated reference and prediction maps resampled to SRI24 space. Intensities are normalised per scan and averaged where T1 support covers at least half the group. Maps include voxels present in at least 10% of the group. Error layers compare thresholded group maps. This post-hoc visualisation uses candidate registrations without independent landmark approval. It cannot establish clinical localisation. Individual volumes remain private.

## Reproducibility and references

Checkpoint SHA-256 d671416d130e49ff399be2c2f86af58bd7233c1e44b61f8ef08d447ce14853dd. Individual tables, predictions, review panels and logs remain in the private local archive. Public results contain aggregates only.

- [Antonelli et al. · The Medical Segmentation Decathlon (2022)](https://doi.org/10.1038/s41467-022-30695-9)

- [Maier-Hein et al. · Metrics Reloaded (2024)](https://doi.org/10.1038/s41592-023-02151-z)

- [van Griethuysen et al. · PyRadiomics (2017)](https://doi.org/10.1158/0008-5472.CAN-17-0339)

- [Koo and Li · Selecting and Reporting ICC (2016)](https://doi.org/10.1016/j.jcm.2016.02.012)

- [Rohlfing et al. · SRI24 (2010)](https://doi.org/10.1002/hbm.20906)

- [Shattuck et al. · LPBA40 (2008)](https://doi.org/10.1016/j.neuroimage.2007.09.031)

- [Medical Segmentation Decathlon](https://medicaldecathlon.com/)
