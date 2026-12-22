# NeuroVision MRI

NeuroVision compares reference and predicted glioma masks on multimodal MRI.
The model was trained on 339 scans from MSD Task01 and evaluated on a
72-scan internal test set, reaching a mean Whole Tumour Dice of **88.5%**.

After excluding detected near-duplicates, Whole Tumour Dice remained at
**87.0% across 44 scans**.

The project combines 3D Deep Learning, quantitative segmentation evaluation,
radiomics, exploratory neuroanatomical mapping and interactive visualisation.

> **Research use only**  
> NeuroVision is intended for research and educational purposes.
> It has not been validated for clinical decision-making.

## Study overview

The study used 484 labelled scans from the Medical Segmentation Decathlon
Task01 BrainTumour dataset.

| Partition | Scans |
|---|---:|
| Training | 339 |
| Validation | 73 |
| Internal test | 72 |
| **Total** | **484** |

The residual 3D U-Net was trained using PyTorch and MONAI on a Kaggle Tesla T4
GPU. The checkpoint from epoch 90 of 100 was selected using validation data.

### Internal test results

| Region | Mean Dice [95% CI] | Mean absolute volume error |
|---|---:|---:|
| Whole Tumour (WT) | **88.5% [86.7–90.1]** | 9.42 mL |
| Tumour Core (TC) | 77.8% [73.4–81.9] | 6.04 mL |
| Enhancing Tumour (ET) | 72.4% [65.5–78.5] | 2.86 mL |

### Understanding the results

Screening identified 24 training–test and 4 validation–test near-duplicate
pairs. After excluding detected overlaps, WT Dice was 87.0% on 44 scans.

The official unlabelled challenge test set was not used. All results refer
to the internal split.

Verified patient identifiers were unavailable. The results are therefore
exploratory and describe scan-level performance.

For Whole Tumour, the median absolute volume error was 5.62 mL.
The median signed relative volume error was +1.90%. Percentage errors
can become unstable when reference volumes are small.

The MSD authors also identify single-rater annotation as a dataset limitation.
Reference masks may contain annotation uncertainty, and this study did not
estimate inter-rater agreement.

See the [scientific report](reports/scientific_report.md) for methods,
confidence intervals, metric definitions, sensitivity analyses and limitations.

## Interactive viewer

Explore multimodal MRI, tumour segmentation maps and rotatable 3D surfaces
in the browser.

[Launch NeuroVision 3D MRI Viewer](https://neurovision-mri.pages.dev/)

The public explorer displays real study-derived group aggregates for the
validation and internal test groups.

It includes

- Axial, coronal and sagittal MRI views
- FLAIR, T1, T1gd and T2 sequences
- Whole Tumour, Tumour Core and Enhancing Tumour maps
- Reference and prediction comparisons
- Group-level overlap and error layers
- Rotatable 3D surfaces
- Approximate SRI24 atlas overlays

Individual scans, predictions and model weights are not distributed.

## MRI and 3D review

The local viewer links axial, coronal and sagittal planes to rotatable
3D surfaces. It supports multimodal MRI, regional masks, reference and
prediction comparisons, error layers and spatial coordinates.

Atlas overlays are shown only as approximate candidates in the public
explorer. No registration has independent landmark approval, so the
overlays cannot establish clinical localisation.

### Visual previews

| Multiplanar view | Surface comparison |
|---|---|
| ![Mean FLAIR and group contours](docs/viewer-multiplanar.png) | ![Group surfaces and errors](docs/viewer-surfaces.png) |

The previews show post-hoc group averages and masks in approximate SRI24
space. Group masks use a 10% inclusion threshold.

These visualisations support exploratory review. Individual anatomical
correspondence remains unverified.

## Radiomics and neuroanatomical mapping

PyRadiomics was used to compare quantitative features extracted from
reference and predicted masks.

The analysis included volume, surface area, sphericity, intensity
statistics and texture features.

Selected results

| Measurement | ICC |
|---|---:|
| WT voxel volume | 0.974 |
| ET voxel volume | 0.952 |
| WT sphericity | 0.602 |
| ET sphericity | 0.686 |

Volume measurements showed higher agreement than sphericity in the
evaluated scans.

The project also explored rigid registration using SRI24 and the LPBA40
parcellation. All 73 validation and 72 test registrations remain candidates
for anatomical review. No lobar estimates were independently approved.

## Tech stack

- **Deep learning** — PyTorch, MONAI, residual 3D U-Net
- **Medical imaging** — NiBabel, SimpleITK, SRI24, LPBA40
- **Radiomics** — PyRadiomics
- **Scientific computing** — NumPy, SciPy, pandas, Matplotlib
- **Frontend** — React, TypeScript, Vite, NiiVue, Three.js
- **Deployment** — Cloudflare Pages, GitHub Actions
- **Training** — Kaggle GPU, Jupyter Notebooks
- **Testing** — pytest, Ruff

## Repository

```text
configs/       Training and analysis settings
src/           Python package
scripts/       Training, restoration and analysis commands
notebooks/     Kaggle training and local analysis notebooks
frontend/      Local MRI viewer and public explorer
reports/       Scientific report
docs/          Reproduction instructions and atlas setup
tests/         Automated software checks
```

## Run locally

The documented setup targets Windows with PowerShell.

Requirements

- Python 3.10
- Node.js 24
- Windows C++ build tools and Windows SDK for PyRadiomics

From PowerShell in the repository root, run

```powershell
.\scripts\setup.ps1
```

After restoring the private `final01` run and binding the dataset, start
the local viewer

```powershell
.\.venv\Scripts\python.exe -m scripts.open_real_viewer --split test
```

Keep PowerShell open while using the viewer. Open the address printed
after `Viewer:`.

The local viewer prepares individual cases on first selection and requires
the dataset and saved evaluation outputs. The browser requires WebGL 2.

The public explorer uses precomputed group maps and can be opened directly
through the [online viewer](https://neurovision-mri.pages.dev/).

See the [reproduction guide](docs/REPRODUCTION.md) for Kaggle training,
restoration, local analysis and atlas setup.

## Data and attribution

MSD Task01 is part of the Medical Segmentation Decathlon.

- [MSD dataset entry](https://registry.opendata.aws/msd/)
- [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
- [Antonelli et al., 2022](https://doi.org/10.1038/s41467-022-30695-9)

The SRI24 atlas and LPBA40 parcellation are attributed to their original
creators.

- [SRI24 licence notice](https://www.nitrc.org/forum/forum.php?forum_id=2284)
- [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)
- [Rohlfing et al., 2010](https://doi.org/10.1002/hbm.20906)
- [Shattuck et al., 2008](https://doi.org/10.1016/j.neuroimage.2007.09.031)

### Derived visualisations

The group maps are derived from MSD MRI data and segmentation annotations.

The visualisations were created through spatial resampling, intensity
normalisation, group averaging and mask thresholding.

MSD-derived material remains subject to CC BY-SA 4.0 attribution and
ShareAlike requirements. Atlas-derived components retain their applicable
CC BY-SA 3.0 terms. Preserve the relevant attribution and licence notices
when redistributing or adapting these materials.

The public explorer includes provenance information for its derived maps.

Radiomics was performed using
[PyRadiomics](https://doi.org/10.1158/0008-5472.CAN-17-0339).

## Software licence

No licence is currently granted for reuse, modification or redistribution
of the original project code.

Third-party software, datasets, atlases and derived materials remain subject
to their respective licences.

## Scientific report

The complete [scientific report](reports/scientific_report.md) includes

- Model training and evaluation methods
- Segmentation metrics and confidence intervals
- Small-region performance
- Image-overlap sensitivity analysis
- Radiomic agreement
- Anatomical registration checks
- Study limitations and reproducibility information

## Research scope

NeuroVision demonstrates a complete technical workflow for 3D MRI
segmentation and quantitative analysis.

Independent patient-level evaluation, external validation and anatomical
landmark review remain necessary before clinical use can be considered.
