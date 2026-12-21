# NeuroVision MRI

NeuroVision compares reference and predicted glioma masks on multimodal MRI.
The project covers 3D segmentation, volume and boundary measurements, paired
radiomics, approximate anatomical mapping and local 3D review.

## Study overview

The model was trained on MSD Task01 BrainTumour using 339 training scans.
Seventy-three scans were used for validation and 72 for the internal test.
The selected checkpoint was epoch 90 of 100.

| Region | Mean Dice, 95% CI | Mean absolute volume error |
|---|---:|---:|
| Whole tumour | 88.5% [86.7–90.1] | 9.42 mL |
| Tumour core | 77.8% [73.4–81.9] | 6.04 mL |
| Enhancing tumour | 72.4% [65.5–78.5] | 2.86 mL |

These are exploratory scan-level results. Highly similar images occurred across
partitions, and verified patient identifiers were unavailable. Independent
clinical validation has not been performed.

The [scientific report](reports/scientific_report.md) describes the methods,
confidence intervals, sensitivity analyses, radiomics and limitations.

## Interactive viewer

The browser-based explorer shows linked MRI planes, rotatable 3D surfaces,
reference and prediction maps, and approximate atlas overlays for the test
and validation groups. It uses study aggregates and contains no individual
scans or model weights.

[ Launch NeuroVision 3D MRI Viewer](https://neurovision-mri.pages.dev/)

## MRI and 3D review

The local viewer links axial, coronal and sagittal planes to rotatable 3D
surfaces. It supports FLAIR, T1, T1gd and T2, regional masks, reference and
prediction comparisons, error layers, and coordinates. Atlas overlays are
available only for independently approved registrations.

| Multiplanar view | Surface comparison |
|---|---|
| ![Mean FLAIR and group contours](docs/viewer-multiplanar.png) | ![Group surfaces and errors](docs/viewer-surfaces.png) |

The previews show post-hoc group averages and masks in SRI24 space. Masks use a
10% group threshold. The underlying candidate registrations lack independent
landmark approval, so the previews cannot establish clinical localisation.
Individual scans, predictions and weights are not distributed.

## Repository

```text
configs/       Training and analysis settings
src/           Python package
scripts/       Training, restoration and analysis commands
notebooks/     Kaggle training and local analysis notebooks
frontend/      Local MRI and 3D viewer
reports/       Scientific report
docs/          Reproduction and atlas setup
tests/         Automated software checks
```

## Run locally

Install Python 3.10, Node.js 24 and the Windows C++ build tools required by
PyRadiomics. From PowerShell in the repository root, run

```powershell
.\scripts\setup.ps1
```

The setup builds the local viewer. After restoring the private final01 run and
binding the dataset, double-click `OPEN_LOCAL_VIEWER.cmd`. Keep its terminal
open. The terminal prints the local address if the browser does not open.
The viewer prepares each case when first selected.

See [reproduction instructions](docs/REPRODUCTION.md) for Kaggle training,
restoration, evaluation and local analysis. The viewer runs on the computer
using the local dataset and saved predictions. The hosted explorer uses
separate, precomputed group maps.


## Tech Stack

- **Deep learning:** PyTorch, MONAI, 3D CNNs
- **Medical imaging:** NiBabel, SimpleITK, SRI24, LPBA40
- **Radiomics:** PyRadiomics
- **Scientific computing:** NumPy, SciPy, pandas, Matplotlib
- **Frontend:** React, TypeScript, Vite, NiiVue, Three.js
- **Deployment:** Cloudflare Pages, GitHub Actions
- **Training:** Kaggle GPU, Jupyter Notebooks
- **Testing:** pytest, Ruff

## Data and attribution

MSD Task01 is part of the Medical Segmentation Decathlon. The
[AWS dataset entry](https://registry.opendata.aws/msd/) lists
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
The source was accessed on 21 December 2026.
See [Antonelli et al., 2022](https://doi.org/10.1038/s41467-022-30695-9).

The atlas is SRI24 with the LPBA40 parcellation. The
[SRI24 licence notice](https://www.nitrc.org/forum/forum.php?forum_id=2284)
specifies [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
See [Rohlfing et al., 2010](https://doi.org/10.1002/hbm.20906) and
[Shattuck et al., 2008](https://doi.org/10.1016/j.neuroimage.2007.09.031).
The previews use resampled, normalised group averages and thresholded masks.
Source atlas volumes are downloaded separately for local analysis.

Radiomics uses [PyRadiomics](https://doi.org/10.1158/0008-5472.CAN-17-0339).
The code is intended for research use. Software licensing remains to be selected
by the repository owner.
