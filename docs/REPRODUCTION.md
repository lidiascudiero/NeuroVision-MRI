# Reproduction guide

## Local setup

Install Python 3.10, Node.js 24 and the Windows C++ build tools with a Windows
SDK. The PowerShell setup creates a local virtual environment, installs CPU
dependencies and builds the viewer.

```powershell
.\scripts\setup.ps1
```

Run commands from the repository root. Keep datasets, checkpoints and executed
notebooks outside the public repository.

## Kaggle training

Build the source bundle and the two English notebooks locally.

```powershell
.\.venv\Scripts\python.exe -m scripts.package_final
```

Import `dist/NeuroVision_final.ipynb` into a private Kaggle notebook. Attach
`dist/neurovision-final-source.zip` as a private input, enable GPU and Internet,
then use **Save Version → Save & Run All**. The notebook obtains Task01 if no
compatible dataset input is attached.

If the run reports `PAUSED`, import `dist/NeuroVision_final_resume.ipynb` into
a new private notebook. Attach the same source bundle and the output of the
latest successful session containing `final01-real.zip` and its matching
`final01-real.zip.sha256`. Repeat until the status is `COMPLETED` or
`EARLY_STOPPED`. Keep the final archive and checksum together.

## Restore and analyse

Place the two final files in `dist/`. If the extracted Task01 dataset already
exists, set its path before restoring.

```powershell
$env:NV_DATASET = 'D:\MRI\Task01_BrainTumour'
.\.venv\Scripts\python.exe -m scripts.restore_final
.\.venv\Scripts\python.exe -m scripts.run_analysis
```

If `NV_DATASET` is unset, the restore command downloads Task01. Restore runs
once and verifies the archive and dataset. Analysis defaults to validation.
The notebooks write executed copies under `runs/real/final01/val/notebooks/`.
Those files can contain individual images and identifiers.

The test set is evaluated only after validation review and a protocol freeze.
For a new run, complete the freeze and test commands explicitly. For the
already evaluated final01 run, reuse the saved predictions and reports.

```powershell
.\.venv\Scripts\neurovision.exe freeze --run final01
.\.venv\Scripts\neurovision.exe evaluate --run final01 --split test --device cpu
.\.venv\Scripts\python.exe -m scripts.run_analysis --split test
```

These commands reject an existing freeze or completed test. Do not remove
those records to rerun an experiment.

## Radiomics and anatomy

The analysis runner extracts paired features from reference and predicted
masks. Results and missing values are stored under the selected split.
Install and verify the atlas separately before anatomical mapping.

```powershell
.\.venv\Scripts\python.exe -m scripts.setup_sri24
.\.venv\Scripts\python.exe -m scripts.setup_sri24 --offline
.\.venv\Scripts\python.exe -m scripts.run_analysis --start 9
```

See [atlas review](atlas.md) for the landmark approval procedure. Candidate
registrations remain unapproved until independently reviewed.

## Local 3D viewer

After restoring the dataset and evaluation results, double-click `APRI_VIEWER_REALE.cmd`.

Alternatively, run from the repository root in PowerShell.

```powershell
.\.venv\Scripts\python.exe -m scripts.open_real_viewer --split test
```

Keep the terminal open. Open the address printed next to `Viewer:`.

Use `--split val` for validation cases.

### Rebuild the viewer

If the interface does not appear, stop the server with Ctrl+C and run.

```powershell
npm --prefix frontend ci
npm --prefix frontend run build
.\.venv\Scripts\python.exe -m scripts.open_real_viewer --split test
```

The viewer requires WebGL 2. Individual cases require the local dataset and saved evaluation outputs.

## Checks

```powershell
.\.venv\Scripts\python.exe -m pytest -q
npm --prefix frontend test
npm --prefix frontend run build
```

The automated fixtures use synthetic arrays for software verification.
Study measurements come from the restored Task01 run.
