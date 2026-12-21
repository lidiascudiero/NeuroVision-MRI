# Notebooks

The final Kaggle entry point is [NeuroVision_final.ipynb](NeuroVision_final.ipynb).
Generate the resume notebook and source bundle with
`python -m scripts.package_final`.

The numbered notebooks cover local data checks and analysis.

| Notebook | Purpose |
|---|---|
| [01](01_data_qc.ipynb) | Data and geometry checks |
| [02](02_validation_errors.ipynb) | Validation error review |
| [03](03_kaggle_training.ipynb) | Generic Kaggle training entry point |
| [04](04_training_analysis.ipynb) | Training history and checkpoint selection |
| [05](05_inference.ipynb) | Local inference |
| [06](06_evaluation.ipynb) | Segmentation metrics |
| [07](07_error_analysis.ipynb) | Error analysis |
| [08](08_radiomics.ipynb) | Paired radiomics |
| [09](09_neuroanatomical_mapping.ipynb) | Atlas registration review |
| [10](10_3d_visualization.ipynb) | Local 3D review |
| [11](11_final_results.ipynb) | Study summary |

Use the project Python environment for local execution. Executed notebooks
can contain individual scan information and should remain private.

See the [reproduction guide](../docs/REPRODUCTION.md) for the full workflow.
