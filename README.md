# TDGM

**Time-Dependent Directional Guidance for Pocket-Conditioned 3D Molecular Generation**

TDGM guides [PMDM](https://github.com/Layne-Huang/PMDM) as it generates 3D molecules for a protein binding pocket. It controls when to apply physical corrections and which directions to allow, without retraining the model.

This repository includes the [sampling and analysis code](code/), [data for 100 protein pockets](data/), and [tables and figure data](results/) from the TDGM manuscript.

## Verify the results

Run these commands from the repository root with Python 3.10 or later. The checks use the included data and require no GPU or model weights.

```bash
python -m pip install -r requirements-analysis.txt
python code/analysis/verify_release.py
```

A successful run ends with `ALL RELEASE CHECKS PASSED`. The script checks Table 2, Tables S1–S4, contact and hydrogen-bond counts in Table S5, and structure counts. For Table 1, it checks only the row count and column names. The [provenance notes](docs/PROVENANCE.md) explain which records are available.

## Run TDGM

See the [reproducibility guide](docs/REPRODUCIBILITY.md) for the sampling environment and the [checkpoint instructions](docs/CHECKPOINT.md) for the pretrained PMDM weights. The [release guide](RELEASE_GUIDE.md) maps each manuscript table and figure to its source files.

## Citation and license

Please cite the [TDGM manuscript](CITATION.cff) and [PMDM](https://doi.org/10.1038/s41467-024-46569-1). The [MIT License](LICENSE) covers TDGM-specific code and documentation. See [NOTICE.md](NOTICE.md) for third-party code and dataset terms.
