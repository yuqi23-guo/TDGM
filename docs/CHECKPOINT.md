# Model checkpoint

The TDGM sampler uses a frozen PMDM checkpoint. The checkpoint used for the
reported experiments is:

| Item | Value |
|---|---|
| Filename | `500.pt` |
| Size | 61 MB |
| SHA-256 | `733bef7961e25ab077f9f9e7ee8d7dbe38a655c0c0e91a7ed38d589af17634f9` |

The checkpoint is **not redistributed** in this repository. Obtain it from the
PMDM release:

- PMDM repository: https://github.com/Layne-Huang/PMDM
- Pretrained models: Zenodo record 10630921
  (https://zenodo.org/records/10630921)

or from the corresponding author. After download, verify the SHA-256:

```bash
sha256sum 500.pt
# expected:
# 733bef7961e25ab077f9f9e7ee8d7dbe38a655c0c0e91a7ed38d589af17634f9
```

On Windows PowerShell:

```powershell
Get-FileHash .\500.pt -Algorithm SHA256
```

Place the checkpoint at `code/tdgm/checkpoints/500.pt` for the unified
protocol, or pass its path with `--ckpt` for the original protocol. Do not
commit the checkpoint to the repository.

The reported timings in Supplementary Table S2 were measured on an NVIDIA A800
80 GB GPU.
