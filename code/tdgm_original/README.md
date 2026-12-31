# TDGM original 100-pocket protocol

This directory contains the sampler and evaluation code used for the original
100-pocket aggregate comparison reported in Table 1 and for the archived
direction-filtering experiment. It includes the composition prior, the earlier
pocket/mixed-stage projection logic, and the original environment specification.

This package was originally prepared for a conference submission and is included
here as the original protocol used for the manuscript's main aggregate table.

## Contents

- `sample_for_pdb.py`: sample ligands for one prepared pocket.
- `sample_batch.py`: batch sampling interface.
- `models/epsnet/MDM_pocket_coor_shared.py`: PMDM reverse sampler with TDGM
  guidance.
- `utils/physics_guidance.py`: physical energy and direction utilities.
- `experiments/direction_factorial/`: sampler and analysis for the
  pocket-paired direction-filtering comparison.
- `evaluation/`, `vina_score_*.py`, and property scripts: evaluation code.
- `evaluation/fpscores.pkl.gz`: fragment-score lookup for the synthetic
  accessibility scorer.
- `mol.yml` and `evaluation/env_adt.yml`: environment specifications.

## Environment and external assets

```bash
conda env create -f mol.yml
conda activate mol
```

Docking additionally needs a QuickVina 2 or AutoDock Vina executable, Open
Babel, and receptor-preparation tools. The archived scripts use the environment
variables `VINA_BIN`, `QVINA_BIN`, `OBABEL_BIN`, or
`ADT_PREPARE_RECEPTOR4` where applicable.

The pretrained checkpoint and CrossDocked-derived pocket files are not included
in this subdirectory. The checkpoint used in the reported experiments is
`500.pt` with SHA-256
`733bef7961e25ab077f9f9e7ee8d7dbe38a655c0c0e91a7ed38d589af17634f9`.
See [../../docs/CHECKPOINT.md](../../docs/CHECKPOINT.md). The 100-pocket inputs
are in `../../data/pockets/`.

## Single-pocket sampling

From this directory, with the `mol` environment active:

```bash
python sample_for_pdb.py \
  --ckpt /path/to/500.pt \
  --pdb_path /path/to/pocket10.pdb \
  --num_samples 3 --num_atom 20 --batch_size 1 \
  --save_sdf True --clip 1.0 --n_steps 100 \
  --sampling_type generalized --eta 1.0 \
  --grad_mode projected --atom_prior_scale 1.0 \
  --guidance_scale 0.01 --guidance_start 0 --guidance_end 999 \
  --temporal_guidance_type uniform --physics_energy_type four_term \
  --lambda_bond 1.5 --lambda_clash 2.0 --lambda_pl_clash 4.0 \
  --lambda_pocket 0.4 --lambda_center 0.5 \
  --late_geom_boost 3.0 --late_attr_scale 0.1 \
  --bond_target 1.5 --ligand_clash_cutoff 1.2 --pocket_sigma 1.0 \
  --guidance_norm_clip 3.0 --guidance_projection mixed_stage \
  --mix_alpha 0.5 --mix_alpha_early 0.6 \
  --mix_alpha_middle 0.4 --mix_alpha_late 0.0
```

This is the configuration documented in the original package. Run
`python sample_for_pdb.py --help` for the full option list.

## Direction-filtering comparison

```bash
export TDGM_POCKET_MANIFEST=/path/to/pockets_100.tsv
export TDGM_CHECKPOINT=/path/to/500.pt
export TDGM_DIRECTION_OUTPUT=/path/to/output_directory
python experiments/direction_factorial/run_direction_factorial.py
python experiments/direction_factorial/evaluate_direction_factorial.py
```

The manifest is a TSV of the ordered 100-pocket list with the expected columns
documented in the script. The archived direction summary data are in
`../../data/direction/`.

## Data scope

The full 10,000-candidate original-protocol archive is not included in this
release. The 985 PMDM and 964 TDGM retained structures in
`../../data/structures/` are the inputs to the 100-pocket geometry/strain
analysis. See [../../docs/PROVENANCE.md](../../docs/PROVENANCE.md).
