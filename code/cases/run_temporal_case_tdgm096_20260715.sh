#!/usr/bin/env bash
set -euo pipefail

source /root/miniconda3/etc/profile.d/conda.sh
conda activate mol
cd /root/autodl-tmp/PMDM

EXP=/root/autodl-tmp/PMDM/experiments/temporal_case_tdgm096_20260715
CASE_DIR="$EXP/c0096_3vrj"
SRC_CASE=/root/autodl-tmp/PMDM/experiments/opt_plclash_lategeom_valid100_best10_20260705/plclash_lategeom_v1/c0096_3vrj
SRC_PDB="$SRC_CASE/c0096_3vrj_pocket10.pdb"
SRC_SDF="$SRC_CASE/generate_ref/c009_3.sdf"
TMP_SAMPLE="$EXP/sample_for_pdb_traj10.py"
LOG="$EXP/tdgm096_traj10_run.log"

mkdir -p "$CASE_DIR"
cp "$SRC_PDB" "$CASE_DIR/c0096_3vrj_pocket10.pdb"
cp "$SRC_SDF" "$CASE_DIR/c009_3.sdf"

python - <<'PY'
from pathlib import Path
import re

root = Path('/root/autodl-tmp/PMDM')
src = root / 'sample_for_pdb.py'
dst = root / 'experiments/temporal_case_tdgm096_20260715/sample_for_pdb_traj10.py'
text = src.read_text()

replacement = r'''def export_ligand_stage_frames(pos_gen_traj, atom_type_final, ligand_batch, sample_index, out_dir, prefix):
    """Export 11 denoising snapshots for one ligand sample without modifying the source script."""
    import csv
    if pos_gen_traj is None or len(pos_gen_traj) == 0:
        return
    os.makedirs(out_dir, exist_ok=True)
    total = len(pos_gen_traj)
    raw_indices = np.linspace(0, total - 1, 11).round().astype(int).tolist()
    pick_indices = []
    for idx in raw_indices:
        if idx not in pick_indices:
            pick_indices.append(idx)
    rows = []
    denom = max(len(pick_indices) - 1, 1)
    for frame_id, traj_idx in enumerate(pick_indices):
        progress_pct = int(round(100 * frame_id / denom))
        denoise_t = int(round(100 - progress_pct))
        frames = unbatch(pos_gen_traj[traj_idx], ligand_batch)
        if sample_index >= len(frames):
            continue
        out_name = '{}_frame{:02d}_t{:03d}.pdb'.format(prefix, frame_id, denoise_t)
        out_path = os.path.join(out_dir, out_name)
        save_ligand_pdb_frame(frames[sample_index], atom_type_final, out_path)
        rows.append({
            'frame_id': frame_id,
            'progress_pct': progress_pct,
            'diffusion_time_label': denoise_t,
            'trajectory_index': int(traj_idx),
            'trajectory_length': int(total),
            'pdb_file': out_name,
        })
    csv_path = os.path.join(out_dir, '{}_traj10_index.csv'.format(prefix))
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['frame_id', 'progress_pct', 'diffusion_time_label', 'trajectory_index', 'trajectory_length', 'pdb_file'])
        writer.writeheader()
        writer.writerows(rows)

'''

pattern = re.compile(r"def export_ligand_stage_frames\(.*?\n(?=def )", re.S)
new_text, n = pattern.subn(replacement, text, count=1)
if n != 1:
    raise SystemExit('failed to replace export_ligand_stage_frames block')
new_text = new_text.replace('dtype=torch.int64', 'dtype=np.int64')
new_text = new_text.replace('dtype=np.int)', 'dtype=int)')
new_text = new_text.replace('torch.zeros([pos.size(0), len(ATOM_FAMILIES)], dtype=np.int64)', 'torch.zeros([pos.size(0), len(ATOM_FAMILIES)], dtype=torch.int64)')

dst.parent.mkdir(parents=True, exist_ok=True)
dst.write_text(new_text)
print(dst)
PY

PYTHONPATH=/root/autodl-tmp/PMDM python "$TMP_SAMPLE" \
  --pdb_path "$CASE_DIR/c0096_3vrj_pocket10.pdb" \
  --sdf_path "$CASE_DIR/c009_3.sdf" \
  --num_atom 20 \
  --build_method reconstruct \
  --ckpt checkpoints/500.pt \
  --save_sdf True \
  --save_traj_pdb True \
  --num_samples 1 \
  --batch_size 1 \
  --clip 1.0 \
  --n_steps 100 \
  --sampling_type generalized \
  --eta 1.0 \
  --grad_mode projected \
  --guidance_scale 0.01 \
  --guidance_start 0 \
  --guidance_end 999 \
  --atom_prior_scale 1.0 \
  --temporal_guidance_type uniform \
  --lambda_place 0.3 \
  --lambda_contact 2.0 \
  --lambda_clash 2.0 \
  --lambda_pl_clash 4.0 \
  --contact_min 2.0 \
  --contact_max 4.5 \
  --contact_target_ratio 0.4 \
  --guidance_norm_clip 3.0 \
  --guidance_projection mixed_stage \
  --physics_energy_type four_term \
  --lambda_bond 1.5 \
  --lambda_pocket 0.4 \
  --lambda_center 0.5 \
  --late_geom_boost 3.0 \
  --late_attr_scale 0.1 \
  --bond_target 1.5 \
  --ligand_clash_cutoff 1.2 \
  --pocket_sigma 1.0 \
  --mix_alpha 0.5 \
  --mix_alpha_early 0.6 \
  --mix_alpha_middle 0.4 \
  --mix_alpha_late 0.0 \
  --adaptive_alpha_place 1.0 \
  --adaptive_alpha_contact 1.0 \
  --adaptive_alpha_clash 4.0 \
  > "$LOG" 2>&1

tar -czf /root/autodl-tmp/PMDM/experiments/temporal_case_tdgm096_20260715.tar.gz -C /root/autodl-tmp/PMDM/experiments temporal_case_tdgm096_20260715
echo "DONE $EXP"
