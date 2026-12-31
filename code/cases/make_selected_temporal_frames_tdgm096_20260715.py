from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze_temporal_case_tdgm096_20260715 import (
    ATOM_COLORS,
    OUT_DIR,
    POCKET_PDB,
    SEED_SDF,
    TRAJ_DIR,
    apply_rigid_transform,
    parse_pdb_atoms,
    parse_sdf_atoms,
    parse_sdf_bonds,
    pca_project,
    rigid_align_transform,
    setup_style,
)


INDEX_CSV = TRAJ_DIR / "c009_1_traj10_index.csv"
METRICS_CSV = OUT_DIR / "tdgm096_temporal_metrics.csv"
SELECTED_PROGRESS = [0, 30, 50, 70, 100]
STAGE_LABELS = {
    0: "initial coarse",
    30: "local contact stress",
    50: "mid refinement",
    70: "near-converged",
    100: "final ligand",
}


def load_aligned_frames():
    index = pd.read_csv(INDEX_CSV)
    seed_coords, _ = parse_sdf_atoms(SEED_SDF)
    raw_frames = []
    for _, row in index.iterrows():
        coords, elems, _ = parse_pdb_atoms(TRAJ_DIR / row["pdb_file"], ligand_only=True)
        raw_frames.append((row, coords, elems))

    final_raw = raw_frames[-1][1]
    src_center, target_center, rot = rigid_align_transform(final_raw, seed_coords)
    frames = []
    for row, coords, elems in raw_frames:
        frames.append((row, apply_rigid_transform(coords, src_center, target_center, rot), elems))
    return frames


def make_selected_figure():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    setup_style()
    metrics = pd.read_csv(METRICS_CSV)
    frames = load_aligned_frames()
    bonds = parse_sdf_bonds(SEED_SDF)
    pocket_coords, pocket_elems, _ = parse_pdb_atoms(POCKET_PDB, ligand_only=False)
    pocket_coords = pocket_coords[[e != "H" for e in pocket_elems]]

    frame_map = {int(row["progress_pct"]): (row, coords, elems) for row, coords, elems in frames}
    metric_map = {int(row["progress_pct"]): row for _, row in metrics.iterrows()}

    selected = [frame_map[p] for p in SELECTED_PROGRESS]
    final_center = frame_map[100][1].mean(axis=0)
    local_pocket = pocket_coords[np.linalg.norm(pocket_coords - final_center, axis=1) < 7.0]
    if len(local_pocket) < 20:
        local_pocket = pocket_coords[np.linalg.norm(pocket_coords - final_center, axis=1) < 10.0]

    all_lig = np.vstack([coords for _, coords, _ in selected])
    center, axes = pca_project(np.vstack([all_lig, local_pocket]))
    pocket_2d = (local_pocket - center) @ axes

    fig, axs = plt.subplots(1, 5, figsize=(7.2, 2.35), constrained_layout=True)
    for ax, progress in zip(axs, SELECTED_PROGRESS):
        _, coords, elems = frame_map[progress]
        metric = metric_map[progress]
        lig_2d = (coords - center) @ axes

        ax.scatter(pocket_2d[:, 0], pocket_2d[:, 1], s=5, c="#D8D8D8", alpha=0.40, linewidths=0)
        for a, b, order in bonds:
            if a < len(lig_2d) and b < len(lig_2d):
                ax.plot(
                    [lig_2d[a, 0], lig_2d[b, 0]],
                    [lig_2d[a, 1], lig_2d[b, 1]],
                    color="#5C5C5C",
                    lw=1.45 + 0.35 * min(order, 2),
                    alpha=0.92,
                    zorder=2,
                )
        for elem in sorted(set(elems)):
            mask = [e == elem for e in elems]
            pts = lig_2d[mask]
            ax.scatter(
                pts[:, 0],
                pts[:, 1],
                s=34,
                c=ATOM_COLORS.get(elem, "#777777"),
                edgecolors="white",
                linewidths=0.5,
                zorder=3,
            )

        ax.set_title(f"{progress}%\n{STAGE_LABELS[progress]}", fontsize=7.5, pad=2)
        ax.text(
            0.02,
            0.03,
            f"RMSD {metric['kabsch_rmsd_to_final_A']:.2f} A\nbond MAE {metric['bond_length_mae_to_final_A']:.2f} A",
            transform=ax.transAxes,
            fontsize=6.5,
            va="bottom",
            ha="left",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 1.5},
        )
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal", adjustable="box")
        for spine in ax.spines.values():
            spine.set_color("#E1E1E1")
            spine.set_linewidth(0.7)

    axs[0].text(-0.13, 1.12, "a", transform=axs[0].transAxes, fontweight="bold", fontsize=10)
    out_base = OUT_DIR / "tdgm096_selected_five_temporal_frames"
    fig.savefig(out_base.with_suffix(".png"), dpi=450)
    fig.savefig(out_base.with_suffix(".pdf"))
    fig.savefig(out_base.with_suffix(".svg"))
    plt.close(fig)
    print(out_base.with_suffix(".png"))


if __name__ == "__main__":
    make_selected_figure()
