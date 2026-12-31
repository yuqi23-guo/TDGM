from __future__ import annotations

import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(r"E:\baseline2025\temporal_case_tdgm096_20260715")
CASE_DIR = ROOT / "c0096_3vrj"
TRAJ_DIR = CASE_DIR / "traj_pdb"
POCKET_PDB = CASE_DIR / "c0096_3vrj_pocket10.pdb"
SEED_SDF = CASE_DIR / "c009_3.sdf"
INDEX_CSV = TRAJ_DIR / "c009_1_traj10_index.csv"
OUT_DIR = ROOT / "analysis_figures"

ATOM_COLORS = {
    "C": "#D29B2D",
    "N": "#2F6DB3",
    "O": "#D64A3A",
    "S": "#C9A227",
    "P": "#8E5EA2",
    "F": "#2AA876",
    "CL": "#2AA876",
    "BR": "#8B5A2B",
    "I": "#6A3D9A",
    "H": "#B8B8B8",
}
OKABE_ITO = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "red": "#D55E00",
    "purple": "#CC79A7",
}


def parse_pdb_atoms(path: Path, ligand_only: bool = False):
    coords = []
    elems = []
    serials = []
    with path.open() as f:
        for line in f:
            record = line[:6].strip()
            if ligand_only and record != "HETATM":
                continue
            if record not in {"ATOM", "HETATM"}:
                continue
            try:
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
            except ValueError:
                continue
            elem = line[76:78].strip().upper()
            if not elem:
                elem = "".join(ch for ch in line[12:16].strip() if ch.isalpha()).upper()[:2]
            if elem and elem[0].isdigit():
                elem = elem[1:]
            if elem == "CL":
                elem = "CL"
            elif elem:
                elem = elem[0]
            coords.append([x, y, z])
            elems.append(elem or "C")
            serials.append(line[6:11].strip())
    return np.asarray(coords, dtype=float), elems, serials


def parse_sdf_bonds(path: Path):
    lines = path.read_text(errors="ignore").splitlines()
    if len(lines) < 4:
        return []
    counts = lines[3]
    try:
        n_atoms = int(counts[0:3])
        n_bonds = int(counts[3:6])
    except ValueError:
        return []
    bonds = []
    for line in lines[4 + n_atoms : 4 + n_atoms + n_bonds]:
        try:
            a = int(line[0:3]) - 1
            b = int(line[3:6]) - 1
            order = int(line[6:9])
        except ValueError:
            continue
        bonds.append((a, b, order))
    return bonds


def parse_sdf_atoms(path: Path):
    lines = path.read_text(errors="ignore").splitlines()
    if len(lines) < 4:
        return np.zeros((0, 3), dtype=float), []
    counts = lines[3]
    try:
        n_atoms = int(counts[0:3])
    except ValueError:
        return np.zeros((0, 3), dtype=float), []
    coords = []
    elems = []
    for line in lines[4 : 4 + n_atoms]:
        try:
            coords.append([float(line[0:10]), float(line[10:20]), float(line[20:30])])
        except ValueError:
            continue
        elems.append(line[31:34].strip().upper() or "C")
    return np.asarray(coords, dtype=float), elems


def kabsch_rmsd(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) == 0 or a.shape != b.shape:
        return float("nan")
    aa = a - a.mean(axis=0, keepdims=True)
    bb = b - b.mean(axis=0, keepdims=True)
    cov = aa.T @ bb
    u, _, vt = np.linalg.svd(cov)
    d = np.sign(np.linalg.det(u @ vt))
    rot = u @ np.diag([1.0, 1.0, d]) @ vt
    aligned = aa @ rot
    return float(np.sqrt(np.mean(np.sum((aligned - bb) ** 2, axis=1))))


def rigid_align_transform(src: np.ndarray, target: np.ndarray):
    src_center = src.mean(axis=0, keepdims=True)
    target_center = target.mean(axis=0, keepdims=True)
    aa = src - src_center
    bb = target - target_center
    cov = aa.T @ bb
    u, _, vt = np.linalg.svd(cov)
    d = np.sign(np.linalg.det(u @ vt))
    rot = u @ np.diag([1.0, 1.0, d]) @ vt
    return src_center, target_center, rot


def apply_rigid_transform(coords: np.ndarray, src_center: np.ndarray, target_center: np.ndarray, rot: np.ndarray) -> np.ndarray:
    return (coords - src_center) @ rot + target_center


def pairwise_dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    diff = a[:, None, :] - b[None, :, :]
    return np.sqrt(np.sum(diff * diff, axis=2))


def bond_mae(coords: np.ndarray, final_coords: np.ndarray, bonds) -> float:
    vals = []
    for a, b, _ in bonds:
        if a < len(coords) and b < len(coords) and a < len(final_coords) and b < len(final_coords):
            vals.append(abs(np.linalg.norm(coords[a] - coords[b]) - np.linalg.norm(final_coords[a] - final_coords[b])))
    return float(np.mean(vals)) if vals else float("nan")


def internal_clash_pairs(coords: np.ndarray, bonds) -> int:
    bonded = {tuple(sorted((a, b))) for a, b, _ in bonds}
    count = 0
    for i in range(len(coords)):
        for j in range(i + 1, len(coords)):
            if (i, j) in bonded:
                continue
            if np.linalg.norm(coords[i] - coords[j]) < 1.20:
                count += 1
    return count


def write_metrics():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    index = pd.read_csv(INDEX_CSV)
    pocket_coords, pocket_elems, _ = parse_pdb_atoms(POCKET_PDB, ligand_only=False)
    pocket_coords = pocket_coords[[e != "H" for e in pocket_elems]]
    bonds = parse_sdf_bonds(SEED_SDF)
    seed_coords, _ = parse_sdf_atoms(SEED_SDF)

    frames = []
    for _, row in index.iterrows():
        coords, elems, _ = parse_pdb_atoms(TRAJ_DIR / row["pdb_file"], ligand_only=True)
        frames.append((row, coords, elems))
    final_coords_raw = frames[-1][1]
    if len(seed_coords) == len(final_coords_raw):
        src_center, target_center, rot = rigid_align_transform(final_coords_raw, seed_coords)
        aligned_frames = []
        for row, coords, elems in frames:
            aligned_frames.append((row, apply_rigid_transform(coords, src_center, target_center, rot), elems))
        frames_for_metrics = aligned_frames
        alignment_note = str(SEED_SDF.name)
    else:
        frames_for_metrics = frames
        alignment_note = "none_atom_count_mismatch"
    final_coords = frames_for_metrics[-1][1]
    pocket_centroid = pocket_coords.mean(axis=0)

    rows = []
    for row, coords, elems in frames_for_metrics:
        dmat = pairwise_dist(coords, pocket_coords)
        nearest = dmat.min(axis=1)
        center = coords.mean(axis=0)
        rg = math.sqrt(float(np.mean(np.sum((coords - center) ** 2, axis=1))))
        rows.append(
            {
                "case_id": "TDGM-096-3",
                "alignment_reference_sdf": alignment_note,
                "frame_id": int(row["frame_id"]),
                "progress_pct": int(row["progress_pct"]),
                "diffusion_time_label": int(row["diffusion_time_label"]),
                "trajectory_index": int(row["trajectory_index"]),
                "trajectory_length": int(row["trajectory_length"]),
                "n_ligand_atoms": int(len(coords)),
                "min_protein_ligand_dist_A": float(nearest.min()),
                "mean_nearest_protein_ligand_dist_A": float(nearest.mean()),
                "contact_count_2_0_4_5A": int(((nearest >= 2.0) & (nearest <= 4.5)).sum()),
                "contact_rate_2_0_4_5A": float(((nearest >= 2.0) & (nearest <= 4.5)).mean()),
                "pl_clash_count_lt_1_8A": int((nearest < 1.8).sum()),
                "pl_clash_rate_lt_1_8A": float((nearest < 1.8).mean()),
                "ligand_internal_clash_pairs_lt_1_2A": internal_clash_pairs(coords, bonds),
                "radius_of_gyration_A": rg,
                "center_to_pocket_centroid_A": float(np.linalg.norm(center - pocket_centroid)),
                "kabsch_rmsd_to_final_A": kabsch_rmsd(coords, final_coords),
                "bond_length_mae_to_final_A": bond_mae(coords, final_coords, bonds),
                "pdb_file": row["pdb_file"],
            }
        )
    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUT_DIR / "tdgm096_temporal_metrics.csv", index=False)
    return metrics, frames_for_metrics, pocket_coords, bonds


def setup_style():
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def plot_metrics(metrics: pd.DataFrame):
    setup_style()
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.7), constrained_layout=True)
    x = metrics["progress_pct"]
    panels = [
        ("kabsch_rmsd_to_final_A", "RMSD to final (A)", OKABE_ITO["blue"], "o"),
        ("contact_rate_2_0_4_5A", "Pocket contact rate", OKABE_ITO["green"], "s"),
        ("min_protein_ligand_dist_A", "Minimum P-L distance (A)", OKABE_ITO["red"], "^"),
        ("bond_length_mae_to_final_A", "Bond-length MAE (A)", OKABE_ITO["orange"], "D"),
    ]
    for label, ax in zip("abcd", axes.ravel()):
        ax.text(-0.18, 1.08, label, transform=ax.transAxes, fontweight="bold", fontsize=10)
    for ax, (col, ylabel, color, marker) in zip(axes.ravel(), panels):
        ax.plot(x, metrics[col], color=color, marker=marker, markersize=4.2, linewidth=1.7)
        if col == "min_protein_ligand_dist_A":
            ax.axhline(1.8, color="#666666", linestyle=(0, (3, 2)), linewidth=0.9)
            ax.text(2, 1.83, "clash threshold", color="#666666", fontsize=7, va="bottom")
        ax.set_xlabel("Generation progress (%)")
        ax.set_ylabel(ylabel)
        ax.set_xlim(-2, 102)
        ax.set_xticks([0, 20, 40, 60, 80, 100])
        ax.grid(axis="y", color="#E5E5E5", linewidth=0.6)
    axes.ravel()[1].set_ylim(-0.02, 1.02)
    fig.savefig(OUT_DIR / "tdgm096_temporal_metrics.png", dpi=450)
    fig.savefig(OUT_DIR / "tdgm096_temporal_metrics.pdf")
    fig.savefig(OUT_DIR / "tdgm096_temporal_metrics.svg")
    plt.close(fig)


def pca_project(points: np.ndarray):
    center = points.mean(axis=0, keepdims=True)
    x = points - center
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    return center, vt[:2].T


def draw_frame_grid(metrics: pd.DataFrame, frames, pocket_coords: np.ndarray, bonds):
    setup_style()
    final_center = frames[-1][1].mean(axis=0)
    local_pocket = pocket_coords[np.linalg.norm(pocket_coords - final_center, axis=1) < 7.0]
    if len(local_pocket) < 20:
        local_pocket = pocket_coords[np.linalg.norm(pocket_coords - final_center, axis=1) < 10.0]
    all_lig = np.vstack([coords for _, coords, _ in frames])
    center, axes = pca_project(np.vstack([all_lig, local_pocket]))

    fig, axs = plt.subplots(2, 6, figsize=(7.2, 3.8), constrained_layout=True)
    flat_axes = axs.ravel()
    pocket_2d = (local_pocket - center) @ axes
    for ax, (_, coords, elems), (_, metric) in zip(flat_axes, frames, metrics.iterrows()):
        lig_2d = (coords - center) @ axes
        ax.scatter(pocket_2d[:, 0], pocket_2d[:, 1], s=4, c="#D8D8D8", alpha=0.42, linewidths=0)
        for a, b, order in bonds:
            if a < len(lig_2d) and b < len(lig_2d):
                ax.plot([lig_2d[a, 0], lig_2d[b, 0]], [lig_2d[a, 1], lig_2d[b, 1]], color="#5B5B5B", lw=1.35 + 0.35 * min(order, 2), alpha=0.9)
        for elem in sorted(set(elems)):
            mask = [e == elem for e in elems]
            pts = lig_2d[mask]
            ax.scatter(pts[:, 0], pts[:, 1], s=28, c=ATOM_COLORS.get(elem, "#777777"), edgecolors="white", linewidths=0.45, zorder=3)
        ax.set_title(f"{int(metric['progress_pct'])}%", fontsize=8, pad=2)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal", adjustable="box")
        for spine in ax.spines.values():
            spine.set_color("#E2E2E2")
            spine.set_linewidth(0.6)
    for ax in flat_axes[len(frames) :]:
        ax.axis("off")
    flat_axes[0].text(-0.18, 1.18, "a", transform=flat_axes[0].transAxes, fontweight="bold", fontsize=10)
    fig.savefig(OUT_DIR / "tdgm096_generation_trajectory_grid.png", dpi=450)
    fig.savefig(OUT_DIR / "tdgm096_generation_trajectory_grid.pdf")
    fig.savefig(OUT_DIR / "tdgm096_generation_trajectory_grid.svg")
    plt.close(fig)


def main():
    metrics, frames, pocket_coords, bonds = write_metrics()
    plot_metrics(metrics)
    draw_frame_grid(metrics, frames, pocket_coords, bonds)
    summary = metrics[
        [
            "progress_pct",
            "kabsch_rmsd_to_final_A",
            "contact_rate_2_0_4_5A",
            "pl_clash_count_lt_1_8A",
            "bond_length_mae_to_final_A",
            "radius_of_gyration_A",
        ]
    ]
    print(summary.to_string(index=False))
    print(OUT_DIR)


if __name__ == "__main__":
    main()
