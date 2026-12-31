"""TDGM-v2 inference guidance.

Design goals
------------
* No complete-graph "bond" term.  Only ligand-ligand repulsion,
  protein-ligand repulsion (soft-min per ligand atom), a contact-shell
  attraction, and a centering term are used.
* The physical correction is projected away from directions that oppose the
  deterministic PMDM update, so <c_safe, dx_PMDM> >= 0.
* Time is expressed as normalized progress in [0, 1], not raw diffusion index.
* Every energy returns finite values; the caller can log per-step diagnostics.

This module is intentionally self-contained so the legacy sampler is untouched
when guidance_version != "v2".
"""
import math
import torch

from utils.physics_guidance import get_projection_direction_nn

# H, C, N, O, F, P, S, Cl (same order as the ligand atom decoder)
RADII = torch.tensor([1.20, 1.70, 1.55, 1.52, 1.47, 1.80, 1.80, 1.75])
PROT_RADIUS = 1.70

# Per-step diagnostics; the runner clears this before each sample.
DIAG = []


def _radii_from_types(atom_type):
    """Soft element radii from the first 8 logits/probabilities."""
    p = torch.softmax(atom_type[:, :8].float(), dim=-1)
    return p @ RADII.to(atom_type.device)


def _softmin(d, tau=0.2):
    return -tau * torch.logsumexp(-d / tau, dim=-1)


def compute_energy_v2(x, p, r_lig, r_prot, lambdas, lambda_bond=0.0, bond_cutoff=1.9,
                      prot_elem=None, lig_probs=None, lambda_contact=0.0):
    """Energy for ONE graph.

    x: [n, 3] ligand, p: [m, 3] protein, r_lig: [n], r_prot: scalar or [m].
    Returns a scalar tensor.
    """
    n = x.shape[0]
    if n == 0 or p.shape[0] == 0:
        return x.new_tensor(0.0)

    # ligand-ligand: only severe overlap, no attraction
    d_ll = torch.cdist(x, x)
    d_ll = d_ll + torch.eye(n, device=x.device, dtype=x.dtype) * 1e6
    pair_r = r_lig[:, None] + r_lig[None, :]
    e_ll = (torch.relu(0.8 * pair_r - d_ll) ** 2).mean()

    # protein-ligand: soft-min over protein atoms, so one close atom is not
    # averaged away by hundreds of distant atoms
    d_pl = torch.cdist(x, p)
    m_pl = _softmin(d_pl)
    e_pl = (torch.relu(0.8 * (r_lig + r_prot) - m_pl) ** 2).mean()

    # contact shell: minimum at surface distance ~0.4 A, gated away from overlap
    s = m_pl - (r_lig + r_prot)
    gate = torch.sigmoid(10.0 * (s + 0.2))
    e_shell = (-torch.exp(-((s - 0.4) ** 2) / (2.0 * 0.5 ** 2)) * gate).mean()

    # global placement: ligand centroid vs pocket centroid, normalized
    pc = p.mean(dim=0)
    pr = torch.norm(p - pc, dim=-1).mean().clamp(min=1.0)
    lc = x.mean(dim=0)
    e_center = (torch.norm(lc - pc) / pr) ** 2

    e_bond = x.new_tensor(0.0)
    if lambda_bond > 0:
        mask = (d_ll < bond_cutoff).float()
        e_bond = (((d_ll - 1.5) ** 2) * mask).sum() / mask.sum().clamp(min=1.0)

    e_contact = x.new_tensor(0.0)
    if lambda_contact > 0 and prot_elem is not None and lig_probs is not None:
        e_hyd = x.new_tensor(0.0)
        maskC = (prot_elem == 1)
        if maskC.any():
            dC = torch.cdist(x, p[maskC])
            mC = _softmin(dC)
            gC = torch.exp(-((mC - 4.0) ** 2) / (2.0 * 0.5 ** 2))
            e_hyd = -(lig_probs[:, 1] * gC).mean()
        e_hb = x.new_tensor(0.0)
        maskNO = (prot_elem == 2) | (prot_elem == 3)
        if maskNO.any():
            dNO = torch.cdist(x, p[maskNO])
            mNO = _softmin(dNO)
            gNO = torch.exp(-((mNO - 3.2) ** 2) / (2.0 * 0.5 ** 2))
            e_hb = -((lig_probs[:, 2] + lig_probs[:, 3]) * gNO).mean()
        e_contact = e_hyd + e_hb

    return (lambdas["ll"] * e_ll + lambdas["pl"] * e_pl +
            lambdas["shell"] * e_shell + lambdas["center"] * e_center +
            lambda_bond * e_bond + lambda_contact * e_contact)


def _schedule_weight(progress, schedule, window):
    if schedule == "uniform":
        return 1.0
    if schedule == "equal_budget":
        # same integrated nominal strength as a 50-80% window (30/100 steps)
        return max(window[1] - window[0], 0.0)
    if schedule == "window":
        return 1.0 if window[0] <= progress <= window[1] else 0.0
    if schedule == "once":
        return 1.0 if abs(progress - window[0]) <= 0.006 else 0.0
    return 1.0


def _flatten_cos(a, b, eps=1e-8):
    a = a.reshape(-1)
    b = b.reshape(-1)
    return float((a * b).sum() / (a.norm() * b.norm() + eps))


def conflict_safe_project(corr, u, eps=1e-8):
    """Remove the component of corr that opposes u; guarantees corr·u >= 0."""
    dot = (corr * u).sum()
    if dot < 0:
        return corr - (dot / (u.square().sum() + eps)) * u
    return corr


def equal_norm(corr, target_norm, eps=1e-8):
    return corr * (target_norm / (corr.norm() + eps))


def rigid_project(corr, x, eps=1e-8):
    """Project a per-atom correction onto the 6 rigid-body modes (3 translation + 3 rotation).

    The returned correction moves/rotates the molecule without changing internal
    distances to first order, which protects bond geometry during guidance.
    """
    n = x.shape[0]
    if n < 2:
        return corr
    c = x.mean(dim=0, keepdim=True)
    r = x - c
    ex = torch.tensor([1.0, 0.0, 0.0], device=x.device, dtype=x.dtype)
    ey = torch.tensor([0.0, 1.0, 0.0], device=x.device, dtype=x.dtype)
    ez = torch.tensor([0.0, 0.0, 1.0], device=x.device, dtype=x.dtype)
    cols = [ex.expand(n, 3), ey.expand(n, 3), ez.expand(n, 3),
            torch.cross(ex.expand(n, 3), r, dim=-1),
            torch.cross(ey.expand(n, 3), r, dim=-1),
            torch.cross(ez.expand(n, 3), r, dim=-1)]
    B = torch.stack(cols, dim=-1).reshape(-1, 6)
    a = torch.linalg.pinv(B) @ corr.reshape(-1)
    return (B @ a).reshape(n, 3)


def apply_guidance_v2(ligand_pos, pos_next, eps_pos, at, protein_pos,
                      ligand_batch, protein_batch, atom_type,
                      learned_delta, progress, step_index, guidance_scale,
                      guidance_projection="none", schedule="uniform",
                      window=(0.5, 0.8), norm_clip=3.0, step_norm=0.0, rigid=False, bond_weight=0.0,
                      contact_weight=0.0, protein_atom_type=None,
                      trust_alpha=0.0, model_step_norm=None,
                      pocket_center=None, window_place=(0.65,0.80), window_repair=(0.80,0.95),
                      placement_weight=1.0, placement_rigid=True, center_r0=2.0,
                      lambdas=None, tau=0.2, eps=1e-8):
    """Return (corrected_pos_next, diag_or_None)."""
    if lambdas is None:
        lambdas = {"ll": 2.0, "pl": 4.0, "shell": 0.4, "center": 0.5}
    if guidance_scale is None or guidance_scale <= 0:
        return pos_next, None

    if schedule == 'two_stage':
        from utils.tdgm_two_stage import apply_two_stage_guidance
        return apply_two_stage_guidance(
            ligand_pos=ligand_pos, pos_next=pos_next, eps_pos=eps_pos, at=at,
            protein_pos=protein_pos, ligand_batch=ligand_batch, protein_batch=protein_batch,
            atom_type=atom_type, learned_delta=learned_delta, progress=progress,
            step_index=step_index, guidance_scale=guidance_scale,
            guidance_projection=guidance_projection,
            window_place=window_place, window_repair=window_repair,
            norm_clip=norm_clip, step_norm=step_norm, bond_weight=bond_weight,
            protein_atom_type=protein_atom_type, pocket_center=pocket_center,
            placement_weight=placement_weight, contact_weight=contact_weight, center_r0=center_r0, rigid=placement_rigid, lambdas=lambdas, eps=eps)

    w = _schedule_weight(progress, schedule, window)
    if w <= 0:
        return pos_next, None

    abar = at.reshape(-1)[0] if torch.is_tensor(at) else at
    abar = torch.as_tensor(abar, device=ligand_pos.device, dtype=ligand_pos.dtype)
    x0 = (ligand_pos - torch.sqrt(1.0 - abar) * eps_pos) / torch.sqrt(abar)
    x0 = x0.detach().clone().requires_grad_(True)
    p = protein_pos.detach()
    r_lig = _radii_from_types(atom_type.detach())
    lig_probs = torch.softmax(atom_type[:, :8].detach().float(), dim=-1)
    prot_elem = protein_atom_type.detach().argmax(-1) if protein_atom_type is not None else None

    num_graphs = int(ligand_batch.max().item()) + 1
    total = x0.new_tensor(0.0)
    used = 0
    for g in range(num_graphs):
        lm = ligand_batch == g
        pm = protein_batch == g
        if lm.sum() == 0 or pm.sum() == 0:
            continue
        late = max(0.0, min(1.0, (progress - 0.5) / 0.5))
        total = total + compute_energy_v2(x0[lm], p[pm], r_lig[lm], PROT_RADIUS, lambdas,
                                          lambda_bond=bond_weight * late,
                                          prot_elem=prot_elem[pm] if prot_elem is not None else None,
                                          lig_probs=lig_probs[lm],
                                          lambda_contact=contact_weight * late)
        used += 1
    if used == 0:
        return pos_next, None
    total = total / used

    grad = torch.autograd.grad(total, x0, retain_graph=False)[0]
    grad = torch.nan_to_num(grad, nan=0.0, posinf=0.0, neginf=0.0)
    raw = -grad
    eff_step = step_norm
    if trust_alpha > 0 and model_step_norm is not None and float(model_step_norm) > 0:
        eff_step = trust_alpha * float(model_step_norm)
    if eff_step is not None and eff_step > 0:
        raw = raw * (eff_step / (float(raw.norm()) + eps))
    raw = guidance_scale * w * raw
    raw_norm = float(raw.norm())

    u = learned_delta.detach()
    corr = raw.clone()

    mode = guidance_projection
    if mode in ("conflict_safe", "conflict_safe_equal_norm"):
        for g in range(num_graphs):
            lm = ligand_batch == g
            if lm.sum() == 0:
                continue
            corr[lm] = conflict_safe_project(corr[lm], u[lm], eps=eps)
    elif mode in ("pocket", "pocket_equal_norm"):
        for g in range(num_graphs):
            lm = ligand_batch == g
            pm = protein_batch == g
            if lm.sum() == 0 or pm.sum() == 0:
                continue
            d = get_projection_direction_nn(x0[lm].unsqueeze(0), p[pm].unsqueeze(0))[0]
            cg = corr[lm]
            corr[lm] = (cg * d).sum(dim=-1, keepdim=True) * d

    if rigid:
        for g in range(num_graphs):
            lm = ligand_batch == g
            if lm.sum() == 0:
                continue
            corr[lm] = rigid_project(corr[lm], x0[lm], eps=eps)

    if mode.endswith("equal_norm"):
        corr = equal_norm(corr, raw_norm, eps=eps)

    if norm_clip is not None and norm_clip > 0:
        cn = float(corr.norm())
        if cn > norm_clip:
            corr = corr * (norm_clip / cn)

    if not torch.isfinite(corr).all():
        return pos_next, None

    with torch.no_grad():
        _probs = torch.softmax(atom_type[:, :8].detach().float(), dim=-1)
        _ent = float(-(_probs * torch.log(_probs + 1e-8)).sum(-1).mean())
        _top2 = torch.topk(_probs, 2, dim=-1).values
        _margin = float((_top2[:, 0] - _top2[:, 1]).mean())
        _argmax = [int(x) for x in torch.argmax(_probs, dim=-1).tolist()]
        _dm = torch.cdist(x0.detach(), p.detach())
        _minpl = float(_dm.min())
        _clash = float((_dm.min(dim=1).values < 2.5).float().mean())
    diag = {
        "step": int(step_index),
        "progress": float(progress),
        "raw_cos": _flatten_cos(raw, u),
        "safe_cos": _flatten_cos(corr, u),
        "conflict": bool((raw * u).sum() < 0),
        "raw_norm": raw_norm,
        "safe_norm": float(corr.norm()),
        "scale": float(guidance_scale),
        "weight": float(w),
        "energy": float(total.detach()),
        "atom_entropy": _ent,
        "margin": _margin,
        "argmax": _argmax,
        "minpl": _minpl,
        "clash25": _clash,
    }
    DIAG.append(diag)
    return pos_next + corr.detach(), diag
