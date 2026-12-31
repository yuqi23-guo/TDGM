import math
import torch
from utils.tdgm_guidance_v2 import (_softmin, conflict_safe_project,
    compute_energy_v2, _radii_from_types, DIAG, _flatten_cos)

def center_hinge(x, pocket_center, r0=2.0):
    lc = x.mean(dim=0)
    d = torch.norm(lc - pocket_center)
    return torch.relu(d - r0) ** 2

def contact_proxy_energy(x, p, r_lig, r_prot, prot_elem=None, lig_probs=None,
                         sig_carbon=0.5, sig_polar=0.4, gate_slope=10.0):
    d_pl = torch.cdist(x, p)
    m = _softmin(d_pl)
    rp = r_prot.mean() if torch.is_tensor(r_prot) and r_prot.dim() >= 1 else r_prot
    s = m - (r_lig + rp)
    gate = torch.sigmoid(gate_slope * (s + 0.2))
    e_c = x.new_tensor(0.0); e_p = x.new_tensor(0.0)
    if prot_elem is not None and lig_probs is not None:
        maskC = (prot_elem == 1)
        if maskC.any():
            mC = _softmin(torch.cdist(x, p[maskC]))
            gC = torch.exp(-((mC - 3.9) ** 2) / (2 * sig_carbon ** 2))
            e_c = -(lig_probs[:, 1] * gC * gate).mean()
        maskNO = (prot_elem == 2) | (prot_elem == 3)
        if maskNO.any():
            mNO = _softmin(torch.cdist(x, p[maskNO]))
            gNO = torch.exp(-((mNO - 3.0) ** 2) / (2 * sig_polar ** 2))
            e_p = -((lig_probs[:, 2] + lig_probs[:, 3]) * gNO * gate).mean()
    return e_c, e_p

def two_stage_weights(p, place=(0.65, 0.80), repair=(0.80, 0.95), crossfade=0.02):
    if repair[1] <= repair[0]:
        return (1.0, 0.0) if place[0] <= p <= place[1] else (0.0, 0.0)
    if p < place[0] or p > repair[1]:
        return 0.0, 0.0
    boundary = 0.5 * (place[1] + repair[0])
    lo, hi = boundary - crossfade, boundary + crossfade
    if p <= lo: return 1.0, 0.0
    if p >= hi: return 0.0, 1.0
    z = (p - lo) / (hi - lo)
    wr = 0.5 * (1.0 - math.cos(math.pi * z))
    return 1.0 - wr, wr

def _basis(x):
    n = x.shape[0]
    c = x.mean(dim=0, keepdim=True)
    r = x - c
    ex = torch.tensor([1.0,0.0,0.0], device=x.device, dtype=x.dtype)
    ey = torch.tensor([0.0,1.0,0.0], device=x.device, dtype=x.dtype)
    ez = torch.tensor([0.0,0.0,1.0], device=x.device, dtype=x.dtype)
    cols = [ex.expand(n,3), ey.expand(n,3), ez.expand(n,3),
            torch.cross(ex.expand(n,3), r, dim=-1),
            torch.cross(ey.expand(n,3), r, dim=-1),
            torch.cross(ez.expand(n,3), r, dim=-1)]
    return torch.stack(cols, dim=-1).reshape(-1,6), c, r

def _rodrigues(om):
    th = om.norm()
    if float(th) < 1e-12: return torch.eye(3, device=om.device, dtype=om.dtype)
    k = om / th
    K = torch.tensor([[0.,-k[2],k[1]],[k[2],0.,-k[0]],[-k[1],k[0],0.]], device=om.device, dtype=om.dtype)
    return torch.eye(3, device=om.device, dtype=om.dtype) + math.sin(float(th))*K + (1-math.cos(float(th)))*(K@K)

def _apply_twist(x, t, om, s):
    c = x.mean(dim=0, keepdim=True)
    R = _rodrigues(s * om)
    return (x - c) @ R.transpose(0,1) + c + s * t

def _rigidize(corr, x, eps=1e-8):
    y = x + corr
    c = x.mean(dim=0, keepdim=True)
    yc = y - y.mean(dim=0, keepdim=True)
    H = (x - c).transpose(0,1) @ yc
    U, S, Vh = torch.linalg.svd(H)
    R = Vh.transpose(0,1) @ U.transpose(0,1)
    if torch.det(R) < 0:
        Vh = Vh.clone(); Vh[-1] = -Vh[-1]
        R = Vh.transpose(0,1) @ U.transpose(0,1)
    new = (x - c) @ R.transpose(0,1) + y.mean(dim=0, keepdim=True)
    return new - x

def rigid_twist_project(g, x, u=None, target_norm=None, eps=1e-8):
    dt = x.dtype
    xd = x.double(); gd = g.double(); ud = u.double() if u is not None else None
    B, c, r = _basis(xd)
    a = torch.linalg.pinv(B) @ gd.reshape(-1)
    if ud is not None:
        au = torch.linalg.pinv(B) @ ud.reshape(-1)
        if float((a*au).sum()) < 0:
            a = a - ((a*au).sum()/(au.square().sum()+eps))*au
    t, om = a[:3], a[3:]
    omn = float(om.norm())
    if omn > math.pi:
        om = om * (math.pi / omn)
    def corr(s):
        return _apply_twist(xd, t, om, s) - xd
    if target_norm is None or target_norm <= 0:
        out = corr(1.0)
    else:
        hi = 1.0
        smax = math.pi / (float(om.norm()) + eps)
        for _ in range(40):
            if float(corr(hi).norm()) >= target_norm or hi >= smax: break
            hi = min(hi * 2.0, smax)
        lo = 0.0
        for _ in range(60):
            mid = 0.5*(lo+hi)
            if float(corr(mid).norm()) < target_norm: lo = mid
            else: hi = mid
        out = corr(0.5*(lo+hi))
        if float(out.norm()) < target_norm:
            d = gd.reshape(-1); d = d / (d.norm() + eps)
            out = out + (target_norm - float(out.norm())) * d.reshape_as(out)
    out = _rigidize(out, xd)
    if ud is not None and float((out*ud).sum()) < 0:
        out = torch.zeros_like(out)
    return out.to(dt)

def norm_scale(corr, target_norm, eps=1e-8):
    return corr * (target_norm / (corr.norm()+eps))

def placement_correction(x, p, pocket_center, r_lig, r_prot, prot_elem, lig_probs,
                         u, target_norm, r0=2.0, w_center=1.0, w_contact=1.0,
                         rigid=True, eps=1e-8):
    xg = x.detach().clone().requires_grad_(True)
    ec = center_hinge(xg, pocket_center, r0)
    gc = torch.autograd.grad(ec, xg, retain_graph=True)[0] if w_center > 0 else torch.zeros_like(x)
    xh = x.detach().clone().requires_grad_(True)
    ehc, ehp = contact_proxy_energy(xh, p, r_lig, r_prot, prot_elem, lig_probs)
    gh = torch.autograd.grad(ehc + ehp, xh)[0] if w_contact > 0 else torch.zeros_like(x)
    gc = torch.nan_to_num(gc, nan=0., posinf=0., neginf=0.)
    gh = torch.nan_to_num(gh, nan=0., posinf=0., neginf=0.)
    nc, nh = float(gc.norm()), float(gh.norm())
    g = torch.zeros_like(x)
    if w_center > 0 and nc > 0: g = g + w_center * gc / (nc + eps)
    if w_contact > 0 and nh > 0: g = g + w_contact * gh / (nh + eps)
    if rigid:
        corr = rigid_twist_project(g, x, u=u, target_norm=target_norm, eps=eps)
    else:
        corr = norm_scale(conflict_safe_project(g, u, eps=eps), target_norm, eps=eps)
    return corr, dict(center_raw_norm=nc, contact_raw_norm=nh)

def apply_two_stage_guidance(ligand_pos, pos_next, eps_pos, at, protein_pos,
                             ligand_batch, protein_batch, atom_type, learned_delta,
                             progress, step_index, guidance_scale,
                             guidance_projection="conflict_safe",
                             window_place=(0.65,0.80), window_repair=(0.80,0.95),
                             norm_clip=3.0, step_norm=0.05, bond_weight=0.0,
                             protein_atom_type=None, pocket_center=None,
                             placement_weight=1.0, contact_weight=1.0,
                             center_r0=2.0, rigid=True,
                             lambdas=None, eps=1e-8):
    if guidance_scale is None or guidance_scale <= 0 or pocket_center is None:
        return pos_next, None
    wp, wr = two_stage_weights(progress, window_place, window_repair)
    if wp <= 0 and wr <= 0:
        return pos_next, None
    if lambdas is None:
        lambdas = {"ll": 2.0, "pl": 4.0, "shell": 0.4, "center": 0.0}
    abar = at.reshape(-1)[0] if torch.is_tensor(at) else at
    abar = torch.as_tensor(abar, device=ligand_pos.device, dtype=ligand_pos.dtype)
    x0 = ((ligand_pos - torch.sqrt(1.0-abar)*eps_pos)/torch.sqrt(abar)).detach().clone()
    p = protein_pos.detach()
    if not torch.is_tensor(pocket_center):
        pocket_center = torch.tensor(pocket_center, device=x0.device, dtype=x0.dtype)
    else:
        pocket_center = pocket_center.to(x0.device, x0.dtype)
    r_lig = _radii_from_types(atom_type.detach())
    lig_probs = torch.softmax(atom_type[:, :8].detach().float(), dim=-1)
    prot_elem = protein_atom_type.detach().argmax(-1) if protein_atom_type is not None else None
    u = learned_delta.detach()
    num_graphs = int(ligand_batch.max().item()) + 1
    corr = torch.zeros_like(x0)
    diag_norms = []
    for g in range(num_graphs):
        lm = ligand_batch == g; pm = protein_batch == g
        if lm.sum() == 0 or pm.sum() == 0: continue
        budget = float(step_norm) * float(guidance_scale)
        c = torch.zeros_like(x0[lm]); dn = {}
        if wp > 0:
            pc, dn = placement_correction(
                x0[lm], p[pm], pocket_center, r_lig[lm],
                torch.ones(pm.sum(), device=x0.device)*0.8,
                prot_elem[pm] if prot_elem is not None else None, lig_probs[lm],
                u[lm], budget, r0=center_r0, w_center=placement_weight,
                w_contact=contact_weight, rigid=rigid, eps=eps)
            c = c + wp * pc
        if wr > 0:
            xg = x0[lm].detach().clone().requires_grad_(True)
            e = compute_energy_v2(xg, p[pm], r_lig[lm], 0.8, lambdas,
                                  lambda_bond=bond_weight, prot_elem=None,
                                  lig_probs=None, lambda_contact=0.0)
            gr = -torch.autograd.grad(e, xg)[0]
            gr = torch.nan_to_num(gr, nan=0., posinf=0., neginf=0.)
            gr = conflict_safe_project(gr, u[lm], eps=eps)
            gr = norm_scale(gr, budget, eps=eps)
            c = c + wr * gr
        corr[lm] = c
        dn['combined_norm'] = float(c.norm())
        dn['w_place'] = float(wp); dn['w_repair'] = float(wr)
        diag_norms.append(dn)
    if norm_clip is not None and norm_clip > 0:
        cn = float(corr.norm())
        if cn > norm_clip: corr = corr * (norm_clip/cn)
    if not torch.isfinite(corr).all(): return pos_next, None
    with torch.no_grad():
        dm = torch.cdist(x0, p)
        d0 = diag_norms[0] if diag_norms else {}
        diag = {
            "step": int(step_index), "progress": float(progress),
            "raw_cos": 0.0, "safe_cos": _flatten_cos(corr, u),
            "conflict": False, "raw_norm": float(d0.get('combined_norm', corr.norm())),
            "safe_norm": float(corr.norm()), "scale": float(guidance_scale),
            "weight": 1.0, "energy": 0.0, "atom_entropy": 0.0, "margin": 0.0,
            "argmax": [], "minpl": float(dm.min()),
            "clash25": float((dm.min(dim=1).values<2.5).float().mean()),
            "stage": "place" if wp >= wr else "repair",
            "w_place": float(wp), "w_repair": float(wr),
            "center_raw_norm": float(d0.get('center_raw_norm',0.0)),
            "contact_raw_norm": float(d0.get('contact_raw_norm',0.0)),
            "combined_norm": float(d0.get('combined_norm',0.0)),
        }
    DIAG.append(diag)
    return pos_next + corr.detach(), diag