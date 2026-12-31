import torch
import torch.nn.functional as F

# -------------------------- 各能量项实现 --------------------------
def compute_E_bond(x, bonds, d0=1.5):
    """键长约束能量（harmonic谐振势能）"""
    i_atoms, j_atoms = bonds[:, 0], bonds[:, 1]
    x_i = x[:, i_atoms, :]
    x_j = x[:, j_atoms, :]
    d_ij = torch.norm(x_i - x_j, dim=-1)
    E_bond = torch.sum((d_ij - d0) ** 2, dim=-1)
    return E_bond

def compute_E_clash(x, r_min=1.2):
    """原子碰撞惩罚能量（范德华排斥）"""
    B, N, _ = x.shape
    dist_matrix = torch.cdist(x, x)
    mask = torch.triu(torch.ones(N, N, device=x.device), diagonal=1)
    dist_matrix = dist_matrix * mask
    clash_term = torch.maximum(r_min - dist_matrix, torch.zeros_like(dist_matrix)) ** 2
    E_clash = torch.sum(clash_term, dim=(-1, -2))
    return E_clash

def compute_E_pocket(x, P):
    """配体-蛋白口袋结合能（高斯核吸引项）"""
    if P.dim() == 2:
        P = P.unsqueeze(0).expand(x.shape[0], -1, -1)
    dist_matrix = torch.cdist(x, P)
    kernel_term = torch.exp(-dist_matrix ** 2)
    E_pocket = -torch.sum(kernel_term, dim=(-1, -2))
    return E_pocket

def compute_E_center(x, P):
    """质心约束能量"""
    if P.dim() == 2:
        P = P.unsqueeze(0).expand(x.shape[0], -1, -1)
    x_mean = torch.mean(x, dim=1)
    P_mean = torch.mean(P, dim=1)
    E_center = torch.sum((x_mean - P_mean) ** 2, dim=-1)
    return E_center

# -------------------------- 总能量函数 --------------------------
def compute_total_energy_projected(x, P, bonds,
                                   lambda1=1.0, lambda2=1.0, lambda3=1.0, lambda4=1.0,
                                   d0=1.5, r_min=1.2,
                                   grad_mode="normal",
                                   grad_direction=None):
    """
    计算总能量并返回投影梯度。

    参数:
    - x: [batch, n_atoms, 3] 配体坐标
    - P: [batch, n_protein_atoms, 3] 蛋白口袋坐标
    - bonds: 键索引矩阵
    - lambda1~4: 各能量项权重
    - grad_mode: "normal" 或 "projected"
    - grad_direction: [batch, n_atoms, 3] 投影方向单位向量

    返回:
    - total_E: 标量总能量
    - grad_projected: 投影梯度（如果 grad_mode=="projected"）
    """

    # 计算各项能量
    e_bond = compute_E_bond(x, bonds, d0)
    e_clash = compute_E_clash(x, r_min)
    e_pocket = compute_E_pocket(x, P)
    e_center = compute_E_center(x, P)
    total_E = lambda1*e_bond + lambda2*e_clash + lambda3*e_pocket + lambda4*e_center

    # 普通模式直接返回
    if grad_mode == "normal" or grad_direction is None:
        return total_E

    # 投影梯度模式
    elif grad_mode == "projected":
        # 计算原始梯度
        grad_total = torch.autograd.grad(total_E, x, create_graph=True)[0]  # [batch, n_atoms, 3]

        # 归一化投影方向
        direction_unit = grad_direction / (torch.norm(grad_direction, dim=-1, keepdim=True) + 1e-8)

        # 计算每个原子梯度在投影方向上的分量
        grad_projected = torch.sum(grad_total * direction_unit, dim=-1, keepdim=True) * direction_unit

        return total_E, grad_projected
# -------------------------- 梯度方向设计 --------------------------
def get_projection_direction_nn(ligand_pos, protein_pos):
    """
    每个原子指向最近的蛋白原子
    """
    batch, n_atoms, _ = ligand_pos.shape
    grad_direction = torch.zeros_like(ligand_pos)

    for b in range(batch):
        dist_matrix = torch.cdist(ligand_pos[b], protein_pos[b])  # [n_atoms, n_protein_atoms]
        nn_idx = torch.argmin(dist_matrix, dim=1)
        nn_protein = protein_pos[b][nn_idx]
        direction = nn_protein - ligand_pos[b]
        direction_unit = direction / (torch.norm(direction, dim=-1, keepdim=True) + 1e-8)
        grad_direction[b] = direction_unit

    return grad_direction

def get_projection_direction_vina_like(ligand_pos, protein_pos,
                                       contact_min=2.0, contact_max=4.5,
                                       contact_mid=None, sigma=0.75,
                                       clash_cutoff=1.8, eps=1e-8):
    """
    Build a docking-oriented projection direction from simplified Vina-like
    pair interactions. The returned direction has shape [B, N_ligand, 3].

    Compared with nearest-neighbor projection, this uses all pocket atoms in a
    soft contact shell. Attractive contact directions are weighted by a Gaussian
    distance kernel and a smooth contact gate; too-close protein atoms contribute
    a repulsive component. It is a direction field, not a Vina score replacement.
    """
    if ligand_pos.dim() != 3 or protein_pos.dim() != 3:
        raise ValueError("ligand_pos and protein_pos must have shape [B, N, 3]")
    if contact_mid is None:
        contact_mid = 0.5 * (contact_min + contact_max)

    diff = protein_pos[:, None, :, :] - ligand_pos[:, :, None, :]  # ligand -> protein
    dist = torch.norm(diff, dim=-1).clamp(min=eps)
    unit = diff / dist.unsqueeze(-1)

    # Smooth shell for favorable protein-ligand contacts.
    contact_gate = torch.sigmoid((contact_max - dist) / 0.35) * torch.sigmoid((dist - contact_min) / 0.35)
    distance_kernel = torch.exp(-((dist - contact_mid) ** 2) / (2.0 * sigma ** 2))
    attractive_weight = contact_gate * distance_kernel

    # Vina-like short-range repulsion: atoms that are too close push away from protein.
    repulsive_weight = torch.relu(clash_cutoff - dist) / max(clash_cutoff, eps)

    pair_weight = attractive_weight - repulsive_weight
    direction = torch.sum(pair_weight.unsqueeze(-1) * unit, dim=2)

    # Fallback to nearest-neighbor direction when the weighted interaction field cancels out.
    direction_norm = torch.norm(direction, dim=-1, keepdim=True)
    nn_direction = get_projection_direction_nn(ligand_pos, protein_pos)
    direction = torch.where(direction_norm > eps, direction / (direction_norm + eps), nn_direction)
    return direction

# -------------------------- 时序权重λ_t调度函数 --------------------------

def get_projection_direction_interaction_field(ligand_pos, protein_pos,
                                               contact_min=2.0, contact_max=4.5,
                                               contact_mid=None, sigma=0.75,
                                               clash_cutoff=1.8, eps=1e-8):
    """Alias for the soft pocket interaction-field direction.

    The older name ``get_projection_direction_vina_like`` is kept for backward
    compatibility, but the implemented information is a distance/contact field,
    not the full AutoDock Vina scoring function.
    """
    return get_projection_direction_vina_like(
        ligand_pos, protein_pos,
        contact_min=contact_min,
        contact_max=contact_max,
        contact_mid=contact_mid,
        sigma=sigma,
        clash_cutoff=clash_cutoff,
        eps=eps,
    )


def _element_mask(feature, indices):
    if feature is None or feature.size(-1) == 0 or len(indices) == 0:
        shape = feature.shape[:-1] if feature is not None else (1, 0)
        device = feature.device if feature is not None else torch.device('cpu')
        return torch.zeros(shape, device=device)
    valid = [idx for idx in indices if idx < feature.size(-1)]
    if not valid:
        return feature.new_zeros(feature.shape[:-1])
    return feature[..., valid].sum(dim=-1).clamp(max=1.0)


def _protein_element_indices(feature_dim):
    # Protein element encodings used by utils/transforms.py are either:
    # [H, C, N, O, S, Se] or the pocket/full order
    # [H, C, N, O, F, P, S, Cl, Se, unknown].
    if feature_dim >= 10:
        return {
            'hydrophobic': [1, 4, 6, 7, 8],
            'hbond': [2, 3],
        }
    return {
        'hydrophobic': [1, 4, 5],
        'hbond': [2, 3],
    }


def get_projection_direction_docking_score(ligand_pos, protein_pos,
                                           ligand_atom_type=None,
                                           protein_atom_type=None,
                                           cutoff=8.0,
                                           gauss1_width=0.5,
                                           gauss2_center=3.0,
                                           gauss2_width=2.0,
                                           repulsion_cutoff=1.8,
                                           contact_min=2.0,
                                           contact_max=4.5,
                                           hbond_min=2.5,
                                           hbond_max=3.5,
                                           gate_tau=0.35,
                                           eps=1e-8):
    """Differentiable docking-score-inspired projection direction.

    This approximates the directional information of Vina-style pair terms
    using only data available during PMDM sampling: ligand/protein coordinates
    and element one-hot features. It does not include exact XS atom typing,
    partial charges, torsional entropy, explicit hydrogen geometry, or external
    docking search.
    """
    if ligand_pos.dim() != 3 or protein_pos.dim() != 3:
        raise ValueError("ligand_pos and protein_pos must have shape [B, N, 3]")

    x = ligand_pos.detach().clone().requires_grad_(True)
    p = protein_pos.detach()
    dist = torch.cdist(x, p, p=2).clamp(min=eps)
    cutoff_gate = torch.sigmoid((cutoff - dist) / gate_tau)

    gauss1 = -torch.exp(-((dist - 0.0) ** 2) / (2.0 * gauss1_width ** 2))
    gauss2 = -torch.exp(-((dist - gauss2_center) ** 2) / (2.0 * gauss2_width ** 2))
    repulsion = torch.relu(repulsion_cutoff - dist) ** 2

    hydrophobic_mask = 0.0
    hbond_mask = 0.0
    if ligand_atom_type is not None and protein_atom_type is not None:
        # Ligand order from utils/transforms.py: [H, C, N, O, F, P, S, Cl].
        lig_hyd = _element_mask(ligand_atom_type, [1, 4, 6, 7])
        lig_hbond = _element_mask(ligand_atom_type, [2, 3])
        prot_idx = _protein_element_indices(protein_atom_type.size(-1))
        prot_hyd = _element_mask(protein_atom_type, prot_idx['hydrophobic'])
        prot_hbond = _element_mask(protein_atom_type, prot_idx['hbond'])
        hydrophobic_mask = lig_hyd[:, :, None] * prot_hyd[:, None, :]
        hbond_mask = lig_hbond[:, :, None] * prot_hbond[:, None, :]

    contact_shell = torch.sigmoid((contact_max - dist) / gate_tau) * torch.sigmoid((dist - contact_min) / gate_tau)
    hbond_shell = torch.sigmoid((hbond_max - dist) / gate_tau) * torch.sigmoid((dist - hbond_min) / gate_tau)
    hydrophobic = -hydrophobic_mask * contact_shell
    hbond = -hbond_mask * hbond_shell

    pair_energy = cutoff_gate * (gauss1 + gauss2 + repulsion + hydrophobic + hbond)
    energy = pair_energy.mean()
    grad = torch.autograd.grad(energy, x, retain_graph=False, create_graph=False)[0]
    direction = -torch.nan_to_num(grad, nan=0.0, posinf=0.0, neginf=0.0)

    direction_norm = torch.norm(direction, dim=-1, keepdim=True)
    fallback = get_projection_direction_interaction_field(
        ligand_pos, protein_pos,
        contact_min=contact_min,
        contact_max=contact_max,
        clash_cutoff=repulsion_cutoff,
        eps=eps,
    )
    direction = torch.where(direction_norm > eps, direction / (direction_norm + eps), fallback)
    return direction


# -------------------------- 时序权重λ_t调度函数 --------------------------
def get_lambda_t(t, total_steps, lambda_max=0.1, schedule='linear'):
    t_norm = t / total_steps
    if schedule == 'linear':
        lam = lambda_max * (1 - t_norm)
    elif schedule == 'cosine':
        lam = lambda_max * torch.cos(t_norm * torch.pi / 2) ** 2
    elif schedule == 'constant':
        lam = lambda_max
    else:
        raise NotImplementedError(f"不支持的调度方式: {schedule}")
    return lam