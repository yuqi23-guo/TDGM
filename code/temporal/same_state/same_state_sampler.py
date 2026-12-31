import copy
import random
import numpy as np
import torch


def capture_rng():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all(),
    }


def restore_rng(s):
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"])
    torch.cuda.set_rng_state_all(s["cuda"])


def clone_tensor_tree(x):
    if torch.is_tensor(x):
        return x.detach().clone()
    if isinstance(x, dict):
        return {k: clone_tensor_tree(v) for k, v in x.items()}
    if isinstance(x, list):
        return [clone_tensor_tree(v) for v in x]
    if isinstance(x, tuple):
        return tuple(clone_tensor_tree(v) for v in x)
    return copy.deepcopy(x)


class SameStateSampler:
    """Exact generalized PMDM update with resumable, paired causal branches.

    This is an experiment-only harness. It does not modify the model class.
    """

    def __init__(self, model, mdm_module, kwargs, stages=(10, 30, 50, 70, 90),
                 intervention_steps=4, raw_scale=0.01, clash_cutoff=1.8):
        self.model = model
        self.m = mdm_module
        self.kw = kwargs
        self.stages = tuple(int(x) for x in stages)
        self.intervention_steps = int(intervention_steps)
        self.raw_scale = float(raw_scale)
        self.clash_cutoff = float(clash_cutoff)
        self.n_steps = int(kwargs.get("n_steps", 100))
        if kwargs.get("sampling_type", "ddpm_noisy") != "generalized":
            raise ValueError("SameStateSampler currently supports generalized sampling only")
        if self.n_steps != 100:
            raise ValueError("Protocol is frozen at n_steps=100")

        skip = model.num_timesteps // self.n_steps
        seq = list(range(0, model.num_timesteps, skip))
        seq_next = [-1] + seq[:-1]
        self.pairs = list(zip(reversed(seq), reversed(seq_next)))
        if len(self.pairs) != self.n_steps:
            raise RuntimeError("unexpected number of diffusion updates")

        self.sigmas = (1.0 - model.alphas).sqrt() / model.alphas.sqrt()
        self.betas = model.betas
        self.target_step_norm = self.raw_scale * float(kwargs["ligand_pos_init"].shape[0]) ** 0.5

    def compute_alpha(self, t):
        beta = torch.cat([torch.zeros(1, device=self.betas.device), self.betas], dim=0)
        return (1 - beta).cumprod(dim=0).index_select(0, t + 1)

    def energy(self, ligand_pos, protein_pos):
        d = torch.cdist(ligand_pos, protein_pos, p=2)
        clash = torch.relu(self.clash_cutoff - d)
        return (clash ** 2).mean(), d

    def state_metrics(self, state, ref_pair=None):
        e, d = self.energy(state["ligand_pos"], state["protein_pos"])
        mind = d.min(dim=1).values
        out = {
            "energy": float(e),
            "clash_atom_fraction": float((mind < self.clash_cutoff).float().mean()),
            "min_distance": float(mind.min()),
        }
        if ref_pair is not None:
            cur = torch.cdist(state["ligand_pos"], state["ligand_pos"])
            mask = torch.triu(torch.ones_like(cur, dtype=torch.bool), diagonal=1)
            if bool(mask.any()):
                diff = cur[mask] - ref_pair[mask]
                out["internal_pair_rmsd_from_snapshot"] = float(diff.square().mean().sqrt())
                out["internal_pair_max_from_snapshot"] = float(diff.abs().max())
            else:
                out["internal_pair_rmsd_from_snapshot"] = 0.0
                out["internal_pair_max_from_snapshot"] = 0.0
        return out

    def initial_state(self):
        kw = self.kw
        protein_com = self.m.scatter_mean(kw["protein_pos"], kw["protein_batch"], dim=0)
        ligand_pos, protein_pos = self.m.center_pos_pl(
            kw["ligand_pos_init"] + protein_com[kw["ligand_batch"]],
            kw["protein_pos"], kw["ligand_batch"], kw["protein_batch"]
        )
        # Preserve the original sampler's unused VAE-noise RNG consumption.
        torch.zeros_like(kw["ligand_atom_type"]).uniform_(-1, +1)
        protein_ctx = self.model.protein_encoder(
            node_attr=kw["protein_atom_feature_full"],
            pos=protein_pos,
            batch=kw["protein_batch"],
        )
        num_node_ctx = None
        if getattr(self.model, "atom_num_emb", False):
            nonlinearity = torch.nn.ReLU()
            nemb = self.m.get_num_embedding(kw["ligand_num_node"], self.model.config.hidden_dim)
            nemb = self.model.nemb.dense[0](nemb)
            nemb = nonlinearity(nemb)
            nemb = self.model.nemb.dense[1](nemb)
            nemb = self.model.nemb_proj(nonlinearity(nemb))
            num_node_ctx = nemb.index_select(0, kw["ligand_batch"])
        return {
            "ligand_pos": ligand_pos,
            "protein_pos": protein_pos,
            "ligand_atom_type": kw["ligand_atom_type"].clone(),
            "protein_ctx": protein_ctx,
            "num_node_ctx": num_node_ctx,
            "original_protein_com": protein_com,
            "k": 0,
        }

    def correction(self, proposal, protein_pos, mode):
        with torch.enable_grad():
            y = proposal.detach().clone().requires_grad_(True)
            before, _ = self.energy(y, protein_pos.detach())
            grad = torch.autograd.grad(before, y, retain_graph=False, create_graph=False)[0]
            grad = torch.nan_to_num(grad, nan=0.0, posinf=0.0, neginf=0.0)
            grad_norm = grad.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            raw = -self.raw_scale * torch.clamp(grad / grad_norm, min=-1.0, max=1.0)
        raw = raw.detach()
        if mode == "raw4":
            corr = raw
        elif mode == "matched4":
            n = raw.norm()
            corr = raw * (self.target_step_norm / n) if float(n) > 1e-12 else raw
        elif mode == "shadow":
            corr = torch.zeros_like(raw)
        else:
            raise ValueError(mode)
        after, _ = self.energy(proposal + corr, protein_pos)
        return corr, {
            "candidate_raw_norm": float(raw.norm()),
            "correction_norm": float(corr.norm()),
            "energy_proposal": float(before.detach()),
            "energy_after_correction": float(after.detach()),
            "immediate_energy_drop": float((before.detach() - after.detach())),
        }

    def one_step(self, state, pair, branch_mode="shadow", guided=False):
        kw = self.kw
        i, j = pair
        ligand_pos = state["ligand_pos"]
        protein_pos = state["protein_pos"]
        ligand_atom_type = state["ligand_atom_type"]
        t_batch = torch.full(
            size=(kw["num_graphs"],), fill_value=i, dtype=torch.long, device=ligand_pos.device
        )
        net_out = self.model.net(
            ligand_atom_type=ligand_atom_type,
            ligand_pos=ligand_pos,
            ligand_bond_index=kw["ligand_bond_index"],
            ligand_bond_type=kw["ligand_bond_type"],
            ligand_batch=kw["ligand_batch"],
            protein_embeddings=state["protein_ctx"],
            time_step=t_batch,
            num_node_ctx=state["num_node_ctx"],
            protein_atom_feature=kw["protein_atom_type"],
            protein_pos=protein_pos,
            protein_backbone_mask=kw["protein_backbone_mask"],
            protein_batch=kw["protein_batch"],
            return_edges=True,
            extend_order=kw["extend_order"],
            extend_radius=kw.get("extend_radius", True),
            is_sidechain=kw.get("is_sidechain"),
            property_context=kw.get("context"),
            vae_noise=None,
        )
        if self.model.vae_context:
            pos_eq_global, pos_eq_local, node_score_global, node_score_local, edge_index, edge_type, edge_length, local_edge_mask = net_out[:-1]
        else:
            pos_eq_global, pos_eq_local, node_score_global, node_score_local, edge_index, edge_type, edge_length, local_edge_mask = net_out

        local_start_sigma = kw.get("local_start_sigma", float("inf"))
        global_start_sigma = kw.get("global_start_sigma", float("inf"))
        if self.sigmas[i] < local_start_sigma:
            node_eq_local = pos_eq_local
            if kw.get("clip_local") is not None:
                node_eq_local = self.m.clip_norm(node_eq_local, limit=kw["clip_local"])
        else:
            node_eq_local = 0
            node_score_local = 0
        if self.sigmas[i] < global_start_sigma:
            node_eq_global = self.m.clip_norm(pos_eq_global, limit=kw.get("clip", 1000))
        else:
            node_eq_global = 0
            node_score_global = 0

        eps_pos = kw.get("w_local_pos", 0.2) * node_eq_local + kw.get("w_global_pos", 0.2) * node_eq_global
        eps_node = kw.get("w_local_node", 0.2) * node_score_local + kw.get("w_global_node", 0.2) * node_score_global

        noise = torch.randn_like(ligand_pos)
        noise_node = torch.randn_like(ligand_atom_type)
        t = t_batch[0]
        next_t = (torch.ones(1, device=ligand_pos.device) * j)
        at = self.compute_alpha(t.long())
        at_next = self.compute_alpha(next_t.long())
        eta = kw.get("eta", 1.0)
        c1 = eta * ((1 - at / at_next) * (1 - at_next) / (1 - at)).sqrt()
        c2 = ((1 - at_next) - c1 ** 2).sqrt()
        step_lr = kw.get("step_lr", 1e-6)
        step_size_pos_ld = step_lr * (self.sigmas[i] / 0.01) ** 2 / self.sigmas[i]
        step_size_pos_generalized = 3 * ((1 - at).sqrt() / at.sqrt() - c2 / at_next.sqrt())
        step_size_pos = step_size_pos_ld if step_size_pos_ld < step_size_pos_generalized else step_size_pos_generalized
        step_size_noise_ld = torch.sqrt((step_lr * (self.sigmas[i] / 0.01) ** 2) * 2)
        step_size_noise_generalized = 5 * (c1 / at_next.sqrt())
        step_size_noise = step_size_noise_ld if step_size_noise_ld < step_size_noise_generalized else step_size_noise_generalized

        eps_node = eps_node / (1 - at).sqrt()
        model_update = eps_pos * step_size_pos
        proposal = ligand_pos + model_update + noise * step_size_noise
        atom_next = ligand_atom_type - eps_node * step_size_pos + noise_node * step_size_noise

        correction = torch.zeros_like(proposal)
        corr_diag = {
            "candidate_raw_norm": 0.0,
            "correction_norm": 0.0,
            "energy_proposal": float(self.energy(proposal, protein_pos)[0]),
            "energy_after_correction": float(self.energy(proposal, protein_pos)[0]),
            "immediate_energy_drop": 0.0,
        }
        if guided:
            correction, corr_diag = self.correction(proposal, protein_pos, branch_mode)
        pos_next = proposal + correction

        atom_prior_scale = kw.get("atom_prior_scale", 0.0)
        if atom_prior_scale > 0 and atom_next.size(-1) >= 8:
            bias = torch.zeros_like(atom_next)
            bias[:, 2] -= 0.010
            bias[:, 3] -= 0.012
            bias[:, 4] -= 0.015
            bias[:, 5] -= 0.040
            bias[:, 6] -= 0.025
            bias[:, 7] -= 0.012
            atom_next = atom_next + atom_prior_scale * bias

        pos_next, protein_next = self.m.center_pos_pl(
            pos_next, protein_pos, kw["ligand_batch"], kw["protein_batch"]
        )
        if kw.get("clip_pos") is not None:
            pos_next = torch.clamp(pos_next, min=-kw["clip_pos"], max=kw["clip_pos"])
        if torch.isnan(pos_next).any():
            raise FloatingPointError("NaN in ligand coordinates")

        dot = float((model_update * correction).sum())
        un = float(model_update.norm())
        vn = float(correction.norm())
        diag = {
            "i": int(i),
            "j": int(j),
            "model_update_norm": un,
            "actual_correction_norm": vn,
            "model_correction_cosine": dot / (un * vn) if un > 1e-12 and vn > 1e-12 else None,
            **corr_diag,
        }
        new_state = {
            **state,
            "ligand_pos": pos_next,
            "protein_pos": protein_next,
            "ligand_atom_type": atom_next,
            "k": state["k"] + 1,
        }
        return new_state, diag

    def run_base(self):
        state = self.initial_state()
        snapshots = {}
        states = {0: clone_tensor_tree(state)}
        trace = [{"k": 0, **self.state_metrics(state)}]
        for k, pair in enumerate(self.pairs, start=1):
            state, diag = self.one_step(state, pair, branch_mode="shadow", guided=False)
            states[k] = clone_tensor_tree(state)
            trace.append({"k": k, **diag, **self.state_metrics(state)})
            if k in self.stages:
                snapshots[k] = {
                    "state": clone_tensor_tree(state),
                    "rng": capture_rng(),
                    "snapshot_pair": torch.cdist(state["ligand_pos"], state["ligand_pos"]).detach().clone(),
                }
        return state, snapshots, states, trace

    def run_branch(self, snapshot, mode):
        restore_rng(snapshot["rng"])
        state = clone_tensor_tree(snapshot["state"])
        start_k = int(state["k"])
        ref_pair = snapshot["snapshot_pair"]
        trace = [{"h": 0, "k": start_k, "guided": False, **self.state_metrics(state, ref_pair)}]
        for absolute_index in range(start_k, self.n_steps):
            h = absolute_index - start_k + 1
            guided = mode != "shadow" and h <= self.intervention_steps
            state, diag = self.one_step(
                state, self.pairs[absolute_index], branch_mode=mode, guided=guided
            )
            trace.append({
                "h": h,
                "k": int(state["k"]),
                "guided": bool(guided),
                **diag,
                **self.state_metrics(state, ref_pair),
            })
        return state, trace
