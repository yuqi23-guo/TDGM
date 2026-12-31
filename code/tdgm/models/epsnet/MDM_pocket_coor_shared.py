import math

import numpy as np
import torch
from utils.physics_guidance import compute_total_energy_projected, get_projection_direction_nn, get_projection_direction_vina_like, get_projection_direction_interaction_field, get_projection_direction_docking_score
import torch.nn.functional as F
from torch import nn
from torch_scatter import scatter_mean
from tqdm.auto import tqdm

from utils.chem import BOND_TYPES
from .diffusion import get_num_embedding
from ..common import (MultiLayerPerceptron, extend_graph_order_radius, get_edges)
from ..encoders import (EGNN_Sparse_Network, SchNetEncoder,
                        SchNetEncoder_protein,
                        get_edge_encoder)
from ..encoders.attention import BasicTransformerBlock
from ..geometry import eq_transform, get_distance


def get_beta_schedule(beta_schedule, beta_start, beta_end, num_diffusion_timesteps):
    def sigmoid(x):
        return 1 / (np.exp(-x) + 1)

    if beta_schedule == "quad":
        betas = (
                np.linspace(
                    beta_start ** 0.5,
                    beta_end ** 0.5,
                    num_diffusion_timesteps,
                    dtype=np.float64,
                )
                ** 2
        )
    elif beta_schedule == "linear":
        betas = np.linspace(
            beta_start, beta_end, num_diffusion_timesteps, dtype=np.float64
        )
    elif beta_schedule == "const":
        betas = beta_end * np.ones(num_diffusion_timesteps, dtype=np.float64)
    elif beta_schedule == "jsd":  # 1/T, 1/(T-1), 1/(T-2), ..., 1
        betas = 1.0 / np.linspace(
            num_diffusion_timesteps, 1, num_diffusion_timesteps, dtype=np.float64
        )
    elif beta_schedule == "sigmoid":
        betas = np.linspace(-6, 6, num_diffusion_timesteps)
        betas = sigmoid(betas) * (beta_end - beta_start) + beta_start
    elif beta_schedule == "cosine":
        return betas_for_alpha_bar(
            num_diffusion_timesteps,
            lambda t: math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2,
        )
    else:
        raise NotImplementedError(beta_schedule)
    assert betas.shape == (num_diffusion_timesteps,)
    return betas


def betas_for_alpha_bar(num_diffusion_timesteps, alpha_bar, max_beta=0.999):
    """
    Create a beta schedule that discretizes the given alpha_t_bar function,
    which defines the cumulative product of (1-beta) over time from t = [0,1].
    :param num_diffusion_timesteps: the number of betas to produce.
    :param alpha_bar: a lambda that takes an argument t from 0 to 1 and
                      produces the cumulative product of (1-beta) up to that
                      part of the diffusion process.
    :param max_beta: the maximum beta to use; use values lower than 1 to
                     prevent singularities.
    """
    betas = []
    for i in range(num_diffusion_timesteps):
        t1 = i / num_diffusion_timesteps
        t2 = (i + 1) / num_diffusion_timesteps
        betas.append(min(1 - alpha_bar(t2) / alpha_bar(t1), max_beta))
    return np.array(betas)


class MDM_full_pocket_coor_shared(nn.Module):

    def __init__(self, config):
        super(MDM_full_pocket_coor_shared, self).__init__()
        self.config = config

        """
        edge_encoder:  Takes both edge type and edge length as input and outputs a vector
        [Note]: node embedding is done in SchNetEncoder
        """
        self.edge_encoder_global = get_edge_encoder(config)
        self.edge_encoder_local = get_edge_encoder(config)
        # self.hidden_dim = config.hidden_dim
        self.atom_type_input_dim = config.num_atom if 'num_atom' in config else 8  # contains simple tmb or charge or not qm9:5+1(charge) geom: 16+1(charge)
        self.atom_out_dim = config.num_atom if 'num_atom' in config else 8  # contains charge or not
        self.time_emb = config.time_emb if 'time_emb' in config else True
        self.atom_num_emb = config.atom_num_emb if 'atom_num_emb' in config else False
        self.vae_context = config.vae_context if 'vae_context' in config else False
        self.context = config.context if 'context' in config else []
        self.protein_input_dim = config.protein_feature_dim if 'protein_feature_dim' in config else 27
        self.hidden_dim = config.hidden_dim

        self.ligand_emblin = nn.Linear(self.atom_type_input_dim, self.hidden_dim)
        self.protein_emblin = nn.Linear(self.atom_type_input_dim, self.hidden_dim)
        self.atten_layer = BasicTransformerBlock(self.hidden_dim, 4, self.hidden_dim // 4, 0.1, self.hidden_dim)
        '''
        timestep embedding
        '''
        if self.time_emb:
            self.temb = nn.Module()
            self.temb.dense = nn.ModuleList([
                torch.nn.Linear(self.hidden_dim,
                                self.hidden_dim * 4),
                torch.nn.Linear(self.hidden_dim * 4,
                                self.hidden_dim * 4),
            ])
            # self.temb_proj = torch.nn.Linear(self.hidden_dim*4,
            #                                 self.hidden_dim//4)
            self.temb_proj = torch.nn.Linear(self.hidden_dim * 4,
                                             self.hidden_dim)  # -config.protein_hidden_dim

        '''
        atom numbers embedding
        '''
        if self.atom_num_emb:
            self.nemb = nn.Module()
            self.nemb.dense = nn.ModuleList([
                torch.nn.Linear(self.hidden_dim,
                                self.hidden_dim * 4),
                torch.nn.Linear(self.hidden_dim * 4,
                                self.hidden_dim * 4),
            ])
            # self.temb_proj = torch.nn.Linear(self.hidden_dim*4,
            #                                 self.hidden_dim//4)
            self.nemb_proj = torch.nn.Linear(self.hidden_dim * 4,
                                             self.hidden_dim)  # -config.protein_hidden_dim

        """
        The graph neural network that extracts node-wise features.
        """
        if self.vae_context:
            self.context_encoder = SchNetEncoder(
                hidden_channels=self.hidden_dim,
                num_filters=self.hidden_dim,
                num_interactions=config.num_convs,
                edge_channels=self.edge_encoder_global.out_channels,
                cutoff=10,  # config.cutoff
                smooth=config.smooth_conv,
                input_dim=self.atom_type_input_dim,
                time_emb=False,
                context=True
            )
            self.atom_type_input_dim = self.atom_type_input_dim * 2
        if self.context is not None and type(self.context) is not str:
            ctx_nf = len(self.context)
            self.atom_type_input_dim = self.atom_type_input_dim + ctx_nf

        # Protein encoder
        self.protein_encoder = SchNetEncoder_protein(
            hidden_channels=config.protein_hidden_dim,
            num_filters=config.protein_hidden_dim,
            num_interactions=config.protein_num_convs,
            edge_channels=self.edge_encoder_global.out_channels,
            cutoff=config.encoder_cutoff,  # 10
            input_dim=self.protein_input_dim
        )

        # Ligand encoder
        self.ligand_encoder = SchNetEncoder_protein(
            hidden_channels=config.protein_hidden_dim,
            num_filters=config.protein_hidden_dim,
            num_interactions=config.protein_num_convs,
            edge_channels=self.edge_encoder_global.out_channels,
            cutoff=config.encoder_cutoff,  # 10
            input_dim=self.atom_type_input_dim
        )

        # self.atom_type_input_dim += config.protein_hidden_dim
        # self.hidden_dim += config.protein_hidden_dim
        ### Global encoder (SchNet, EGNN, SphereNet)

        # # SchNet
        # self.encoder_global = SchNetEncoder_pocket(
        #     hidden_channels=self.hidden_dim,
        #     num_filters=self.hidden_dim,
        #     num_interactions=config.num_convs,
        #     edge_channels=self.edge_encoder_global.out_channels,
        #     cutoff=self.config.g_cutoff, #config.g_cutoff
        #     smooth=config.smooth_conv,
        #     input_dim = self.atom_type_input_dim,
        #     time_emb = self.time_emb
        # )

        # EGNN
        self.encoder_global = EGNN_Sparse_Network(
            n_layers=config.num_convs,
            feats_input_dim=self.atom_type_input_dim,
            feats_dim=config.hidden_dim,
            edge_attr_dim=config.hidden_dim,
            m_dim=config.hidden_dim,
            soft_edge=config.soft_edge,
            norm_coors=config.norm_coors
        )

        # # SphereNet
        # self.encoder_global = SphereNet(
        #     cutoff=10, #config.cutoff
        #     hidden_channels=config.hidden_dim,
        #     out_channels=config.hidden_dim
        # )

        ### Local encoder (GIN, SchNet, EGNN)

        # # GIN
        # self.encoder_local = GINEncoder(
        #     hidden_dim=config.hidden_dim,
        #     num_convs=config.num_convs_local,
        #     input_dim = self.atom_type_input_dim,
        #     time_emb = self.time_emb
        # )

        # # SchNet
        # self.encoder_local = SchNetEncoder_pocket(
        #     hidden_channels=self.hidden_dim,
        #     num_filters=self.hidden_dim,
        #     num_interactions=config.num_convs_local,
        #     edge_channels=self.edge_encoder_local.out_channels,
        #     cutoff=config.cutoff, #config.cutoff
        #     smooth=config.smooth_conv,
        #     input_dim = self.atom_type_input_dim,
        #     time_emb = self.time_emb
        # )

        # EGNN
        self.encoder_local = EGNN_Sparse_Network(
            n_layers=config.num_convs_local,
            feats_input_dim=self.atom_type_input_dim,
            feats_dim=config.hidden_dim,
            edge_attr_dim=config.hidden_dim,
            m_dim=config.hidden_dim,
            soft_edge=config.soft_edge,
            norm_coors=config.norm_coors
        )

        """
        `output_mlp` takes a mixture of two nodewise features and edge features as input and outputs 
            gradients w.r.t. edge_length (out_dim = 1) and node type.
        """

        # if edge attr, then 2*, else 1*
        self.grad_global_dist_mlp = MultiLayerPerceptron(
            1 * 3,
            [self.hidden_dim // 2, self.hidden_dim // 4, 1],
            activation=config.mlp_act
        )

        self.grad_local_dist_mlp = MultiLayerPerceptron(
            1 * 3,
            [self.hidden_dim // 2, self.hidden_dim // 4, 1],
            activation=config.mlp_act
        )

        self.grad_global_node_mlp = MultiLayerPerceptron(
            1 * self.hidden_dim,
            [self.hidden_dim, self.hidden_dim // 2, self.atom_out_dim],
            activation=config.mlp_act
        )

        self.grad_local_node_mlp = MultiLayerPerceptron(
            1 * self.hidden_dim,
            [self.hidden_dim, self.hidden_dim // 2, self.atom_out_dim],
            activation=config.mlp_act
        )
        '''
        Incorporate parameters together
        '''
        self.model_global = nn.ModuleList(
            [self.edge_encoder_global, self.encoder_global, self.grad_global_node_mlp, self.grad_global_dist_mlp])
        self.model_local = nn.ModuleList(
            [self.edge_encoder_local, self.encoder_local, self.grad_local_node_mlp, self.grad_local_dist_mlp])
        # self.model_global = nn.ModuleList([self.edge_encoder_global, self.encoder_global, self.grad_global_dist_mlp])
        # self.model_local = nn.ModuleList([self.edge_encoder_local, self.encoder_local, self.grad_local_dist_mlp])

        self.model_type = config.type  # config.type  # 'diffusion'; 'dsm'

        betas = get_beta_schedule(
            beta_schedule=config.beta_schedule,
            beta_start=config.beta_start,
            beta_end=config.beta_end,
            num_diffusion_timesteps=config.num_diffusion_timesteps,
        )
        betas = torch.from_numpy(betas).float()
        self.betas = nn.Parameter(betas, requires_grad=False)
        ## variances
        alphas = (1. - betas).cumprod(dim=0)
        self.alphas = nn.Parameter(alphas, requires_grad=False)
        self.num_timesteps = self.betas.size(0)

    def net(self, ligand_atom_type, ligand_pos, ligand_bond_index, ligand_bond_type, ligand_batch,
            protein_embeddings, protein_atom_feature, protein_pos, protein_backbone_mask, protein_batch, time_step,
            num_node_ctx=None,
            edge_index=None, edge_type=None, edge_length=None, return_edges=False,
            extend_order=True, extend_radius=True, is_sidechain=None, property_context=None, vae_noise=None,linker_mask=None):
        """
        Args:
            atom_type:  Types of atoms, (N, ).
            pos: atom coordinates
            bond_index: Indices of bonds (not extended, not radius-graph), (2, E).
            bond_type:  Bond types, (E, ).
            batch:      Node index to graph index, (N, ).
        """
        # print(num_node_ctx)
        N = ligand_atom_type.size(0)
        if not self.time_emb:
            time_step = time_step / self.num_timesteps
            time_emb = time_step.index_select(0, ligand_batch).unsqueeze(1)
            ligand_atom_type = torch.cat([ligand_atom_type, time_emb], dim=1)

        '''
        VAE noise
        '''
        if self.vae_context:
            if self.training:
                ligand_edge_length = get_distance(ligand_pos, ligand_bond_index).unsqueeze(-1)
                m, log_var = self.context_encoder(
                    z=ligand_atom_type,
                    edge_index=ligand_bond_index,
                    edge_length=ligand_edge_length,
                    edge_attr=None,
                    embed_node=False  # default is True
                )
                std = torch.exp(log_var * 0.5)
                z = torch.randn_like(log_var)
                ctx = m + std * z
                ligand_atom_type = torch.cat([ligand_atom_type, ctx], dim=1)
                kl_loss = 0.5 * torch.sum(torch.exp(log_var) + m ** 2 - 1. - log_var)

            else:
                ctx = torch.randn_like(ligand_atom_type)  # N(0,1)
                # ctx = torch.clamp(torch.randn_like(atom_type), min=-3, max=3) # clip N(0,1)
                # ctx = torch.normal(0,3,size=(atom_type.size())).to(atom_type.device) # N(0,3)
                # ctx = torch.zeros_like(atom_type).uniform_(-1,+1) # U(-1,+1)
                # ctx = vae_noise
                ligand_atom_type = torch.cat([ligand_atom_type, ctx], dim=1)
                kl_loss = 0

        if len(self.context) > 0 and self.context is not None and type(self.context) is not str:
            print('Context:', self.context)
            print(type(self.context))
            ligand_atom_type = torch.cat([ligand_atom_type, context], dim=1)

        # ligand_atom_type = torch.cat([ligand_atom_type,protein_ctx],dim=1)
        protein_ctx = scatter_mean(protein_embeddings, protein_batch, dim=0)
        protein_ctx = protein_ctx.index_select(0, ligand_batch)
        context = protein_ctx

        '''
        Time embedding
        '''
        if self.time_emb:
            nonlinearity = nn.ReLU()
            temb = get_num_embedding(time_step, self.config.hidden_dim)
            temb = self.temb.dense[0](temb)
            temb = nonlinearity(temb)
            temb = self.temb.dense[1](temb)
            temb = self.temb_proj(nonlinearity(temb))  # (G, dim)
            # time_ctx = temb.index_select(0, pocket_batch)
            time_ctx = temb.index_select(0, ligand_batch)
            # context = time_ctx
            context = time_ctx + context

        '''
        Atom numbers embedding
        '''
        if self.atom_num_emb:
            context = context + num_node_ctx

        ligand_atom_feature = self.ligand_encoder(
            node_attr=ligand_atom_type,
            pos=ligand_pos,
            batch=ligand_batch,
        ) + context
        # ligand_atom_feature = self.ligand_emblin(ligand_atom_type)+context
        # protein_atom_feature = self.protein_emblin(protein_atom_feature)
        ligand_atom_feature, protein_embeddings = self.atten_layer(ligand_atom_feature, protein_embeddings)
        # ligand_atom_feature = self.atten_layer(ligand_atom_feature, protein_embeddings)
        # ligand_atom_feature  = self.atten_layer(ligand_atom_feature, protein_atom_feature)

        pocket_atom = torch.cat([ligand_atom_feature, protein_embeddings], dim=0)
        pocket_pos = torch.cat([ligand_pos, protein_pos], dim=0)
        pocket_batch = torch.cat([ligand_batch, protein_batch])
        pocket_mask = torch.cat([linker_mask,torch.zeros(protein_pos.size(0), dtype=torch.bool).to(linker_mask.device)]) if linker_mask is not None else None



        if edge_index is None or edge_type is None or edge_length is None:
            full_bond_type = torch.ones(ligand_bond_index.size(1), dtype=torch.long).to(ligand_bond_index.device)

            # Construct local and global edges
            edge_index, edge_type = extend_graph_order_radius(
                num_nodes=N,
                pos=ligand_pos,
                edge_index=ligand_bond_index,
                edge_type=full_bond_type,
                batch=ligand_batch,
                order=self.config.edge_order,
                cutoff=self.config.cutoff,
                extend_order=extend_order,
                extend_radius=extend_radius,
                is_sidechain=is_sidechain,
            )
            edge_length = get_distance(ligand_pos, edge_index).unsqueeze(-1)  # (E, 1)
            ligand_bond_index = None #comment if fix the edge

        local_pocket_edge = get_edges(pocket_pos, pocket_batch, ligand_batch, self.config.cutoff, self.config.cutoff,ligand_bond_index) #ligand_bond_index
        global_pocket_edge = get_edges(pocket_pos, pocket_batch, ligand_batch, self.config.g_cutoff,
                                       self.config.g_cutoff)  # self.config.g_cutoff
        local_pocket_edge_length = get_distance(pocket_pos, local_pocket_edge).unsqueeze(-1)
        global_pocket_edge_length = get_distance(pocket_pos, global_pocket_edge).unsqueeze(-1)

        if ligand_bond_type is not None:
            local_edge_mask = is_local_edge(ligand_bond_type)
        else:
            local_edge_mask = is_radius_edge(edge_type)
        
        

        # Emb time_step
        # with the parameterization of NCSNv2
        # DDPM loss implicit handle the noise variance scale conditioning

        # if self.time_emb:
        #     # node2graph = ligand_batch
        #     node2graph = pocket_batch
        #     # edge2graph = node2graph.index_select(0, edge_index[0])
        #     global_edge2graph = node2graph.index_select(0, global_pocket_edge[0])
        #     g_temb_edge = temb.index_select(0, global_edge2graph)
        #     g_protein_edge = protein_ctx.index_select(0, global_edge2graph)
        #     # ptemb_edge = torch.cat([protein_edge,temb_edge],dim=1)
        #     g_ptemb_edge = g_protein_edge+g_temb_edge
        #     local_edge2graph = node2graph.index_select(0, local_pocket_edge[0])
        #     l_temb_edge = temb.index_select(0, local_edge2graph)
        #     l_protein_edge = protein_ctx.index_select(0, local_edge2graph)
        #     # ptemb_edge = torch.cat([protein_edge,temb_edge],dim=1)
        #     l_ptemb_edge = l_protein_edge+l_temb_edge

        # Encoding global

        # edge_attr_global = self.edge_encoder_global(
        #     edge_length=edge_length,
        #     edge_type=edge_type
        # )   # Embed edges
        edge_attr_global = self.edge_encoder_global(
            edge_length=global_pocket_edge_length,
            edge_type=None
        )  # Embed edges
        # if self.time_emb:
        #     # edge_attr_global += temb_edge
        #     edge_attr_global += g_ptemb_edge

        # # SphereNet
        # _,node_attr_global,_ = self.encoder_global(
        #     z=atom_type,
        #     pos=pos,
        #     batch=batch
        # )

        # # SchNet
        # # print(self.atom_type_input_dim)
        # node_attr_global,pos_attr_global = self.encoder_global(
        #     z=pocket_atom,
        #     r=pocket_pos,
        #     edge_index=global_pocket_edge,
        #     edge_length=global_pocket_edge_length,
        #     edge_attr=edge_attr_global,
        #     ligand_batch=ligand_batch,
        #     ctx=context,
        #     embed_node = False # default is True
        # )

        # EGNN
        node_attr_global, pos_attr_global = self.encoder_global(
            z=pocket_atom,
            pos=pocket_pos,
            edge_index=global_pocket_edge,
            edge_attr=edge_attr_global,
            batch=pocket_batch,
            ligand_batch=ligand_batch,
            context=context,
            linker_mask=pocket_mask
        )

        # Encoding local
        # edge_attr_local = self.edge_encoder_local(
        #     edge_length=edge_length,
        #     edge_type=edge_type
        # )   # Embed edges
        edge_attr_local = self.edge_encoder_local(
            edge_length=local_pocket_edge_length,
            edge_type=None
        )  # Embed edges
        # if self.time_emb:
        #     # edge_attr_local += temb_edge
        #     edge_attr_local += l_ptemb_edge

        # # GIN
        # node_attr_local = self.encoder_local(
        #     z=ligand_atom_type,
        #     edge_index=edge_index[:, local_edge_mask],
        #     edge_attr=edge_attr_local[local_edge_mask],
        # )

        # EGNN
        node_attr_local, pos_attr_local = self.encoder_local(
            z=pocket_atom,
            pos=pocket_pos,
            edge_index=local_pocket_edge,
            edge_attr=edge_attr_local,
            batch=pocket_batch,
            ligand_batch=ligand_batch,
            context=context,
            linker_mask=pocket_mask
        )

        # # Schnet
        # node_attr_local, pos_attr_local = self.encoder_local(
        #     z=pocket_atom,
        #     r=pocket_pos,
        #     edge_index=local_pocket_edge,
        #     edge_length=local_pocket_edge_length,
        #     edge_attr=edge_attr_local,
        #     ligand_batch=ligand_batch,
        #     ctx=context,
        #     embed_node = False # default is True
        # )

        node_score_global = self.grad_global_node_mlp(node_attr_global)
        node_score_local = self.grad_local_node_mlp(node_attr_local)

        if self.vae_context:
            return pos_attr_global, pos_attr_local, node_score_global, node_score_local, edge_index, edge_type, edge_length, local_edge_mask, kl_loss
        else:
            return pos_attr_global, pos_attr_local, node_score_global, node_score_local, edge_index, edge_type, edge_length, local_edge_mask,

    def forward(self, batch, context=None, return_unreduced_loss=False, return_unreduced_edge_loss=False,
                extend_order=True, extend_radius=True, is_sidechain=None):

        ligand_atom_type = batch.ligand_atom_feature.float()  # full feature or not
        # print(ligand_atom_type)
        ligand_pos = batch.ligand_pos
        ligand_bond_index = batch.ligand_bond_index
        ligand_bond_type = batch.ligand_bond_type
        ligand_batch = batch.ligand_element_batch
        ligand_num_atom = batch.num_nodes_per_graph
        protein_atom_feature = batch.protein_atom_feature.float()  # full feature or not
        protein_atom_feature_full = batch.protein_atom_feature_full.float()  # full feature or not
        protein_pos = batch.protein_pos
        protein_batch = batch.protein_element_batch
        protein_backbone_mask = batch.protein_is_backbone

        N = ligand_atom_type.size(0)
        node2graph = ligand_batch
        num_graphs = node2graph[-1] + 1

        # Four elements for DDPM: original_data(pos), gaussian_noise(pos_noise), beta(sigma), time_step
        # Sample noise levels
        time_step = torch.randint(
            0, self.num_timesteps, size=(num_graphs // 2 + 1,), device=ligand_pos.device)

        time_step = torch.cat(
            [time_step, self.num_timesteps - time_step - 1], dim=0)[:num_graphs]

        a = self.alphas.index_select(0, time_step)  # (G, )
        a_pos = a.index_select(0, node2graph).unsqueeze(-1)  # (N, 1)

        # Independently noise
        pos_noise = torch.randn(size=ligand_pos.size(), device=ligand_pos.device)
        atom_noise = torch.randn(size=ligand_atom_type.size(), device=ligand_atom_type.device)

        # # Jointly noise
        # noise = torch.randn(size=(ligand_pos.size(0),ligand_pos.size(1)+ligand_atom_type.size(1)),device=ligand_pos.device)
        # pos_noise = noise[:,:ligand_pos.size(1)]
        # atom_noise = noise[:,ligand_pos.size(1):]

        # Move the ligand to COM, and move the protein to the ligand-COM
        ligand_pos, protein_pos = center_pos_pl(ligand_pos, protein_pos, ligand_batch, protein_batch)
        ## Perterb pos 
        ligand_pos_perturbed = ligand_pos + pos_noise * (1.0 - a_pos).sqrt() / a_pos.sqrt()
        # Move to the COM again
        ligand_pos_perturbed, protein_pos = center_pos_pl(ligand_pos_perturbed, protein_pos, ligand_batch,
                                                          protein_batch)
        ## Perterb atom
        ligand_atom_perturbed = a_pos.sqrt() * ligand_atom_type + (1.0 - a_pos).sqrt() * atom_noise

        ## scaling features from EDM
        # atom_type = torch.cat([atom_type[:,:-1]/4,atom_type[:,-1:]/10], dim=1)
        # atom_perturbed = atom_type + atom_noise * (1.0 - a_pos).sqrt() / a_pos.sqrt()

        # vae_noise = torch.randn_like(ligand_atom_type) # N(0,1)
        # vae_noise = torch.clamp(torch.randn_like(atom_type), min=-3, max=3) # clip N(0,1)
        # vae_noise = torch.normal(0,3,size=(atom_type.size())).to(atom_type.device) # N(0,3)
        # vae_noise = torch.zeros_like(atom_type).uniform_(-1,+1) # U(-1,1)

        # '''
        # Protein embedding
        # '''
        # protein_ctx = self.protein_encoder(
        #     node_attr = protein_atom_feature,
        #     pos = protein_pos,
        #     batch = protein_batch,        
        # )
        # protein_ctx = scatter_mean(protein_ctx, protein_batch, dim=0)
        # protein_ctx = protein_ctx.index_select(0, ligand_batch)

        '''
        Protein embedding
        '''
        # protein_pos = center_pos(protein_pos,protein_batch)
        protein_ctx = self.protein_encoder(
            node_attr=protein_atom_feature_full,
            pos=protein_pos,
            batch=protein_batch,
        )
        # protein_ctx = scatter_mean(protein_ctx, protein_batch, dim=0)

        '''
        Atom numbers embedding
        '''
        num_node_ctx = None
        if self.atom_num_emb:
            nonlinearity = nn.ReLU()
            nemb = get_num_embedding(ligand_num_atom, self.config.hidden_dim)
            nemb = self.nemb.dense[0](nemb)
            nemb = nonlinearity(nemb)
            nemb = self.nemb.dense[1](nemb)
            nemb = self.nemb_proj(nonlinearity(nemb))  # (G, dim)
            num_node_ctx = nemb.index_select(0, ligand_batch)

        net_out = self.net(
            ligand_atom_type=ligand_atom_perturbed,
            ligand_pos=ligand_pos_perturbed,
            ligand_bond_index=ligand_bond_index,
            ligand_bond_type=ligand_bond_type,
            ligand_batch=ligand_batch,
            protein_embeddings=protein_ctx,
            protein_atom_feature=protein_atom_feature,
            protein_pos=protein_pos,
            protein_backbone_mask=protein_backbone_mask,
            protein_batch=protein_batch,
            time_step=time_step,
            num_node_ctx=num_node_ctx,
            return_edges=True,
            extend_order=extend_order,
            extend_radius=extend_radius,
            is_sidechain=is_sidechain,
            property_context=context,
            vae_noise=None
        )  # (E_global, 1), (E_local, 1)

        if self.vae_context:
            pos_eq_global, pos_eq_local, node_score_global, node_score_local, edge_index, edge_type, edge_length, local_edge_mask = net_out[
                                                                                                                                    :-1]
        else:
            pos_eq_global, pos_eq_local, node_score_global, node_score_local, edge_index, edge_type, edge_length, local_edge_mask = net_out
        edge2graph = node2graph.index_select(0, edge_index[0])
        # Compute sigmas_edge
        a_edge = a.index_select(0, edge2graph).unsqueeze(-1)  # (E, 1)

        # Compute original and perturbed distances
        d_gt = get_distance(ligand_pos, edge_index).unsqueeze(-1)  # (E, 1)
        d_perturbed = edge_length

        train_edge_mask = is_train_edge(edge_index, is_sidechain)
        d_perturbed = torch.where(train_edge_mask.unsqueeze(-1), d_perturbed, d_gt)

        if self.config.edge_encoder == 'gaussian':
            # Distances must be greater than 0 
            d_sgn = torch.sign(d_perturbed)
            d_perturbed = torch.clamp(d_perturbed * d_sgn, min=0.01, max=float('inf'))

        d_target = (d_gt - d_perturbed) / (1.0 - a_edge).sqrt() * a_edge.sqrt()  # (E_global, 1), denoising direction
        # d_target = (d_perturbed - d_gt* a_edge.sqrt()) / (1.0 - a_edge).sqrt()   # (E_global, 1), denoising direction
        # d_target = -1*(d_perturbed - d_gt* a_edge.sqrt()) / (1.0 - a_edge)

        global_mask = torch.logical_and(
            torch.logical_or(torch.logical_and(d_perturbed > self.config.cutoff, d_perturbed <= self.config.g_cutoff),
                             local_edge_mask.unsqueeze(-1)),
            ~local_edge_mask.unsqueeze(-1)
        )

        # score matching
        target_d_global = torch.where(global_mask, d_target, torch.zeros_like(d_target))
        target_pos_global = eq_transform(target_d_global, ligand_pos_perturbed, edge_index, edge_length)

        # score matching
        target_pos_local = eq_transform(d_target[local_edge_mask], ligand_pos_perturbed, edge_index[:, local_edge_mask],
                                        edge_length[local_edge_mask])
        loss_pos = F.mse_loss(pos_eq_global + pos_eq_local, target_pos_global + target_pos_local, reduction='none')
        loss_pos = 1 * torch.sum(loss_pos, dim=-1, keepdim=True)

        loss_node = F.mse_loss(node_score_global + node_score_local, atom_noise, reduction='none')
        loss_node = 1 * torch.sum(loss_node, dim=-1, keepdim=True)
        # loss for atomic eps regression
        # loss = loss_global + loss_local + loss_node
        if self.vae_context:
            vae_KL_loss = net_out[-1]
            loss = loss_pos + loss_node + vae_KL_loss
        else:
            loss = loss_pos + loss_node
        # loss_pos = scatter_add(loss_pos.squeeze(), node2graph)  # (G, 1)

        if return_unreduced_edge_loss:
            pass
        elif return_unreduced_loss:
            if self.vae_context:
                return loss, loss_pos, loss_pos, loss_node, loss_node, vae_KL_loss
            return loss, loss_pos, loss_pos, loss_node, loss_node
        else:
            return loss

    def langevin_dynamics_sample(self, ligand_atom_type, ligand_pos_init, ligand_bond_index, ligand_bond_type,
                                 ligand_num_node, ligand_batch,
                                 protein_atom_type, protein_atom_feature_full, protein_pos, protein_backbone_mask,
                                 protein_batch,
                                 num_graphs, context, extend_order, extend_radius=True,
                                 n_steps=100, step_lr=0.0000010, clip=1000, clip_local=None, clip_pos=None, min_sigma=0,
                                 is_sidechain=None,
                                 global_start_sigma=float('inf'), local_start_sigma=float('inf'), w_global_pos=0.2,
                                 w_global_node=0.2, w_local_pos=0.2, w_local_node=0.2, w_reg=1.0, **kwargs):

        def compute_alpha(beta, t):
            beta = torch.cat([torch.zeros(1).to(beta.device), beta], dim=0)
            a = (1 - beta).cumprod(dim=0).index_select(0, t + 1)  # .view(-1, 1, 1, 1)
            return a

        sigmas = (1.0 - self.alphas).sqrt() / self.alphas.sqrt()
        pos_traj = []
        atom_traj = []

        with torch.no_grad():
            skip = self.num_timesteps // n_steps
            print(skip)
            seq = range(0, self.num_timesteps, skip)
            

            ## to test sampling with less intermediate diffusion steps
            # n_steps: the num of steps
            # seq = range(self.num_timesteps-n_steps, self.num_timesteps)
            seq_next = [-1] + list(seq[:-1])

            protein_ori = protein_pos
            protein_com = scatter_mean(protein_pos, protein_batch, dim=0)
            ligand_pos, protein_pos = center_pos_pl(ligand_pos_init + protein_com[ligand_batch], protein_pos,
                                                    ligand_batch, protein_batch)
            # ligand_pos = center_pos(ligand_pos_init, ligand_batch)
            # pos = center_pos(pos_init* sigmas[-1], batch)
            # pos = center_pos(pos_init, batch)* sigmas[-1] 

            # VAE noise
            vae_noise = torch.zeros_like(ligand_atom_type).uniform_(-1, +1)
            # vae_noise = torch.randn_like(atom_type)
            # vae_noise = torch.clamp(torch.randn_like(atom_type), min=-3, max=3)
            # vae_noise = torch.normal(0,3,size=(atom_type.size())).to(atom_type.device)

            '''
            Protein embedding
            '''
            protein_ctx = self.protein_encoder(
                node_attr=protein_atom_feature_full,
                pos=protein_pos,
                batch=protein_batch,
            )
            # protein_ctx = scatter_mean(protein_ctx, protein_batch, dim=0)
            # protein_ctx = protein_ctx.index_select(0, ligand_batch)

            '''
            Atom numbers embedding
            '''
            num_node_ctx = None
            if 'atom_num_emb' not in self.__dict__.keys():
                self.atom_num_emb = False
            if self.atom_num_emb:
                nonlinearity = nn.ReLU()
                nemb = get_num_embedding(ligand_num_node, self.config.hidden_dim)
                nemb = self.nemb.dense[0](nemb)
                nemb = nonlinearity(nemb)
                nemb = self.nemb.dense[1](nemb)
                nemb = self.nemb_proj(nonlinearity(nemb))  # (G, dim)
                num_node_ctx = nemb.index_select(0, ligand_batch)

            for step_idx, (i, j) in enumerate(tqdm(zip(reversed(seq), reversed(seq_next)), desc='sample')):
                progress = step_idx / max(len(seq) - 1, 1)
                t = torch.full(size=(num_graphs,), fill_value=i, dtype=torch.long, device=ligand_pos.device)

                net_out = self.net(
                    ligand_atom_type=ligand_atom_type,
                    ligand_pos=ligand_pos,
                    ligand_bond_index=ligand_bond_index,
                    ligand_bond_type=ligand_bond_type,
                    ligand_batch=ligand_batch,
                    protein_embeddings=protein_ctx,
                    time_step=t,
                    num_node_ctx=num_node_ctx,
                    protein_atom_feature=protein_atom_type,
                    protein_pos=protein_pos,
                    protein_backbone_mask=protein_backbone_mask,
                    protein_batch=protein_batch,
                    return_edges=True,
                    extend_order=extend_order,
                    extend_radius=extend_radius,
                    is_sidechain=is_sidechain,
                    property_context=context,
                    vae_noise=None
                )  # (E_global, 1), (E_local, 1)
                if self.vae_context:
                    pos_eq_global, pos_eq_local, node_score_global, node_score_local, edge_index, edge_type, edge_length, local_edge_mask = net_out[
                                                                                                                                            :-1]
                else:
                    pos_eq_global, pos_eq_local, node_score_global, node_score_local, edge_index, edge_type, edge_length, local_edge_mask = net_out
                # Local float('inf')

                # local_start_sigma = random.uniform(0.1,1)
                if sigmas[i] < local_start_sigma:
                    node_eq_local = pos_eq_local
                    if clip_local is not None:
                        node_eq_local = clip_norm(node_eq_local, limit=clip_local)
                else:
                    node_eq_local = 0
                    node_score_local = 0

                # Global
                if sigmas[i] < global_start_sigma:
                    node_eq_global = pos_eq_global
                    node_eq_global = clip_norm(node_eq_global, limit=clip)
                else:
                    node_eq_global = 0
                    node_score_global = 0
                # Sum
                eps_pos = w_local_pos * node_eq_local + w_global_pos * node_eq_global  # + eps_pos_reg * w_reg
                eps_node = w_local_node * node_score_local + w_global_node * node_score_global
                # eps_pos = 3 * node_eq_local + 1 * node_eq_global  # + eps_pos_reg * w_reg
                # eps_node = 1 * node_score_local + 1 * node_score_global
                # Update

                sampling_type = kwargs.get("sampling_type", 'ddpm_noisy')  # types: generalized, ddpm_noisy, ld

                noise = torch.randn_like(ligand_pos)
                noise_node = torch.randn_like(ligand_atom_type)  # center_pos(torch.randn_like(pos), batch)
                b = self.betas
                t = t[0]
                next_t = (torch.ones(1) * j).to(ligand_pos.device)
                at = compute_alpha(b, t.long())
                at_next = compute_alpha(b, next_t.long())
                if sampling_type == 'generalized' or sampling_type == 'ddpm_noisy':
                    if sampling_type == 'generalized':
                        eta = kwargs.get("eta", 1.)
                        et = -eps_pos

                        c1 = eta * ((1 - at / at_next) * (1 - at_next) / (1 - at)).sqrt()
                        c2 = ((1 - at_next) - c1 ** 2).sqrt()

                        step_size_pos_ld = step_lr * (sigmas[i] / 0.01) ** 2 / sigmas[i]
                        step_size_pos_generalized = 3 * ((1 - at).sqrt() / at.sqrt() - c2 / at_next.sqrt())
                        step_size_pos = step_size_pos_ld if step_size_pos_ld < step_size_pos_generalized else step_size_pos_generalized

                        step_size_noise_ld = torch.sqrt((step_lr * (sigmas[i] / 0.01) ** 2) * 2)
                        step_size_noise_generalized = 5 * (c1 / at_next.sqrt())
                        step_size_noise = step_size_noise_ld if step_size_noise_ld < step_size_noise_generalized else step_size_noise_generalized

                        # w = 1+2 * i/self.num_timesteps
                        w = 1

                        eps_node = eps_node / (1 - at).sqrt()
                        pos_next = ligand_pos - et * step_size_pos + w * noise * step_size_noise
                        atom_next = ligand_atom_type - eps_node * step_size_pos + w * noise_node * step_size_noise
                    elif sampling_type == 'ddpm_noisy':
                        atm1 = at_next
                        beta_t = 1 - at / atm1
                        e = -eps_pos
                        # pos0_from_e = (1.0 / at).sqrt() * ligand_pos - (1.0 / at - 1).sqrt() * e
                        # pos0_from_e = 1 * ligand_pos - (1.0 / at - 1).sqrt() * e
                        # mean_eps = (
                        #     (atm1.sqrt() * beta_t) * pos0_from_e + ((1 - beta_t).sqrt() * (1 - atm1)) * ligand_pos
                        # ) / (1.0 - at)
                        # mean = mean_eps
                        # mean = pos-beta_t/(1-at).sqrt()*e
                        mean = (ligand_pos - beta_t * e) / (1 - beta_t).sqrt()
                        mask = 1 - (t == 0).float()
                        logvar = beta_t.log()
                        pos_next = mean + mask * torch.exp(
                            0.5 * logvar) * noise  # torch.exp(0.5 * logvar) = σ pos_next = μ+z*σ

                        e = eps_node
                        node0_from_e = (1.0 / at).sqrt() * ligand_atom_type - (1.0 / at - 1).sqrt() * e
                        mean_eps = (
                                           (atm1.sqrt() * beta_t) * node0_from_e + (
                                           (1 - beta_t).sqrt() * (1 - atm1)) * ligand_atom_type
                                   ) / (1.0 - at)
                        mean = mean_eps
                        mask = 1 - (t == 0).float()
                        logvar = beta_t.log()
                        atom_next = mean + mask * torch.exp(
                            0.5 * logvar) * noise_node  # torch.exp(0.5 * logvar) = σ pos_next = μ+z*σ
                elif sampling_type == 'ld':
                    step_size = step_lr * (sigmas[i] / 0.01) ** 2
                    pos_next = ligand_pos + step_size * eps_pos / sigmas[i] + noise * torch.sqrt(step_size * 2)
                    eps_node = eps_node / (1 - at).sqrt()
                    atom_next = ligand_atom_type - step_size * eps_node / sigmas[i] + noise_node * torch.sqrt(
                        step_size * 2)
                else:
                    raise ValueError('Unknown sampling type, it should be one of [generalized, ddpm_noisy, ld]')


                # Temporal protein-ligand guidance.
                # legacy: original clash-only correction for backward compatibility.
                # three_stage/adaptive: early placement, middle contact formation, late clash correction.
                grad_mode = kwargs.get("grad_mode", "normal")
                guidance_scale = kwargs.get("guidance_scale", 0.0)
                guidance_start = kwargs.get("guidance_start", 700)
                guidance_end = kwargs.get("guidance_end", 999)
                clash_cutoff = kwargs.get("clash_cutoff", 1.8)
                temporal_guidance_type = kwargs.get("temporal_guidance_type", "legacy")
                lambda_place = kwargs.get("lambda_place", 1.0)
                lambda_contact = kwargs.get("lambda_contact", 1.0)
                lambda_clash = kwargs.get("lambda_clash", 1.0)
                lambda_pl_clash = kwargs.get("lambda_pl_clash", 0.0)
                contact_min = kwargs.get("contact_min", 2.0)
                contact_max = kwargs.get("contact_max", 4.5)
                contact_target_ratio = kwargs.get("contact_target_ratio", 0.4)
                early_start = kwargs.get("early_start", 700)
                early_end = kwargs.get("early_end", 999)
                middle_start = kwargs.get("middle_start", 350)
                middle_end = kwargs.get("middle_end", 700)
                late_start = kwargs.get("late_start", 0)
                late_end = kwargs.get("late_end", 350)
                guidance_norm_clip = kwargs.get("guidance_norm_clip", 1.0)
                adaptive_alpha_place = kwargs.get("adaptive_alpha_place", 1.0)
                adaptive_alpha_contact = kwargs.get("adaptive_alpha_contact", 1.0)
                adaptive_alpha_clash = kwargs.get("adaptive_alpha_clash", 4.0)
                guidance_projection = kwargs.get("guidance_projection", "none")
                physics_energy_type = kwargs.get("physics_energy_type", "temporal3")
                lambda_bond = kwargs.get("lambda_bond", 1.0)
                lambda_pocket = kwargs.get("lambda_pocket", 1.0)
                lambda_center = kwargs.get("lambda_center", 1.0)
                late_geom_boost = kwargs.get("late_geom_boost", 1.0)
                late_attr_scale = kwargs.get("late_attr_scale", 1.0)
                bond_target = kwargs.get("bond_target", 1.5)
                ligand_clash_cutoff = kwargs.get("ligand_clash_cutoff", 1.2)
                pocket_sigma = kwargs.get("pocket_sigma", 1.0)
                vina_direction_sigma = kwargs.get("vina_direction_sigma", 0.75)
                vina_direction_contact_min = kwargs.get("vina_direction_contact_min", contact_min)
                vina_direction_contact_max = kwargs.get("vina_direction_contact_max", contact_max)
                vina_direction_clash_cutoff = kwargs.get("vina_direction_clash_cutoff", clash_cutoff)
                mix_alpha = kwargs.get("mix_alpha", 0.5)
                mix_alpha_early = kwargs.get("mix_alpha_early", 0.7)
                mix_alpha_middle = kwargs.get("mix_alpha_middle", 0.5)
                mix_alpha_late = kwargs.get("mix_alpha_late", 0.3)
                split_four_term_grad = kwargs.get("split_four_term_grad", False)
                split_geom_components = kwargs.get("split_geom_components", False)
                ligand_clash_grad_boost = kwargs.get("ligand_clash_grad_boost", 1.0)
                geom_component_norm_clip = kwargs.get("geom_component_norm_clip", 0.0)

                guidance_version = kwargs.get("guidance_version", "v1")
                if guidance_version == "v2" and guidance_scale > 0:
                    if step_idx == 0:
                        print("V2_BRANCH_ACTIVE", guidance_version, guidance_scale, guidance_projection, flush=True)
                    from utils.tdgm_guidance_v2 import apply_guidance_v2
                    with torch.enable_grad():
                        pos_next, _v2_diag = apply_guidance_v2(
                            ligand_pos=ligand_pos,
                            pos_next=pos_next,
                            eps_pos=eps_pos,
                            at=at,
                            protein_pos=protein_pos,
                            ligand_batch=ligand_batch,
                            protein_batch=protein_batch,
                            atom_type=ligand_atom_type,
                            learned_delta=eps_pos * step_size_pos,
                            progress=progress,
                            step_index=i,
                            guidance_scale=guidance_scale,
                            guidance_projection=guidance_projection,
                            schedule=kwargs.get("v2_schedule", "uniform"),
                            window=(kwargs.get("v2_window_start", 0.5), kwargs.get("v2_window_end", 0.8)),
                            norm_clip=guidance_norm_clip,
                            step_norm=kwargs.get("v2_step_norm", 0.0),
                            rigid=kwargs.get("v2_rigid", False),
                            bond_weight=kwargs.get("v2_bond_weight", 0.0),
                            contact_weight=kwargs.get("v2_contact_weight", 0.0),
                            protein_atom_type=protein_atom_type,
                            trust_alpha=kwargs.get("v2_trust_alpha", 0.0),
                            model_step_norm=float((pos_next - ligand_pos).norm(dim=-1).mean().detach()),
                            lambdas={"ll": lambda_clash, "pl": lambda_pl_clash,
                                     "shell": lambda_pocket, "center": lambda_center},
                            pocket_center=kwargs.get("v2_pocket_center", None),
                            window_place=(kwargs.get("v2_window_place_start", 0.65), kwargs.get("v2_window_place_end", 0.80)),
                            window_repair=(kwargs.get("v2_window_repair_start", 0.80), kwargs.get("v2_window_repair_end", 0.95)),
                            placement_weight=kwargs.get("v2_placement_weight", 1.0),
                            placement_rigid=kwargs.get("v2_placement_rigid", True),
                            center_r0=kwargs.get("v2_center_r0", 2.0),
                        )
                    temporal_active = False
                else:
                    temporal_active = (
                        grad_mode == "projected" and guidance_scale > 0 and
                        temporal_guidance_type != "none" and
                        i >= guidance_start and i <= guidance_end
                    )

                if temporal_active:
                    with torch.enable_grad():
                        pos_guided = pos_next.detach().clone().requires_grad_(True)
                        protein_guided = protein_pos.detach()

                        try:
                            total_E = pos_guided.new_tensor(0.0)
                            geom_E = pos_guided.new_tensor(0.0)
                            attr_E = pos_guided.new_tensor(0.0)
                            bond_E = pos_guided.new_tensor(0.0)
                            lig_clash_E = pos_guided.new_tensor(0.0)
                            pl_clash_E = pos_guided.new_tensor(0.0)

                            if physics_energy_type == "four_term":
                                for graph_idx in range(num_graphs):
                                    lig_mask = ligand_batch == graph_idx
                                    prot_mask = protein_batch == graph_idx
                                    if lig_mask.sum() == 0 or prot_mask.sum() == 0:
                                        continue

                                    x_g = pos_guided[lig_mask]
                                    p_g = protein_guided[prot_mask]

                                    edge_mask = lig_mask[ligand_bond_index[0]] & lig_mask[ligand_bond_index[1]]
                                    if edge_mask.any():
                                        edge_idx = ligand_bond_index[:, edge_mask]
                                        bond_dist = torch.norm(pos_guided[edge_idx[0]] - pos_guided[edge_idx[1]], dim=-1)
                                        e_bond = ((bond_dist - bond_target) ** 2).mean()
                                    else:
                                        e_bond = pos_guided.new_tensor(0.0)

                                    if x_g.size(0) > 1:
                                        lig_dist = torch.cdist(x_g, x_g, p=2)
                                        tri_mask = torch.triu(torch.ones_like(lig_dist, dtype=torch.bool), diagonal=1)
                                        e_ligand_clash = (torch.relu(ligand_clash_cutoff - lig_dist[tri_mask]) ** 2).mean()
                                    else:
                                        e_ligand_clash = pos_guided.new_tensor(0.0)

                                    pl_dist = torch.cdist(x_g, p_g, p=2)
                                    e_pl_clash = (torch.relu(clash_cutoff - pl_dist) ** 2).mean()
                                    e_pocket = -torch.exp(-(pl_dist ** 2) / (2.0 * pocket_sigma ** 2)).mean()

                                    pocket_center = p_g.mean(dim=0, keepdim=True)
                                    lig_center = x_g.mean(dim=0, keepdim=True)
                                    pocket_radius = torch.norm(p_g - pocket_center, dim=-1).mean().clamp(min=1.0)
                                    e_center = (torch.norm(lig_center - pocket_center, dim=-1).squeeze() / pocket_radius) ** 2

                                    if i >= late_start and i <= late_end:
                                        geom_stage = late_geom_boost
                                        attr_stage = late_attr_scale
                                    else:
                                        geom_stage = 1.0
                                        attr_stage = 1.0

                                    geom_term = (
                                        geom_stage * lambda_bond * e_bond +
                                        geom_stage * lambda_clash * e_ligand_clash +
                                        geom_stage * lambda_pl_clash * e_pl_clash
                                    )
                                    attr_term = (
                                        attr_stage * lambda_pocket * e_pocket +
                                        attr_stage * lambda_center * e_center
                                    )
                                    if split_four_term_grad:
                                        geom_E = geom_E + geom_term
                                        attr_E = attr_E + attr_term
                                        if split_geom_components:
                                            bond_E = bond_E + geom_stage * lambda_bond * e_bond
                                            lig_clash_E = lig_clash_E + geom_stage * lambda_clash * e_ligand_clash
                                            pl_clash_E = pl_clash_E + geom_stage * lambda_pl_clash * e_pl_clash
                                    else:
                                        total_E = total_E + geom_term + attr_term

                                if split_four_term_grad:
                                    geom_E = geom_E / max(num_graphs, 1)
                                    attr_E = attr_E / max(num_graphs, 1)
                                    if split_geom_components:
                                        bond_E = bond_E / max(num_graphs, 1)
                                        lig_clash_E = lig_clash_E / max(num_graphs, 1)
                                        pl_clash_E = pl_clash_E / max(num_graphs, 1)
                                else:
                                    total_E = total_E / max(num_graphs, 1)
                            elif temporal_guidance_type in ["legacy", "hard"]:
                                dist = torch.cdist(pos_guided, protein_guided, p=2)
                                clash = torch.relu(clash_cutoff - dist)
                                total_E = (clash ** 2).mean()
                            else:
                                for graph_idx in range(num_graphs):
                                    lig_mask = ligand_batch == graph_idx
                                    prot_mask = protein_batch == graph_idx
                                    if lig_mask.sum() == 0 or prot_mask.sum() == 0:
                                        continue

                                    x_g = pos_guided[lig_mask]
                                    p_g = protein_guided[prot_mask]
                                    dist = torch.cdist(x_g, p_g, p=2)

                                    pocket_center = p_g.mean(dim=0, keepdim=True)
                                    lig_center = x_g.mean(dim=0, keepdim=True)
                                    pocket_radius = torch.norm(p_g - pocket_center, dim=-1).mean().clamp(min=1.0)
                                    center_dist_norm = torch.norm(lig_center - pocket_center, dim=-1).squeeze() / pocket_radius
                                    e_place = center_dist_norm ** 2

                                    contact_soft = torch.sigmoid((contact_max - dist) / 0.35) * torch.sigmoid((dist - contact_min) / 0.35)
                                    contact_per_atom = contact_soft.max(dim=1).values
                                    contact_ratio = contact_per_atom.mean()
                                    e_contact = torch.relu(contact_target_ratio - contact_ratio) ** 2

                                    clash = torch.relu(clash_cutoff - dist)
                                    e_clash = (clash ** 2).mean()
                                    clash_rate = (dist < clash_cutoff).float().mean()

                                    if temporal_guidance_type == "uniform":
                                        w_place, w_contact, w_clash = 1.0, 1.0, 1.0
                                    elif temporal_guidance_type == "reverse":
                                        w_place = 1.0 if (i >= middle_start and i <= middle_end) else 0.0
                                        w_contact = 1.0 if (i >= late_start and i <= late_end) else 0.0
                                        w_clash = 1.0 if (i >= early_start and i <= early_end) else 0.0
                                    else:
                                        w_place = 1.0 if (i >= early_start and i <= early_end) else 0.0
                                        w_contact = 1.0 if (i >= middle_start and i <= middle_end) else 0.0
                                        w_clash = 1.0 if (i >= late_start and i <= late_end) else 0.0

                                    if temporal_guidance_type in ["adaptive", "adaptive_three_stage"]:
                                        w_place = w_place * (1.0 + adaptive_alpha_place * center_dist_norm.detach())
                                        w_contact = w_contact * (1.0 + adaptive_alpha_contact * torch.relu(contact_target_ratio - contact_ratio).detach())
                                        w_clash = w_clash * (1.0 + adaptive_alpha_clash * clash_rate.detach())

                                    total_E = total_E + (
                                        lambda_place * w_place * e_place +
                                        lambda_contact * w_contact * e_contact +
                                        lambda_clash * w_clash * e_clash
                                    )

                                total_E = total_E / max(num_graphs, 1)

                            def _grad_or_zero(energy, retain_graph):
                                if not energy.requires_grad:
                                    return torch.zeros_like(pos_guided)
                                grad_value = torch.autograd.grad(
                                    energy, pos_guided, retain_graph=retain_graph, create_graph=False
                                )[0]
                                return torch.nan_to_num(grad_value, nan=0.0, posinf=0.0, neginf=0.0)

                            def _clip_component(grad_value):
                                if geom_component_norm_clip is None or geom_component_norm_clip <= 0:
                                    return grad_value
                                comp_norm = torch.norm(grad_value).clamp(min=1e-6)
                                if comp_norm > geom_component_norm_clip:
                                    grad_value = grad_value * (geom_component_norm_clip / comp_norm)
                                return grad_value

                            if split_four_term_grad and physics_energy_type == "four_term":
                                if split_geom_components:
                                    grad_bond = _clip_component(_grad_or_zero(bond_E, True))
                                    grad_lig_clash = _clip_component(_grad_or_zero(lig_clash_E, True))
                                    grad_pl_clash = _clip_component(_grad_or_zero(pl_clash_E, True))
                                    grad_geom = grad_bond + ligand_clash_grad_boost * grad_lig_clash + grad_pl_clash
                                else:
                                    grad_geom = _grad_or_zero(geom_E, True)
                                grad_attr = _grad_or_zero(attr_E, False)
                                grad = grad_attr
                            else:
                                grad_geom = None
                                grad = torch.autograd.grad(total_E, pos_guided, retain_graph=False, create_graph=False)[0]
                                grad = torch.nan_to_num(grad, nan=0.0, posinf=0.0, neginf=0.0)

                            # Optional direction alignment. This keeps the energy magnitude from
                            # total_E but constrains the update direction to a pocket interaction
                            # field. ``nearest`` reproduces the original nearest-protein-atom
                            # direction; ``vina_like`` uses a soft contact shell plus short-range
                            # repulsion to better approximate docking interaction directions.
                            if guidance_projection is not None and guidance_projection != "none" and (not split_four_term_grad or physics_energy_type != "four_term" or torch.norm(grad) > 0):
                                proj_direction = torch.zeros_like(grad)
                                for graph_idx in range(num_graphs):
                                    lig_mask = ligand_batch == graph_idx
                                    prot_mask = protein_batch == graph_idx
                                    if lig_mask.sum() == 0 or prot_mask.sum() == 0:
                                        continue
                                    x_g = pos_guided[lig_mask].unsqueeze(0)
                                    p_g = protein_guided[prot_mask].unsqueeze(0)
                                    if guidance_projection == "nearest":
                                        direction_g = get_projection_direction_nn(x_g, p_g)[0]
                                    elif guidance_projection in ["interaction_field", "vina_like"]:
                                        direction_g = get_projection_direction_interaction_field(
                                            x_g, p_g,
                                            contact_min=vina_direction_contact_min,
                                            contact_max=vina_direction_contact_max,
                                            sigma=vina_direction_sigma,
                                            clash_cutoff=vina_direction_clash_cutoff,
                                        )[0]
                                    elif guidance_projection == "docking_score":
                                        lig_type_g = ligand_atom_type[lig_mask].detach().unsqueeze(0)
                                        prot_type_g = protein_atom_type[prot_mask].detach().unsqueeze(0)
                                        direction_g = get_projection_direction_docking_score(
                                            x_g, p_g,
                                            ligand_atom_type=lig_type_g,
                                            protein_atom_type=prot_type_g,
                                            repulsion_cutoff=vina_direction_clash_cutoff,
                                            contact_min=vina_direction_contact_min,
                                            contact_max=vina_direction_contact_max,
                                        )[0]
                                    elif guidance_projection in ["mixed", "mixed_stage"]:
                                        lig_type_g = ligand_atom_type[lig_mask].detach().unsqueeze(0)
                                        prot_type_g = protein_atom_type[prot_mask].detach().unsqueeze(0)
                                        direction_int = get_projection_direction_interaction_field(
                                            x_g, p_g,
                                            contact_min=vina_direction_contact_min,
                                            contact_max=vina_direction_contact_max,
                                            sigma=vina_direction_sigma,
                                            clash_cutoff=vina_direction_clash_cutoff,
                                        )[0]
                                        direction_dock = get_projection_direction_docking_score(
                                            x_g, p_g,
                                            ligand_atom_type=lig_type_g,
                                            protein_atom_type=prot_type_g,
                                            repulsion_cutoff=vina_direction_clash_cutoff,
                                            contact_min=vina_direction_contact_min,
                                            contact_max=vina_direction_contact_max,
                                        )[0]
                                        if guidance_projection == "mixed_stage":
                                            if i >= early_start and i <= early_end:
                                                alpha_g = mix_alpha_early
                                            elif i >= middle_start and i <= middle_end:
                                                alpha_g = mix_alpha_middle
                                            elif i >= late_start and i <= late_end:
                                                alpha_g = mix_alpha_late
                                            else:
                                                alpha_g = mix_alpha
                                        else:
                                            alpha_g = mix_alpha
                                        direction_g = alpha_g * direction_int + (1.0 - alpha_g) * direction_dock
                                        direction_g = direction_g / (torch.norm(direction_g, dim=-1, keepdim=True) + 1e-8)
                                    else:
                                        raise ValueError(f"Unknown guidance_projection: {guidance_projection}")
                                    proj_direction[lig_mask] = direction_g
                                direction_norm = torch.norm(proj_direction, dim=-1, keepdim=True).clamp(min=1e-8)
                                proj_direction = proj_direction / direction_norm
                                grad = torch.sum(grad * proj_direction, dim=-1, keepdim=True) * proj_direction

                            if split_four_term_grad and physics_energy_type == "four_term":
                                grad = grad + grad_geom

                            # Preserve temporal/adaptive weight magnitudes. The previous per-atom
                            # unit normalization made adaptive weights nearly ineffective.
                            grad_global_norm = torch.norm(grad).clamp(min=1e-6)
                            if guidance_norm_clip is not None and guidance_norm_clip > 0 and grad_global_norm > guidance_norm_clip:
                                grad = grad * (guidance_norm_clip / grad_global_norm)

                            pos_next = pos_next - guidance_scale * grad.detach()

                        except Exception as e:
                            if i == guidance_end:
                                print("[WARNING] temporal guidance failed once:", str(e))


                # Soft atom-type prior to reduce hetero-atom drift caused by coordinate guidance.
                # Ligand element order from utils/transforms.py:
                # [H, C, N, O, F, P, S, Cl] = [0, 1, 2, 3, 4, 5, 6, 7]
                atom_prior_scale = kwargs.get("atom_prior_scale", 0.0)
                prior_mode = kwargs.get("prior_mode", "heuristic")
                prior_bias = kwargs.get("prior_bias", None)
                if atom_prior_scale > 0 and atom_next.size(-1) >= 8 and prior_mode != "none":
                    if prior_mode == "train_log" and prior_bias is not None:
                        _pb = torch.zeros_like(atom_next)
                        _pb[:, :8] = torch.tensor(prior_bias, device=atom_next.device, dtype=atom_next.dtype)
                        atom_next = atom_next + atom_prior_scale * _pb
                    elif prior_mode == "heuristic":
                        atom_prior_bias = torch.zeros_like(atom_next)
                        atom_prior_bias[:, 1] += 0.000  # C: no direct encouragement
                        atom_prior_bias[:, 2] -= 0.010  # N
                        atom_prior_bias[:, 3] -= 0.012  # O
                        atom_prior_bias[:, 4] -= 0.015  # F
                        atom_prior_bias[:, 5] -= 0.040  # P
                        atom_prior_bias[:, 6] -= 0.025  # S
                        atom_prior_bias[:, 7] -= 0.012  # Cl
                        atom_next = atom_next + atom_prior_scale * atom_prior_bias

                ligand_pos = pos_next
                ligand_atom_type = atom_next

                if torch.isnan(ligand_pos).any():
                    print('NaN detected. Please restart.')
                    print(node_eq_local)
                    print(node_eq_global)
                    raise FloatingPointError()
                # ligand_pos = center_pos(ligand_pos, ligand_batch)
                ligand_pos, protein_pos = center_pos_pl(ligand_pos, protein_pos, ligand_batch, protein_batch)
                if clip_pos is not None:
                    ligand_pos = torch.clamp(ligand_pos, min=-clip_pos, max=clip_pos)
                pos_traj.append(ligand_pos.clone().cpu())
                atom_traj.append(ligand_atom_type.clone().cpu())
        protein_final = scatter_mean(protein_pos, protein_batch, dim=0)
        protein_pos = protein_pos + (protein_com - protein_final)[protein_batch]
        ligand_pos = ligand_pos + (protein_com - protein_final)[ligand_batch]
        # atom_type = torch.cat([atom_type[:,:-1]*4,atom_type[:,-1:]*10], dim=1)
        return ligand_pos, pos_traj, ligand_atom_type, atom_traj

    # for lead optimization
    def inpainting_sample(self, ligand_atom_type, ligand_pos_init, ligand_bond_index, ligand_bond_type, ligand_num_node,
                          ligand_batch, frag_mask, protein_atom_type, protein_pos,
                          protein_backbone_mask, protein_batch, num_graphs, context, extend_order, extend_radius=True,
                          n_steps=100, step_lr=0.0000010, clip=1000, clip_local=None, clip_pos=None, is_sidechain=None,
                          global_start_sigma=float('inf'), local_start_sigma=float('inf'), w_global_pos=0.2,
                          w_global_node=0.2, w_local_pos=0.2, w_local_node=0.2, w_reg=1.0, **kwargs):

        def compute_alpha(beta, t):
            beta = torch.cat([torch.zeros(1).to(beta.device), beta], dim=0)
            a = (1 - beta).cumprod(dim=0).index_select(0, t + 1)  # .view(-1, 1, 1, 1)
            return a

        sigmas = (1.0 - self.alphas).sqrt() / self.alphas.sqrt()
        pos_traj = []
        atom_traj = []

        with torch.no_grad():
            skip = self.num_timesteps // n_steps
            seq = range(0, self.num_timesteps, skip)

            ## to test sampling with less intermediate diffusion steps
            # n_steps: the num of steps
            # seq = range(self.num_timesteps-n_steps, self.num_timesteps)
            seq_next = [-1] + list(seq[:-1])

            linker_mask = ~frag_mask
            frag_pos = ligand_pos_init[frag_mask, :]
            ligand_pos = ligand_pos_init
            linker_pos = ligand_pos_init[linker_mask, :]

            frag_batch = ligand_batch[frag_mask]
            
            protein_pos_ori = protein_pos
            protein_com = scatter_mean(protein_pos, protein_batch, dim=0)
            # ligand_pos = ligand_pos_init + protein_com[ligand_batch] #important

            # subtract the center of mass of the pocket (COM)
            ligand_pos, protein_pos = center_pos_lp(ligand_pos, protein_pos, ligand_batch, protein_batch) #important
            # frag_pos = ligand_pos[frag_mask, :]
            # Recover the linker postion
            ligand_pos[linker_mask] = linker_pos #important
            original_atom_type = ligand_atom_type.clone()

            # VAE noise
            # vae_noise = torch.zeros_like(ligand_atom_type).uniform_(-1, +1)
            # vae_noise = torch.randn_like(atom_type)
            # vae_noise = torch.clamp(torch.randn_like(atom_type), min=-3, max=3)
            # vae_noise = torch.normal(0,3,size=(atom_type.size())).to(atom_type.device)

            '''
            Protein embedding
            '''
            protein_ctx = self.protein_encoder(
                node_attr=protein_atom_type,
                pos=protein_pos,
                batch=protein_batch,
            )
            # protein_ctx = scatter_mean(protein_ctx, protein_batch, dim=0)
            # protein_ctx = protein_ctx.index_select(0, ligand_batch)

            '''
            Atom numbers embedding
            '''
            num_node_ctx = None
            if 'atom_num_emb' not in self.__dict__.keys():
                self.atom_num_emb = False
            if self.atom_num_emb:
                nonlinearity = nn.ReLU()
                nemb = get_num_embedding(ligand_num_node, self.config.hidden_dim)
                nemb = self.nemb.dense[0](nemb)
                nemb = nonlinearity(nemb)
                nemb = self.nemb.dense[1](nemb)
                nemb = self.nemb_proj(nonlinearity(nemb))  # (G, dim)
                num_node_ctx = nemb.index_select(0, ligand_batch)

            # linker_pos = ligand_pos_init[linker_mask,:]
            # linker_atom = ligand_atom_type[linker_mask,:]
            # original_atom_type = ligand_atom_type
            ligand_pos_ori = ligand_pos.clone()
            for i, j in tqdm(zip(reversed(seq), reversed(seq_next)), desc='sample'):
                t = torch.full(size=(num_graphs,), fill_value=i, dtype=torch.long, device=ligand_pos.device)
                b = self.betas
                at = compute_alpha(b, t[0].long())

                pos_noise = torch.randn(size=ligand_pos[frag_mask, :].size(), device=ligand_pos.device)
                atom_noise = torch.randn(size=ligand_atom_type[frag_mask, :].size(), device=ligand_atom_type.device)
                mask = 1 - (t[0] == 0).float()

                # linker_pos = ligand_pos
                frag_pos = ligand_pos[frag_mask, :] #important
                frag_atom_type = ligand_atom_type[frag_mask, :] #important

                # # fix the atom type
                # frag_pos_perturbed = frag_pos + pos_noise * (1.0 - at).sqrt() / at.sqrt() * mask #important
                # # ligand_pos = torch.cat([linker_pos_perturbed,ligand_pos[~linker_mask,:]])
                # ligand_pos[frag_mask] = frag_pos_perturbed #important

                # ligand_atom_type = torch.cat([linker_atom_perturbed,ligand_atom_type[~linker_mask,:]])
                frag_atom_perturbed = at.sqrt() * frag_atom_type + (1.0 - at).sqrt() * atom_noise * mask
                ligand_atom_type[frag_mask] = frag_atom_perturbed
                # ligand_pos,protein_pos = center_pos_pl(ligand_pos, protein_pos, ligand_batch, protein_batch)
                net_out = self.net(
                    ligand_atom_type=ligand_atom_type,
                    ligand_pos=ligand_pos,
                    ligand_bond_index=ligand_bond_index,
                    ligand_bond_type=ligand_bond_type,
                    ligand_batch=ligand_batch,
                    protein_embeddings=protein_ctx,
                    time_step=t,
                    num_node_ctx=num_node_ctx,
                    protein_atom_feature=protein_atom_type[:, :10],
                    protein_pos=protein_pos,
                    protein_backbone_mask=protein_backbone_mask,
                    protein_batch=protein_batch,
                    return_edges=True,
                    extend_order=extend_order,
                    extend_radius=extend_radius,
                    is_sidechain=is_sidechain,
                    property_context=context,
                    vae_noise=None,
                )  # (E_global, 1), (E_local, 1)
                if self.vae_context:
                    pos_eq_global, pos_eq_local, node_score_global, node_score_local, edge_index, edge_type, edge_length, local_edge_mask = net_out[
                                                                                                                                            :-1]
                else:
                    pos_eq_global, pos_eq_local, node_score_global, node_score_local, edge_index, edge_type, edge_length, local_edge_mask = net_out
                # Local float('inf')

                # local_start_sigma = random.uniform(0.1,1)
                if sigmas[i] < local_start_sigma:
                    node_eq_local = pos_eq_local
                    if clip_local is not None:
                        node_eq_local = clip_norm(node_eq_local, limit=clip_local)
                else:
                    node_eq_local = 0
                    node_score_local = 0

                # Global
                if sigmas[i] < global_start_sigma:
                    node_eq_global = pos_eq_global
                    node_eq_global = clip_norm(node_eq_global, limit=clip)
                else:
                    node_eq_global = 0
                    node_score_global = 0
                # Sum
                eps_pos = w_local_pos * node_eq_local + w_global_pos * node_eq_global  # + eps_pos_reg * w_reg
                eps_node = w_local_node * node_score_local + w_global_node * node_score_global
                # eps_pos = 3 * node_eq_local + 1 * node_eq_global  # + eps_pos_reg * w_reg
                # eps_node = 1 * node_score_local + 1 * node_score_global
                # Update

                sampling_type = kwargs.get("sampling_type", 'ddpm_noisy')  # types: generalized, ddpm_noisy, ld

                noise = torch.randn_like(ligand_pos)
                noise_node = torch.randn_like(ligand_atom_type)  # center_pos(torch.randn_like(pos), batch)

                t = t[0]
                next_t = (torch.ones(1) * j).to(ligand_pos.device)
                # at = compute_alpha(b, t.long())
                at_next = compute_alpha(b, next_t.long())
                if sampling_type == 'generalized' or sampling_type == 'ddpm_noisy':
                    if sampling_type == 'generalized':
                        eta = kwargs.get("eta", 1.)
                        et = -eps_pos

                        c1 = eta * ((1 - at / at_next) * (1 - at_next) / (1 - at)).sqrt()
                        c2 = ((1 - at_next) - c1 ** 2).sqrt()

                        step_size_pos_ld = step_lr * (sigmas[i] / 0.01) ** 2 / sigmas[i]
                        step_size_pos_generalized = 3 * ((1 - at).sqrt() / at.sqrt() - c2 / at_next.sqrt())
                        step_size_pos = step_size_pos_ld if step_size_pos_ld < step_size_pos_generalized else step_size_pos_generalized

                        step_size_noise_ld = torch.sqrt((step_lr * (sigmas[i] / 0.01) ** 2) * 2)
                        step_size_noise_generalized = 5 * (c1 / at_next.sqrt())
                        step_size_noise = step_size_noise_ld if step_size_noise_ld < step_size_noise_generalized else step_size_noise_generalized

                        # w = 1+2 * i/self.num_timesteps
                        w = 1

                        eps_node = eps_node / (1 - at).sqrt()
                        pos_next = ligand_pos - et * step_size_pos + w * noise * step_size_noise
                        atom_next = ligand_atom_type - eps_node * step_size_pos + w * noise_node * step_size_noise
                    elif sampling_type == 'ddpm_noisy':
                        atm1 = at_next
                        beta_t = 1 - at / atm1
                        e = -eps_pos
                        # pos0_from_e = (1.0 / at).sqrt() * ligand_pos - (1.0 / at - 1).sqrt() * e
                        # pos0_from_e = 1 * ligand_pos - (1.0 / at - 1).sqrt() * e
                        # mean_eps = (
                        #     (atm1.sqrt() * beta_t) * pos0_from_e + ((1 - beta_t).sqrt() * (1 - atm1)) * ligand_pos
                        # ) / (1.0 - at)
                        # mean = mean_eps
                        # mean = pos-beta_t/(1-at).sqrt()*e
                        mean = (ligand_pos - beta_t * e) / (1 - beta_t).sqrt()
                        mask = 1 - (t == 0).float()
                        logvar = beta_t.log()
                        pos_next = mean + mask * torch.exp(
                            0.5 * logvar) * noise  # torch.exp(0.5 * logvar) = σ pos_next = μ+z*σ

                        e = eps_node
                        node0_from_e = (1.0 / at).sqrt() * ligand_atom_type - (1.0 / at - 1).sqrt() * e
                        mean_eps = (
                                           (atm1.sqrt() * beta_t) * node0_from_e + (
                                           (1 - beta_t).sqrt() * (1 - atm1)) * ligand_atom_type
                                   ) / (1.0 - at)
                        mean = mean_eps
                        mask = 1 - (t == 0).float()
                        logvar = beta_t.log()
                        atom_next = mean + mask * torch.exp(
                            0.5 * logvar) * noise_node  # torch.exp(0.5 * logvar) = σ pos_next = μ+z*σ
                elif sampling_type == 'ld':
                    step_size = step_lr * (sigmas[i] / 0.01) ** 2
                    pos_next = ligand_pos + step_size * eps_pos / sigmas[i] + noise * torch.sqrt(step_size * 2)
                    eps_node = eps_node / (1 - at).sqrt()
                    atom_next = ligand_atom_type - step_size * eps_node / sigmas[i] + noise_node * torch.sqrt(
                        step_size * 2)
                else:
                    raise ValueError('Unknown sampling type, it should be one of [generalized, ddpm_noisy, ld]')

                ligand_pos = pos_next #important
                ligand_atom_type = atom_next

                if torch.isnan(ligand_pos).any():
                    print('NaN detected. Please restart.')
                    print(node_eq_local)
                    print(node_eq_global)
                    raise FloatingPointError()
                # ligand_pos = center_pos(ligand_pos, ligand_batch) 
                # ligand_pos = torch.cat([linker_pos,ligand_pos[~linker_mask,:]])
                ligand_pos[frag_mask] = frag_pos #important
                # ligand_pos = ligand_pos_ori
                # ligand_atom_type = torch.cat([linker_atom_type,ligand_atom_type[~linker_mask,:]])
                ligand_atom_type[frag_mask] = frag_atom_type #important
                # ligand_atom_type = original_atom_type.clone() #fix the atom type
                ligand_pos, protein_pos = center_pos_pl(ligand_pos, protein_pos, ligand_batch, protein_batch) #important
                # ligand_pos = torch.cat([linker_pos,ligand_pos[~linker_mask,:]])
                # ligand_atom_type = torch.cat([linker_atom,ligand_atom_type[~linker_mask,:]])
                if clip_pos is not None:
                    ligand_pos = torch.clamp(ligand_pos, min=-clip_pos, max=clip_pos)

                protein_t = scatter_mean(protein_pos, protein_batch, dim=0)
                move_dist = protein_com - protein_t
                ligand_pos_fix = ligand_pos + move_dist[ligand_batch]
                pos_traj.append(ligand_pos_fix.clone().cpu())
                atom_traj.append(ligand_atom_type.clone().cpu())
        protein_final = scatter_mean(protein_pos, protein_batch, dim=0)
        # protein_final = protein_pos
        protein_pos = protein_pos + (protein_com - protein_final)[protein_batch]
        ligand_pos = ligand_pos + (protein_com - protein_final)[ligand_batch] #important
        print(torch.equal(protein_pos_ori, protein_pos))
        # ligand_pos = ligand_pos_init
        # ligand_pos = torch.cat([linker_pos,ligand_pos[~linker_mask,:]])

        # atom_type = torch.cat([atom_type[:,:-1]*4,atom_type[:,-1:]*10], dim=1)
        return ligand_pos, pos_traj, ligand_atom_type, atom_traj

    # for linker sample    
    def linker_sample(self, ligand_atom_type, ligand_pos_init, ligand_bond_index, ligand_bond_type, ligand_num_node,
                          ligand_batch, frag_mask, protein_atom_type, protein_pos,
                          protein_backbone_mask, protein_batch, num_graphs, context, extend_order, extend_radius=True,
                          n_steps=100, step_lr=0.0000010, clip=1000, clip_local=None, clip_pos=None, is_sidechain=None,
                          global_start_sigma=float('inf'), local_start_sigma=float('inf'), w_global_pos=0.2,
                          w_global_node=0.2, w_local_pos=0.2, w_local_node=0.2, w_reg=1.0, **kwargs):

        def compute_alpha(beta, t):
            beta = torch.cat([torch.zeros(1).to(beta.device), beta], dim=0)
            a = (1 - beta).cumprod(dim=0).index_select(0, t + 1)  # .view(-1, 1, 1, 1)
            return a

        sigmas = (1.0 - self.alphas).sqrt() / self.alphas.sqrt()
        pos_traj = []
        atom_traj = []

        with torch.no_grad():
            skip = self.num_timesteps // n_steps
            seq = range(0, self.num_timesteps, skip)

            ## to test sampling with less intermediate diffusion steps
            # n_steps: the num of steps
            # seq = range(self.num_timesteps-n_steps, self.num_timesteps)
            seq_next = [-1] + list(seq[:-1])

            linker_mask = ~frag_mask
            frag_pos = ligand_pos_init[frag_mask, :]
            ligand_pos = ligand_pos_init
            linker_pos = ligand_pos_init[linker_mask, :]

            frag_batch = ligand_batch[frag_mask]
            
            protein_pos_ori = protein_pos
            protein_com = scatter_mean(protein_pos, protein_batch, dim=0)

            # subtract the center of mass of the pocket (COM)
            ligand_pos, protein_pos = center_pos_lp(ligand_pos, protein_pos, ligand_batch, protein_batch) #important
            frag_pos = ligand_pos[frag_mask, :]
            # Recover the linker postion
            ligand_pos[linker_mask] = linker_pos #important

            # VAE noise
            vae_noise = torch.zeros_like(ligand_atom_type).uniform_(-1, +1)
            # vae_noise = torch.randn_like(atom_type)
            # vae_noise = torch.clamp(torch.randn_like(atom_type), min=-3, max=3)
            # vae_noise = torch.normal(0,3,size=(atom_type.size())).to(atom_type.device)

            '''
            Protein embedding
            '''
            protein_ctx = self.protein_encoder(
                node_attr=protein_atom_type,
                pos=protein_pos,
                batch=protein_batch,
            )
            # protein_ctx = scatter_mean(protein_ctx, protein_batch, dim=0)
            # protein_ctx = protein_ctx.index_select(0, ligand_batch)

            '''
            Atom numbers embedding
            '''
            num_node_ctx = None
            if 'atom_num_emb' not in self.__dict__.keys():
                self.atom_num_emb = False
            if self.atom_num_emb:
                nonlinearity = nn.ReLU()
                nemb = get_num_embedding(ligand_num_node, self.config.hidden_dim)
                nemb = self.nemb.dense[0](nemb)
                nemb = nonlinearity(nemb)
                nemb = self.nemb.dense[1](nemb)
                nemb = self.nemb_proj(nonlinearity(nemb))  # (G, dim)
                num_node_ctx = nemb.index_select(0, ligand_batch)

            # linker_pos = ligand_pos_init[linker_mask,:]
            # linker_atom = ligand_atom_type[linker_mask,:]
            for i, j in tqdm(zip(reversed(seq), reversed(seq_next)), desc='sample'):
                t = torch.full(size=(num_graphs,), fill_value=i, dtype=torch.long, device=ligand_pos.device)
                b = self.betas
                at = compute_alpha(b, t[0].long())

                pos_noise = torch.randn(size=ligand_pos[frag_mask, :].size(), device=ligand_pos.device)
                atom_noise = torch.randn(size=ligand_atom_type[frag_mask, :].size(), device=ligand_atom_type.device)
                mask = 1 - (t[0] == 0).float()

                frag_atom_type = ligand_atom_type[frag_mask,:]
                frag_pos = ligand_pos[frag_mask, :]
                net_out = self.net(
                    ligand_atom_type=ligand_atom_type,
                    ligand_pos=ligand_pos,
                    ligand_bond_index=ligand_bond_index,
                    ligand_bond_type=ligand_bond_type,
                    ligand_batch=ligand_batch,
                    protein_embeddings=protein_ctx,
                    time_step=t,
                    num_node_ctx=num_node_ctx,
                    protein_atom_feature=protein_atom_type[:, :10],
                    protein_pos=protein_pos,
                    protein_backbone_mask=protein_backbone_mask,
                    protein_batch=protein_batch,
                    return_edges=True,
                    extend_order=extend_order,
                    extend_radius=extend_radius,
                    is_sidechain=is_sidechain,
                    property_context=context,
                    vae_noise=None,
                    linker_mask=linker_mask
                )  # (E_global, 1), (E_local, 1)
                if self.vae_context:
                    pos_eq_global, pos_eq_local, node_score_global, node_score_local, edge_index, edge_type, edge_length, local_edge_mask = net_out[
                                                                                                                                            :-1]
                else:
                    pos_eq_global, pos_eq_local, node_score_global, node_score_local, edge_index, edge_type, edge_length, local_edge_mask = net_out
                # Local float('inf')

                # local_start_sigma = random.uniform(0.1,1)
                if sigmas[i] < local_start_sigma:
                    node_eq_local = pos_eq_local
                    if clip_local is not None:
                        node_eq_local = clip_norm(node_eq_local, limit=clip_local)
                else:
                    node_eq_local = 0
                    node_score_local = 0

                # Global
                if sigmas[i] < global_start_sigma:
                    node_eq_global = pos_eq_global
                    node_eq_global = clip_norm(node_eq_global, limit=clip)
                else:
                    node_eq_global = 0
                    node_score_global = 0
                # Sum
                eps_pos = w_local_pos * node_eq_local + w_global_pos * node_eq_global  # + eps_pos_reg * w_reg
                eps_node = w_local_node * node_score_local + w_global_node * node_score_global
                # eps_pos = 3 * node_eq_local + 1 * node_eq_global  # + eps_pos_reg * w_reg
                # eps_node = 1 * node_score_local + 1 * node_score_global
                # Update

                sampling_type = kwargs.get("sampling_type", 'ddpm_noisy')  # types: generalized, ddpm_noisy, ld

                noise = torch.randn_like(ligand_pos)
                noise_node = torch.randn_like(ligand_atom_type)  # center_pos(torch.randn_like(pos), batch)

                t = t[0]
                next_t = (torch.ones(1) * j).to(ligand_pos.device)
                # at = compute_alpha(b, t.long())
                at_next = compute_alpha(b, next_t.long())
                if sampling_type == 'generalized' or sampling_type == 'ddpm_noisy':
                    if sampling_type == 'generalized':
                        eta = kwargs.get("eta", 1.)
                        et = -eps_pos

                        c1 = eta * ((1 - at / at_next) * (1 - at_next) / (1 - at)).sqrt()
                        c2 = ((1 - at_next) - c1 ** 2).sqrt()

                        step_size_pos_ld = step_lr * (sigmas[i] / 0.01) ** 2 / sigmas[i]
                        step_size_pos_generalized = 3 * ((1 - at).sqrt() / at.sqrt() - c2 / at_next.sqrt())
                        step_size_pos = step_size_pos_ld if step_size_pos_ld < step_size_pos_generalized else step_size_pos_generalized

                        step_size_noise_ld = torch.sqrt((step_lr * (sigmas[i] / 0.01) ** 2) * 2)
                        step_size_noise_generalized = 5 * (c1 / at_next.sqrt())
                        step_size_noise = step_size_noise_ld if step_size_noise_ld < step_size_noise_generalized else step_size_noise_generalized

                        # w = 1+2 * i/self.num_timesteps
                        w = 1

                        eps_node = eps_node / (1 - at).sqrt()
                        pos_next = ligand_pos - et * step_size_pos + w * noise * step_size_noise
                        atom_next = ligand_atom_type - eps_node * step_size_pos + w * noise_node * step_size_noise
                    elif sampling_type == 'ddpm_noisy':
                        atm1 = at_next
                        beta_t = 1 - at / atm1
                        e = -eps_pos
                        # pos0_from_e = (1.0 / at).sqrt() * ligand_pos - (1.0 / at - 1).sqrt() * e
                        # pos0_from_e = 1 * ligand_pos - (1.0 / at - 1).sqrt() * e
                        # mean_eps = (
                        #     (atm1.sqrt() * beta_t) * pos0_from_e + ((1 - beta_t).sqrt() * (1 - atm1)) * ligand_pos
                        # ) / (1.0 - at)
                        # mean = mean_eps
                        # mean = pos-beta_t/(1-at).sqrt()*e
                        mean = (ligand_pos - beta_t * e) / (1 - beta_t).sqrt()
                        mask = 1 - (t == 0).float()
                        logvar = beta_t.log()
                        pos_next = mean + mask * torch.exp(
                            0.5 * logvar) * noise  # torch.exp(0.5 * logvar) = σ pos_next = μ+z*σ

                        e = eps_node
                        node0_from_e = (1.0 / at).sqrt() * ligand_atom_type - (1.0 / at - 1).sqrt() * e
                        mean_eps = (
                                           (atm1.sqrt() * beta_t) * node0_from_e + (
                                           (1 - beta_t).sqrt() * (1 - atm1)) * ligand_atom_type
                                   ) / (1.0 - at)
                        mean = mean_eps
                        mask = 1 - (t == 0).float()
                        logvar = beta_t.log()
                        atom_next = mean + mask * torch.exp(
                            0.5 * logvar) * noise_node  # torch.exp(0.5 * logvar) = σ pos_next = μ+z*σ
                elif sampling_type == 'ld':
                    step_size = step_lr * (sigmas[i] / 0.01) ** 2
                    pos_next = ligand_pos + step_size * eps_pos / sigmas[i] + noise * torch.sqrt(step_size * 2)
                    eps_node = eps_node / (1 - at).sqrt()
                    atom_next = ligand_atom_type - step_size * eps_node / sigmas[i] + noise_node * torch.sqrt(
                        step_size * 2)
                else:
                    raise ValueError('Unknown sampling type, it should be one of [generalized, ddpm_noisy, ld]')

                ligand_pos = pos_next #important
                ligand_atom_type = atom_next

                if torch.isnan(ligand_pos).any():
                    print('NaN detected. Please restart.')
                    print(node_eq_local)
                    print(node_eq_global)
                    raise FloatingPointError()
                # ligand_pos = center_pos(ligand_pos, ligand_batch) 
                # ligand_pos = torch.cat([linker_pos,ligand_pos[~linker_mask,:]])
                ligand_pos[frag_mask] = frag_pos #important
                # ligand_atom_type = torch.cat([linker_atom_type,ligand_atom_type[~linker_mask,:]])
                ligand_atom_type[frag_mask] = frag_atom_type

                ligand_pos, protein_pos = center_pos_pl(ligand_pos, protein_pos, ligand_batch, protein_batch) #important
                # ligand_pos = torch.cat([linker_pos,ligand_pos[~linker_mask,:]])
                # ligand_atom_type = torch.cat([linker_atom,ligand_atom_type[~linker_mask,:]])
                if clip_pos is not None:
                    ligand_pos = torch.clamp(ligand_pos, min=-clip_pos, max=clip_pos)

                protein_t = scatter_mean(protein_pos, protein_batch, dim=0)
                move_dist = protein_com - protein_t
                ligand_pos_fix = ligand_pos + move_dist[ligand_batch]
                pos_traj.append(ligand_pos_fix.clone().cpu())
                atom_traj.append(ligand_atom_type.clone().cpu())
        protein_final = scatter_mean(protein_pos, protein_batch, dim=0)
        # protein_final = protein_pos
        protein_pos = protein_pos + (protein_com - protein_final)[protein_batch]

        ligand_pos = ligand_pos + (protein_com - protein_final)[ligand_batch] #important
        ligand_pos = ligand_pos
        # ligand_pos = torch.cat([linker_pos,ligand_pos[~linker_mask,:]])

        # atom_type = torch.cat([atom_type[:,:-1]*4,atom_type[:,-1:]*10], dim=1)
        return ligand_pos, pos_traj, ligand_atom_type, atom_traj


def is_bond(edge_type):
    return torch.logical_and(edge_type < len(BOND_TYPES), edge_type > 0)


def is_angle_edge(edge_type):
    return edge_type == len(BOND_TYPES) + 1 - 1


def is_dihedral_edge(edge_type):
    return edge_type == len(BOND_TYPES) + 2 - 1


def is_radius_edge(edge_type):
    return edge_type == 0


# def is_radius_edge(edge_type):
#     return edge_type == 0

def is_local_edge(edge_type):
    return edge_type > 0
    # return edge_type == 0


def is_train_edge(edge_index, is_sidechain):
    if is_sidechain is None:
        return torch.ones(edge_index.size(1), device=edge_index.device).bool()
    else:
        is_sidechain = is_sidechain.bool()
        return torch.logical_or(is_sidechain[edge_index[0]], is_sidechain[edge_index[1]])


def regularize_bond_length(edge_type, edge_length, rng=5.0):
    mask = is_bond(edge_type).float().reshape(-1, 1)
    d = -torch.clamp(edge_length - rng, min=0.0, max=float('inf')) * mask
    return d


def center_pos(pos, batch):
    pos_center = pos - scatter_mean(pos, batch, dim=0)[batch]
    return pos_center


def center_pos_pl(ligand_pos, pocket_pos, ligand_batch, pocket_batch):
    ligand_pos_center = ligand_pos - scatter_mean(ligand_pos, ligand_batch, dim=0)[ligand_batch]
    pocket_pos_center = pocket_pos - scatter_mean(ligand_pos, ligand_batch, dim=0)[pocket_batch]
    return ligand_pos_center, pocket_pos_center

def center_pos_lp(ligand_pos, pocket_pos, ligand_batch, pocket_batch):
    ligand_pos_center = ligand_pos - scatter_mean(pocket_pos, pocket_batch, dim=0)[ligand_batch]
    pocket_pos_center = pocket_pos - scatter_mean(pocket_pos, pocket_batch, dim=0)[pocket_batch]
    return ligand_pos_center, pocket_pos_center

def clip_norm(vec, limit, p=2):
    norm = torch.norm(vec, dim=-1, p=2, keepdim=True)
    denom = torch.where(norm > limit, limit / norm, torch.ones_like(norm))
    return vec * denom
