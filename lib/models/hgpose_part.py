from __future__ import absolute_import, division, print_function

import logging
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from timm.models.layers import DropPath, trunc_normal_
from torch_scatter import scatter_add

from .pose_hrnet import PoseHighResolutionNet

BN_MOMENTUM = 0.1
logger = logging.getLogger(__name__)


# K-Medoids clustering
def pairwise_distance(data1, data2, metric='euclidean',
                      self_nearest=True, all_negative=False, p=2.0):
    """
    Args:
        data1: Tensor of shape [N1, D] or [B, N1, D]
        data2: Tensor of shape [N2, D] or [B, N2, D]
        metric: 'euclidean' or 'cosine'
        self_nearest: If True, suppress self-distance on the diagonal (for data1==data2).
        all_negative: If True, shift distances to be negative (useful for some initializations).
        p: norm order for Euclidean distance in torch.cdist.
    """
    if metric == 'euclidean':
        dis = torch.cdist(data1, data2, p=p)

    elif metric == 'cosine':
        A_norm = data1 / (data1.norm(dim=-1, keepdim=True) + 1e-6)
        B_norm = data2 / (data2.norm(dim=-1, keepdim=True) + 1e-6)
        if data1.ndim == 3:
            dis = 1.0 - torch.bmm(A_norm, B_norm.transpose(-2, -1))
        else:
            dis = 1.0 - torch.matmul(A_norm, B_norm.transpose(-2, -1))

    else:
        raise NotImplementedError("{} metric is not implemented".format(metric))

    if all_negative:
        dis = dis - torch.max(dis) - 1.0

    if self_nearest:
        diag = torch.arange(dis.shape[-1], device=dis.device, dtype=torch.long)
        dis[..., diag, diag] -= 1.0

    return dis


def KKZ_init(X, distance_matrix, K, batch=False):
    """
    Args:
        X: features, [N, D] or [B, N, D]
        distance_matrix: pairwise distance matrix, [N, N] or [B, N, N]
        K: number of clusters/medoids
        batch: whether to run the batched version
    """
    l2_norm = torch.norm(X, dim=-1)
    if not batch:
        medoids = torch.arange(K, device=distance_matrix.device, dtype=torch.long)
        _, medoids[0] = torch.max(l2_norm, dim=0)
        for i in range(1, K):
            sub_dis_matrix = distance_matrix[:, medoids[:i]]
            values, indices = torch.min(sub_dis_matrix, dim=1)
            medoids[i] = torch.argmax(values, dim=0)

        return medoids

    else:
        batch_i = torch.arange(X.shape[0], dtype=torch.long, device=X.device).unsqueeze(1)
        medoids = torch.arange(K, device=distance_matrix.device, dtype=torch.long)
        medoids = medoids.unsqueeze(0).repeat(X.shape[0], 1)
        _, medoids[:, 0] = torch.max(l2_norm, dim=1)
        for i in range(1, K):
            sub_dis_matrix = distance_matrix[batch_i, medoids[:, :i], :]  # [B, i, N]
            values, indices = torch.min(sub_dis_matrix, dim=1)  # [B, N]
            values_, indices_ = torch.max(values, dim=1)  # [B]
            medoids[:, i] = indices_

        return medoids


@torch.no_grad()
def batch_fast_kmedoids_with_split(X, K, distance='euclidean', threshold=1e-5, iter_limit=60,
                                   id_sort=True, norm_p=2.0, split_size=4, pre_norm=False):
    """
    Args:
        X: input features, [B, N, D]
        K: number of clusters/medoids
        distance: 'euclidean' or 'cosine'
        threshold: early stop threshold on medoid shift
        iter_limit: max iterations
        id_sort: whether to sort medoid indices for deterministic assignment
        norm_p: p-norm for Euclidean distance
        split_size: micro-batch size to reduce peak memory
        pre_norm: if True, L2-normalize features before cosine distance
    """
    if pre_norm:
        X = X / (X.norm(dim=-1, keepdim=True) + 1e-6)

    if X.shape[0] > split_size:
        all_t = torch.split(X, split_size, dim=0)
        assign_l, medoids_l = [], []
        for x_tmp in all_t:
            assign, medoids = batch_fast_kmedoids(x_tmp, K, distance=distance, threshold=threshold,
                                                  iter_limit=iter_limit,
                                                  id_sort=id_sort, norm_p=norm_p)
            assign_l.append(assign)
            medoids_l.append(medoids)

        return torch.cat(assign_l, dim=0), torch.cat(medoids_l, dim=0)

    else:
        assign, medoids = batch_fast_kmedoids(X, K, distance=distance, threshold=threshold,
                                              iter_limit=iter_limit,
                                              id_sort=id_sort, norm_p=norm_p)
        return assign, medoids


@torch.no_grad()
def batch_fast_kmedoids(X, K, distance='euclidean', threshold=1e-5, iter_limit=60,
                        id_sort=True, norm_p=2.0):
    """
    Args:
        X: [B, N, D]
        K: number of clusters/medoids
        distance: 'euclidean' or 'cosine'
        threshold: early stop threshold
        iter_limit: max iterations
        id_sort: whether to sort medoids
        norm_p: p-norm for Euclidean distance

    Returns:
        cluster_assginment: [B, N]
        mediods: [B, K]
    """
    assert distance in ['euclidean', 'cosine'] and X.ndim == 3

    B, N, L = X.shape[0], X.shape[1], X.shape[2]
    distance_matrix = pairwise_distance(X, X, metric=distance, all_negative=True,
                                        self_nearest=True, p=norm_p)
    repeat_dis_m = distance_matrix.unsqueeze(1).repeat(1, K, 1, 1) 
    batch_i = torch.arange(X.shape[0], dtype=torch.long, device=X.device).unsqueeze(1) 
    K_index = torch.arange(K, dtype=torch.long, device=X.device).reshape(1, K, 1).repeat(B, 1, 1)

    for step in range(iter_limit):
        pre_mediods = mediods
        sub_dis_matrix = distance_matrix[batch_i, mediods, :] 
        min_dis, cluster_assginment = torch.min(sub_dis_matrix, dim=1) 

        cluster_assgin_r = cluster_assginment.unsqueeze(1).repeat(1, K, 1) 
        mask = (cluster_assgin_r == K_index) 
        sub_matrix = repeat_dis_m * mask.unsqueeze(-1) * mask.unsqueeze(-2)  
        mediods = torch.argmin(torch.sum(sub_matrix, dim=-1), dim=-1)  

        center_shift = torch.sum((X[batch_i, mediods, :] - X[batch_i, pre_mediods, :]) ** 2,
                                 dim=-1).sqrt().sum(dim=-1).mean()
        if center_shift < threshold:
            break

    if id_sort:
        mediods, _ = torch.sort(mediods, dim=1)
        sub_dis_matrix = distance_matrix[batch_i, mediods, :]
        min_dis, cluster_assginment = torch.min(sub_dis_matrix, dim=1)

    return cluster_assginment, mediods


# Graph Refinement Blocks
class LightweightDynamicGCN_Block(nn.Module):
    def __init__(
        self,
        dim: int,
        num_keypoints: int,
        keypoint_connectivity: List[Tuple[int, int]] = None,
        mlp_ratio: int = 3,
        dropout: float = 0.1,
        drop_path: float = 0.0,
        layer_scale_init_value: float = 1e-4,
        dynamic_k: int = 3,
        use_static_base: bool = True,
        dynamic_ratio: float = 0.3,
        edge_dropout: float = 0.1,
    ):
        """
        Args:
            dim: token embedding dimension (D)
            num_keypoints: number of keypoint tokens (N)
            keypoint_connectivity: list of (i, j) edges for the static base graph
            mlp_ratio: expansion ratio for FFN
            dropout: dropout probability in FFN
            drop_path: stochastic depth rate
            layer_scale_init_value: LayerScale initialization value
            dynamic_k: number of dynamic neighbors per node
            use_static_base: whether to include the static base graph
            dynamic_ratio: mixing ratio for dynamic messages (static uses 1-dynamic_ratio)
            edge_dropout: edge dropout on dynamic edges during training
        """
        super().__init__()
        self.dim = dim
        self.dynamic_k = dynamic_k
        self.use_static_base = use_static_base
        self.dynamic_ratio = dynamic_ratio
        self.edge_dropout = edge_dropout
        self.static_edge_frozen = False
        
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        
        if use_static_base and keypoint_connectivity:
            adj_matrix = self._get_adjacency_matrix(num_keypoints, keypoint_connectivity)
            edge_index = adj_matrix.nonzero().t().contiguous()
            self.register_buffer('static_edge_index', edge_index)
            
            # Edge weight predictor for static graph.
            self.static_edge_mlp = nn.Sequential(
                nn.Linear(dim * 2, dim),
                nn.GELU(),
                nn.Linear(dim, 1),
                nn.Sigmoid()
            )
        else:
            self.register_buffer('static_edge_index', None)
            
        self.dynamic_similarity = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.GELU(),
            nn.Linear(dim // 2, dim // 2),
        )
        
        self.message_transform = nn.Linear(dim, dim, bias=False)
        
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * mlp_ratio, dim),
        )
        
        self.gamma_1 = nn.Parameter(layer_scale_init_value * torch.ones(dim))
        self.gamma_2 = nn.Parameter(layer_scale_init_value * torch.ones(dim))
        
    def _get_adjacency_matrix(self, num_keypoints, keypoint_connectivity):
        adj_matrix = torch.zeros(num_keypoints, num_keypoints, dtype=torch.bool)
        for i, j in keypoint_connectivity:
            adj_matrix[i, j] = True
            adj_matrix[j, i] = True
        return adj_matrix
        
    def _compute_lightweight_dynamic_edges(self, x, k):
        B, N, D = x.shape
        
        x_reduced = self.dynamic_similarity(x)
        
        x_norm = F.normalize(x_reduced, p=2, dim=-1, eps=1e-6)
        similarity = torch.bmm(x_norm, x_norm.transpose(1, 2))
        similarity = torch.clamp(similarity, min=-1.0, max=1.0)
        
        eye_mask = torch.eye(N, device=x.device, dtype=torch.bool).unsqueeze(0)
        similarity = similarity.masked_fill(eye_mask, -1.0)
        
        _, dynamic_indices = torch.topk(similarity, k=min(k, N-1), dim=-1)
        
        dynamic_weights = torch.gather(similarity, 2, dynamic_indices)
        dynamic_weights = torch.sigmoid(dynamic_weights)
        
        if self.training and self.edge_dropout > 0:
            edge_mask = torch.rand_like(dynamic_weights) > self.edge_dropout
            dynamic_weights = dynamic_weights * edge_mask.float()
        
        return dynamic_indices, dynamic_weights
    
    def set_dynamic_k(self, k):
        """Update the number of dynamic neighbors k (e.g., for curriculum scheduling)."""
        self.dynamic_k = k
    
    def set_dynamic_ratio(self, ratio):
        """Update the dynamic/static mixing ratio (e.g., for curriculum scheduling)."""
        self.dynamic_ratio = ratio
        
    def freeze_static_edges(self, freeze=True):
        """Freeze/unfreeze static edge weighting (fixed weight=1 when frozen)."""
        self.static_edge_frozen = freeze
        
    def forward(self, x, global_context_vector=None):
        B, N, D = x.shape
        residual = x
        x_norm = self.norm1(x)
        
        aggregated_message = torch.zeros_like(x_norm)
        
        if self.use_static_base and self.static_edge_index is not None:
            row, col = self.static_edge_index
            E_static = len(row)
            
            x_row = x_norm[:, row]
            x_col = x_norm[:, col]
            
            if self.static_edge_frozen:
                static_weights = torch.ones(B, E_static, 1, device=x.device)
            else:
                static_edge_input = torch.cat([x_row, x_col], dim=-1)
                static_weights = self.static_edge_mlp(static_edge_input)
            
            x_transformed = self.message_transform(x_norm)
            static_messages = x_transformed[:, col] * static_weights
            
            row_expanded = row.unsqueeze(0).unsqueeze(-1).expand(B, -1, D)
            aggregated_message.scatter_add_(1, row_expanded, static_messages)
                 
            aggregated_message = aggregated_message * (1 - self.dynamic_ratio)
        
        dynamic_indices, dynamic_weights = self._compute_lightweight_dynamic_edges(
            x_norm, self.dynamic_k
        )
        
        x_transformed = self.message_transform(x_norm)
        B_, N_, k_ = dynamic_indices.shape
        D_ = x_transformed.shape[-1]
        
        indices_flat = dynamic_indices.reshape(B_, N_ * k_)
        neighbor_features = torch.gather(
            x_transformed, 1, 
            indices_flat.unsqueeze(-1).expand(-1, -1, D_)
        ).reshape(B_, N_, k_, D_)
        
        dynamic_messages = (dynamic_weights.unsqueeze(-1) * neighbor_features).sum(dim=2)
        
        aggregated_message = aggregated_message + dynamic_messages * self.dynamic_ratio
        
        x = residual + self.drop_path(self.gamma_1 * aggregated_message)
        residual = x
        x_norm = self.norm2(x)
        x = residual + self.drop_path(self.gamma_2 * self.ffn(x_norm))
        
        return x


class StaticGCN_Block(nn.Module):
    def __init__(
        self,
        dim: int,
        num_keypoints: int,
        keypoint_connectivity: List[Tuple[int, int]],
        mlp_ratio: int = 4,
        dropout: float = 0.1,
        drop_path: float = 0.0,
        layer_scale_init_value: float = 1e-4,
    ):
        """
        Static GCN block using a fixed connectivity graph.

        The edge weights can be learned with a lightweight MLP, or frozen to constant 1
        during early training to improve stability.
        """
        super().__init__()
        self.dim = dim
        self.edge_frozen = False
        
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        
        adj_matrix = self._get_adjacency_matrix(num_keypoints, keypoint_connectivity)
        edge_index = adj_matrix.nonzero().t().contiguous()
        self.register_buffer('edge_index', edge_index)
        
        self.edge_weight_mlp = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.GELU(),
            nn.Linear(dim, 1),
            nn.Sigmoid()
        )
        
        self.message_transform = nn.Linear(dim, dim, bias=False)
        
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * mlp_ratio, dim),
        )
        
        self.gamma_1 = nn.Parameter(layer_scale_init_value * torch.ones(dim))
        self.gamma_2 = nn.Parameter(layer_scale_init_value * torch.ones(dim))
        
    def _get_adjacency_matrix(self, num_keypoints, keypoint_connectivity):
        adj_matrix = torch.zeros(num_keypoints, num_keypoints, dtype=torch.bool)
        for i, j in keypoint_connectivity:
            adj_matrix[i, j] = True
            adj_matrix[j, i] = True
        return adj_matrix
    
    def freeze_edges(self, freeze=True):
        """Freeze/unfreeze edge weighting (fixed weight=1 when frozen)."""
        self.edge_frozen = freeze
        
    def forward(self, x, global_context_vector=None):
        B, N, D = x.shape
        E = self.edge_index.shape[1]
        
        residual = x
        x_norm = self.norm1(x)
        
        row, col = self.edge_index
        x_row = x_norm[:, row]
        x_col = x_norm[:, col]
        
        if self.edge_frozen:
            edge_weights = torch.ones(B, E, 1, device=x.device)
        else:
            edge_input = torch.cat([x_row, x_col], dim=-1)
            edge_weights = self.edge_weight_mlp(edge_input)
        
        x_transformed = self.message_transform(x_norm)
        messages = x_transformed[:, col] * edge_weights
        
        aggregated_message = torch.zeros_like(x_transformed)
        row_expanded = row.unsqueeze(0).unsqueeze(-1).expand(B, -1, D)
        aggregated_message.scatter_add_(1, row_expanded, messages)
               
        x = residual + self.drop_path(self.gamma_1 * aggregated_message)
        residual = x
        x_norm = self.norm2(x)
        x = residual + self.drop_path(self.gamma_2 * self.ffn(x_norm))
        
        return x


# Token Mixing Blocks
class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, mlp_dim, dropout):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=mlp_dim,
            dropout=dropout, activation='gelu', batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)

    def forward(self, x):
        """Args: x [B, T, D]. Returns: [B, T, D]."""
        return self.encoder(x)


class JointTokenMixer(nn.Module):
    """
    Joint Token Mixer.

    Concatenates part tokens and keypoint tokens, and performs joint global mixing with a
    Transformer encoder to enable multi-hop interactions across token types.
    """
    def __init__(self, dim, heads=8, mlp_dim=2048, depth=1, dropout=0.1):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=mlp_dim,
            dropout=dropout, activation='gelu', batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        
    def forward(self, part_tokens, kpt_tokens, pos=None):
        """
        Args:
            part_tokens: [B, P, D] part tokens
            kpt_tokens: [B, N, D] keypoint tokens
            pos: optional positional embedding for keypoint tokens, [1, N, D]
        Returns:
            Updated part tokens [B, P, D] and keypoint tokens [B, N, D].
        """
        P = part_tokens.shape[1]
        x = torch.cat([part_tokens, kpt_tokens], dim=1)
        
        # Optional positional re-injection on the keypoint segment only.
        if pos is not None:
            x[:, P:] = x[:, P:] + pos
            
        x = self.encoder(x)
        return x[:, :P], x[:, P:]


class PromptLearner(nn.Module):
    """
    Prompt learner to refine part embeddings from global feature maps.

    This module follows the "meta-network generates bias" pattern: a small CNN predicts
    per-part spatial biases from the backbone feature map, which are added to part
    prototypes and then projected to the model dimension.
    """
    def __init__(self, bp_num, dim, hidden_dim, in_planes):
        super().__init__()
        # Meta network: predicts per-part spatial biases.
        self.meta_net = nn.Sequential(
            nn.Conv2d(in_planes, bp_num, 3, 1, 1),
            nn.BatchNorm2d(bp_num),
            nn.ReLU(),
            nn.Conv2d(bp_num, bp_num, 3, 1, 1),
            nn.BatchNorm2d(bp_num),
            nn.ReLU(),
        )

        # Prompt head: projects part embeddings to hidden_dim.
        self.prompt_head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim // 2),
            nn.LayerNorm(dim // 2),
            nn.Linear(dim // 2, hidden_dim),
        )

    def forward(self, x, bp_prompt):
        """
        Args:
            x: backbone/global feature map, [B, C, H, W]
            bp_prompt: part prototypes/features, [B, P, HW] (flattened spatial tokens)
        Returns:
            Refined part tokens, [B, P, D]
        """
        p = x.shape[-2:]
        bias = self.meta_net(x)
        bias = rearrange(bias, 'b c p1 p2 -> b c (p1 p2)', p1=p[0], p2=p[1])
        bp_prompt = bp_prompt + bias
        bp_prompt = self.prompt_head(bp_prompt)
        return bp_prompt


# Dynamic Part Context Module
class DynamicPartContextModule(nn.Module):
    def __init__(
        self,
        dim, depth_global, heads, mlp_dim, dropout,
        num_keypoints, num_abstract_parts,
        hrnet_all_feature_channels,
        kpt_patch_dim,
        cluster_geo_alpha=0.0,
    ):
        """
        Args:
            dim: model dimension D
            depth_global/heads/mlp_dim/dropout: Transformer hyper-parameters
            num_keypoints: number of keypoints N
            num_abstract_parts: number of abstract parts P
            hrnet_all_feature_channels: channel count of backbone all_feature
            kpt_patch_dim: flattened patch size (H*W), e.g. 64*64=4096
            cluster_geo_alpha: geometry mixing strength (0 = appearance only)
        """
        super().__init__()
        self.dim = dim
        self.num_keypoints = num_keypoints
        self.num_abstract_parts = num_abstract_parts
        self.cluster_geo_alpha = cluster_geo_alpha

        self.prompt_learner = PromptLearner(
            bp_num=num_abstract_parts,
            dim=kpt_patch_dim,
            hidden_dim=dim,
            in_planes=hrnet_all_feature_channels
        )
        self.global_transformer = Transformer(
            dim=dim, depth=depth_global, heads=heads, mlp_dim=mlp_dim, dropout=dropout
        )
        self.part_pos_embedding = nn.Parameter(torch.randn(1, num_abstract_parts, dim))
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=dim, num_heads=heads, dropout=dropout, batch_first=True
        )
        self.cross_attn2 = nn.MultiheadAttention(
            embed_dim=dim, num_heads=heads, dropout=dropout, batch_first=True
        )
        self.ca_gate = nn.Parameter(torch.tensor(0.5))
        self.gcn_input_fusion_layer = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.LayerNorm(dim),
            nn.GELU()
        )
        self.norm_q = nn.LayerNorm(dim)
        self.norm_q2 = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.norm_fusion_in = nn.LayerNorm(dim)
        self.norm_fusion_out = nn.LayerNorm(dim)
        self.joint_mixer = JointTokenMixer(
            dim=dim, heads=heads, mlp_dim=mlp_dim, depth=2, dropout=dropout
        )
        
        # Geometry feature for optional clustering constraint.
        self.pos_mlp = nn.Sequential(
            nn.Linear(2, 32), 
            nn.ReLU(),
            nn.Linear(32, 64)
        )
        self.pos_scale = nn.Parameter(torch.tensor(1.0))


    def forward(self, keypoint_tokens, kpt_feature_flat, all_feature, keypoint_pos_embedding, kpt_positions=None):
        """
        Args:
            keypoint_tokens: keypoint tokens, [B, N, D]
            kpt_feature_flat: flattened keypoint heatmap patches, [B, N, H*W]
            all_feature: backbone feature map, [B, C, H', W']
            keypoint_pos_embedding: learned positional embedding, [1, N, D]
            kpt_positions: optional normalized keypoint coords (x, y), [B, N, 2]

        Returns:
            x_gcn_out: fused keypoint tokens for downstream GCN, [B, N, D]
            global_aware_part_tokens: refined part tokens, [B, P, D]
            assign: part assignment for each keypoint, [B, N]
        """
        B, N, D = keypoint_tokens.shape
        # Pre-norm + positional embedding.
        x = self.norm_fusion_in(keypoint_tokens) 
        x = x + keypoint_pos_embedding

        cluster_features = kpt_feature_flat.detach()
        
        if self.cluster_geo_alpha > 0 and kpt_positions is not None:
            pos_feat = self.pos_mlp(kpt_positions)
            geo_w = (1.0 - self.cluster_geo_alpha)
            cluster_features = torch.cat([
                cluster_features, 
                geo_w * self.pos_scale * pos_feat
            ], dim=-1)
        
        assign, _ = batch_fast_kmedoids_with_split(
            cluster_features, 
            self.num_abstract_parts,
            distance='cosine', threshold=1e-6,
            iter_limit=40, id_sort=True,
            pre_norm=True
        )

        A = F.one_hot(assign, num_classes=self.num_abstract_parts).float()
        counts = A.sum(dim=1).clamp_min(1e-6)
        bp_emb_tmp = torch.bmm(A.transpose(1, 2), kpt_feature_flat)
        bp_emb_tmp = bp_emb_tmp / counts.unsqueeze(-1)

        part_summary_tokens = self.prompt_learner(all_feature, bp_emb_tmp)

        part_summary_tokens = part_summary_tokens + self.part_pos_embedding
        global_aware_part_tokens = self.global_transformer(part_summary_tokens)

        # Cross-attention: keypoint queries attend to part keys/values.
        q_tokens = self.norm_q(x)
        kv_tokens = self.norm_kv(global_aware_part_tokens)
        attn1, _ = self.cross_attn(
            q_tokens, kv_tokens, kv_tokens
        )
        
        # Second-layer cross-attention.
        q_tokens2 = self.norm_q2(x + attn1)
        attn2, _ = self.cross_attn2(
            q_tokens2, kv_tokens, kv_tokens
        )
        
        attn_out = attn1 + self.ca_gate.tanh() * attn2
        
        combined_features = torch.cat([x, attn_out], dim=-1)
        x_gcn = self.gcn_input_fusion_layer(combined_features)
        
        global_aware_part_tokens, x_gcn = self.joint_mixer(
            global_aware_part_tokens, x_gcn, pos=keypoint_pos_embedding
        )
        
        x_gcn_out = self.norm_fusion_out(keypoint_tokens + x_gcn)
        return x_gcn_out, global_aware_part_tokens, assign


class HGPose_base(nn.Module):
    def __init__(
        self, *,
        feature_size, kpt_size, num_keypoints, dim, depth_local, depth_global, heads, mlp_dim,
        apply_init=False, heatmap_dim=64 * 64, heatmap_size=(64, 64),
        channels=32, dropout=0., emb_dropout=0., 
        keypoint_connectivity: List[Tuple[int, int]] = None, num_gcn_blocks=4,
        drop_path_rate=0., layer_scale_init_value=1e-4,
        static_layers=3, dynamic_k=3, dynamic_ratio=0.3, edge_dropout=0.1,
        num_abstract_parts=6,
        hrnet_all_feature_channels=32
    ):
        """
        Core HGPose model head that operates on HRNet features.

        Inputs (from HRNet):
            - all_feature: [B, C, H', W'] global feature map
            - kpt_feature: [B, N, H, W] per-keypoint heatmap features

        Outputs:
            - aux_heatmap: auxiliary prediction from an intermediate GCN stage
            - part_heatmap: part-level heatmap prediction (weak supervision)
            - heatmap: final keypoint heatmap prediction
            - assign: dynamic part assignment for each keypoint [B, N]
        """
        super().__init__()
        self.kpt_patch_dim = kpt_size[0] * kpt_size[1]
        self.heatmap_size = heatmap_size
        self.num_keypoints = num_keypoints
        
        # Appearance feature encoder (flattened patch -> token).
        self.kpt_to_embedding = nn.Linear(self.kpt_patch_dim, dim)
        self.dropout = nn.Dropout(emb_dropout)
        
        self.keypoint_pos_embedding = nn.Parameter(torch.randn(1, self.num_keypoints, dim))

        self.context_module = DynamicPartContextModule(
            dim=dim, depth_global=depth_global, heads=heads,
            mlp_dim=mlp_dim, dropout=dropout, num_keypoints=num_keypoints,
            num_abstract_parts=num_abstract_parts,
            hrnet_all_feature_channels=hrnet_all_feature_channels,
            kpt_patch_dim=self.kpt_patch_dim,
            cluster_geo_alpha=0.3,
        )

        self.gcn_refiner = nn.ModuleList()
        self.global_token_pooler = nn.Sequential(
            nn.Linear(dim, dim // 2), nn.Tanh(), nn.Linear(dim // 2, 1)
        )
        for i in range(num_gcn_blocks):
            if i < static_layers:
                self.gcn_refiner.append(
                    StaticGCN_Block(
                        dim=dim, num_keypoints=num_keypoints,
                        keypoint_connectivity=keypoint_connectivity,
                        mlp_ratio=int(mlp_dim / dim), dropout=dropout,
                        drop_path=drop_path_rate * (i / max(1, num_gcn_blocks - 1)),
                        layer_scale_init_value=layer_scale_init_value,
                    )
                )
            else:
                self.gcn_refiner.append(
                    LightweightDynamicGCN_Block(
                        dim=dim, num_keypoints=num_keypoints,
                        keypoint_connectivity=keypoint_connectivity,
                        mlp_ratio=int(mlp_dim / dim), dropout=dropout,
                        drop_path=drop_path_rate * (i / max(1, num_gcn_blocks - 1)),
                        layer_scale_init_value=layer_scale_init_value,
                        dynamic_k=dynamic_k, use_static_base=True,
                        dynamic_ratio=dynamic_ratio,
                        edge_dropout=edge_dropout,
                    )
                )
        
        self.gcn_output_gate = nn.Parameter(torch.tensor(0.0))
        self.final_gcn_dropout = nn.Dropout(dropout)
        self.norm_final = nn.LayerNorm(dim)

        self.mlp_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, heatmap_dim))
        
        self.part_mlp_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, heatmap_dim))
        
        if apply_init:
            self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
    
    def set_graph_schedule(self, dynamic_k=None, dynamic_ratio=None, freeze_static=None):
        """
        Graph curriculum/schedule interface.

        Args:
            dynamic_k: number of dynamic neighbors
            dynamic_ratio: mixing ratio for dynamic messages
            freeze_static: whether to freeze static edge weighting
        """
        for block in self.gcn_refiner:
            if isinstance(block, LightweightDynamicGCN_Block):
                if dynamic_k is not None:
                    block.set_dynamic_k(dynamic_k)
                if dynamic_ratio is not None:
                    block.set_dynamic_ratio(dynamic_ratio)
                if freeze_static is not None:
                    block.freeze_static_edges(freeze_static)
            elif isinstance(block, StaticGCN_Block):
                if freeze_static is not None:
                    block.freeze_edges(freeze_static)
    
    def get_cluster_assignment(self):
        """
        Get the latest clustering assignment (useful for part-level supervision).

        Returns:
            assign: [B, N] in range [0, P-1], or None if unavailable.
        """
        if hasattr(self, '_last_assign'):
            return self._last_assign
        else:
            return None

    def _extract_keypoint_coords(self, kpt_feature):
        """Extract soft-argmax normalized coordinates from heatmap features.

        Args:
            kpt_feature: [B, N, H, W]
        Returns:
            coords: [B, N, 2] with normalized (x, y) in [0, 1]
        """
        B, N, H, W = kpt_feature.shape
        device = kpt_feature.device
    
        heatmaps = kpt_feature.view(B, N, -1)
        heatmaps_soft = F.softmax(heatmaps, dim=-1)
    
        y_coords = torch.arange(H, dtype=torch.float32, device=device)
        x_coords = torch.arange(W, dtype=torch.float32, device=device)
        yy, xx = torch.meshgrid(y_coords, x_coords)
    
        xx_norm = (xx.reshape(-1) / (W - 1)).unsqueeze(0).unsqueeze(0)
        yy_norm = (yy.reshape(-1) / (H - 1)).unsqueeze(0).unsqueeze(0)
    
        x_pred = (heatmaps_soft * xx_norm).sum(dim=-1)
        y_pred = (heatmaps_soft * yy_norm).sum(dim=-1)
    
        return torch.stack([x_pred, y_pred], dim=-1)

    def forward(self, all_feature, kpt_feature, mask=None, return_features=False):
        """
        Args:
            all_feature: [B, C, H', W'] backbone feature map
            kpt_feature: [B, N, H, W] per-keypoint heatmap features

        Returns:
            aux_heatmap: [B, N, H, W]
            part_heatmap: [B, P, H, W]
            heatmap: [B, N, H, W]
            assign: [B, N]
            final_tokens: [B, N, D]
        """
        
        kpt_feature_flat = rearrange(kpt_feature, 'b c h w -> b c (h w)')
        keypoint_tokens = self.kpt_to_embedding(kpt_feature_flat)
        keypoint_tokens_orig = self.dropout(keypoint_tokens)
        
        kpt_positions = self._extract_keypoint_coords(kpt_feature)

        x_gcn, part_tokens, assign = self.context_module(
            keypoint_tokens_orig,
            kpt_feature_flat,
            all_feature,
            self.keypoint_pos_embedding,
            kpt_positions=kpt_positions
        )
        self._last_assign = assign.detach()
        gcn_input_backup = x_gcn
        
        mid_tokens_saved = None
        mid_capture_index = max(0, len(self.gcn_refiner) // 2 - 1)
        
        for i, gcn_block in enumerate(self.gcn_refiner):
            attention_weights = self.global_token_pooler(x_gcn).softmax(dim=1)
            pose_global_token = (x_gcn * attention_weights).sum(dim=1, keepdim=True)
            
            x_gcn = gcn_block(x_gcn, pose_global_token)
            
            if i == mid_capture_index:
                mid_tokens_saved = x_gcn
                
        gated_x_gcn = self.gcn_output_gate * x_gcn
        final_tokens = self.norm_final(gcn_input_backup + self.final_gcn_dropout(gated_x_gcn))
        
        if mid_tokens_saved is None:
            mid_tokens_saved = x_gcn
        mid_gated = self.gcn_output_gate * mid_tokens_saved
        mid_tokens = self.norm_final(gcn_input_backup + self.final_gcn_dropout(mid_gated))
        
        heatmap = self.mlp_head(final_tokens)
        heatmap = rearrange(heatmap, 'b c (h w) -> b c h w',
                            h=self.heatmap_size[0], w=self.heatmap_size[1])
        
        aux_heatmap = self.mlp_head(mid_tokens)
        aux_heatmap = rearrange(aux_heatmap, 'b c (h w) -> b c h w',
                                h=self.heatmap_size[0], w=self.heatmap_size[1])
        
        part_heatmap = self.part_mlp_head(part_tokens)
        part_heatmap = rearrange(part_heatmap, 'b c (h w) -> b c h w',
                                 h=self.heatmap_size[0], w=self.heatmap_size[1])
        
        if return_features:
            return aux_heatmap, part_heatmap, heatmap, assign, final_tokens
            
        return aux_heatmap, part_heatmap, heatmap, assign


class HGPose(nn.Module):
    def __init__(self, cfg, **kwargs):
        super(HGPose, self).__init__()
        self.pre_feature = PoseHighResolutionNet(cfg, **kwargs)
        hg_cfg = cfg.MODEL.HG
        hrnet_all_feature_channels = cfg.MODEL.EXTRA.STAGE2.NUM_CHANNELS[0] 
        
        self.channelformer = HGPose_base(
            feature_size=[cfg.MODEL.IMAGE_SIZE[1] // 4, cfg.MODEL.IMAGE_SIZE[0] // 4],
            kpt_size=[cfg.MODEL.PATCH_SIZE[1], cfg.MODEL.PATCH_SIZE[0]],
            num_keypoints=cfg.MODEL.NUM_JOINTS,
            dim=cfg.MODEL.DIM,
            depth_local=hg_cfg.DEPTH_LOCAL,
            depth_global=hg_cfg.DEPTH_GLOBAL,
            keypoint_connectivity=hg_cfg.KEYPOINT_CONNECTIVITY,
            num_gcn_blocks=hg_cfg.get('NUM_GCN_BLOCKS', 4),
            heads=cfg.MODEL.TRANSFORMER_HEADS,
            mlp_dim=cfg.MODEL.DIM * cfg.MODEL.TRANSFORMER_MLP_RATIO,
            apply_init=cfg.MODEL.INIT,
            heatmap_dim=cfg.MODEL.HEATMAP_SIZE[1] * cfg.MODEL.HEATMAP_SIZE[0],
            heatmap_size=tuple(cfg.MODEL.HEATMAP_SIZE),
            dropout=cfg.MODEL.get('DROPOUT', 0.),
            emb_dropout=cfg.MODEL.get('EMB_DROPOUT', 0.),
            drop_path_rate=hg_cfg.get('DROP_PATH_RATE', 0.),
            layer_scale_init_value=hg_cfg.get('LAYER_SCALE_INIT_VALUE', 1e-4),
            static_layers=hg_cfg.get('STATIC_LAYERS', 2),
            dynamic_k=hg_cfg.get('DYNAMIC_K', 3),
            dynamic_ratio=hg_cfg.get('DYNAMIC_RATIO', 0.3),
            edge_dropout=hg_cfg.get('EDGE_DROPOUT', 0.1),
            
            num_abstract_parts=hg_cfg.get('NUM_BP', 6),
            hrnet_all_feature_channels=hrnet_all_feature_channels
        )
    
    def set_graph_schedule(self, dynamic_k=None, dynamic_ratio=None, freeze_static=None):
        """
        Proxy method for graph curriculum/schedule (see `HGPose_base.set_graph_schedule`).
        """
        self.channelformer.set_graph_schedule(dynamic_k, dynamic_ratio, freeze_static)
    
    def get_cluster_assignment(self):
        """
        Get the latest clustering assignment (useful for part-level supervision).

        Returns:
            assign: [B, N] in range [0, P-1], or None if unavailable.
        """
        return self.channelformer.get_cluster_assignment()

    def forward(self, x, return_features=False):
        all_feats, kpt_feats = self.pre_feature(x)
        
        if return_features:
            aux_heatmap, part_heatmap, out, assign, final_tokens = self.channelformer(
                all_feats, kpt_feats, return_features=True
            )
            return aux_heatmap, part_heatmap, out, assign, final_tokens
            
        aux_heatmap, part_heatmap, out, assign = self.channelformer(all_feats, kpt_feats)
        return aux_heatmap, part_heatmap, out, assign

    def init_weights(self, pretrained=''):
        self.pre_feature.init_weights(pretrained)


# -------------------------------------------------------------------------------------- #
# Factory
# -------------------------------------------------------------------------------------- #
def get_pose_net(cfg, is_train, **kwargs):
    model = HGPose(cfg, **kwargs)
    if is_train and cfg['MODEL']['INIT_WEIGHTS']:
        model.init_weights(cfg['MODEL']['PRETRAINED'])
    return model