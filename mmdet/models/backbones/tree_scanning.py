"""UIS-Mamba++ Tree-SSM with Iterative Graph Scan (IGS) and Unsupervised Hidden State Modulation (HSM)."""

import math
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import repeat
from torch.autograd import Function
from torch.autograd.function import once_differentiable
from tree_scan import _C

from .tree_scan_utils.tree_scan_core import MinimumSpanningTree, mst


class UnsupervisedHSM(nn.Module):
    """Differentiable graph-conditioned unsupervised three-way Hidden State Modulation.

    Routes each patch into background (0), instance boundary (1), or instance interior (2)
    from normalized patch features and MST structure descriptors [d_i, c_i, var_i], then
    applies a pre-scan scalar gate phi_in and a post-norm channel-group gate phi_out.
    """

    def __init__(self, d_model, num_groups=16, differentiable_descriptors=True):
        super().__init__()
        self.d_model = d_model
        self.num_groups = min(num_groups, d_model)
        while d_model % self.num_groups != 0 and self.num_groups > 1:
            self.num_groups -= 1
        self.differentiable_descriptors = bool(differentiable_descriptors)

        self.feat_norm = nn.LayerNorm(d_model)
        self.desc_norm = nn.LayerNorm(3)
        router_hidden = max(d_model // 4, 32)
        self.router = nn.Sequential(
            nn.Linear(d_model + 3, router_hidden),
            nn.GELU(),
            nn.Linear(router_hidden, 3),
        )
        self.category_embeddings = nn.Parameter(torch.empty(3, d_model))
        nn.init.normal_(self.category_embeddings, mean=1.0, std=0.02)

        self.phi_in_proj = nn.Linear(d_model, 1, bias=True)
        nn.init.normal_(self.phi_in_proj.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.phi_in_proj.bias)

        gate_hidden = max(d_model // 4, 32)
        self.phi_out_head = nn.Sequential(
            nn.Linear(d_model, gate_hidden),
            nn.GELU(),
            nn.Linear(gate_hidden, self.num_groups),
        )
        nn.init.normal_(self.phi_out_head[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.phi_out_head[-1].bias)
        self.cat_gate_in_bias = nn.Parameter(torch.zeros(3))
        self.cat_gate_out_bias = nn.Parameter(torch.zeros(3, self.num_groups))
        self.reset_modulation()

    def reset_modulation(self):
        nn.init.normal_(self.category_embeddings, mean=1.0, std=0.02)
        nn.init.normal_(self.phi_in_proj.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.phi_in_proj.bias)
        nn.init.normal_(self.phi_out_head[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.phi_out_head[-1].bias)
        nn.init.zeros_(self.cat_gate_in_bias)
        nn.init.zeros_(self.cat_gate_out_bias)

    @staticmethod
    def _graph_descriptors(edge_index, edge_weights, num_nodes):
        w_pos = F.softplus(edge_weights.float())
        batch, num_edges, _ = edge_index.shape
        src, dst = edge_index[..., 0].long(), edge_index[..., 1].long()
        degree = w_pos.new_zeros(batch, num_nodes)
        count = w_pos.new_zeros(batch, num_nodes)
        squared = w_pos.new_zeros(batch, num_nodes)
        ones = w_pos.new_ones(batch, num_edges)
        degree.scatter_add_(1, src, w_pos)
        degree.scatter_add_(1, dst, w_pos)
        squared.scatter_add_(1, src, w_pos.square())
        squared.scatter_add_(1, dst, w_pos.square())
        count.scatter_add_(1, src, ones)
        count.scatter_add_(1, dst, ones)
        mean = degree / count.clamp_min(1)
        variance = (squared / count.clamp_min(1) - mean.square()).clamp_min(0)
        return torch.stack((degree, mean, variance), dim=-1)

    @staticmethod
    def _structure_prior(features, descriptors):
        with torch.no_grad():
            f_norm = features.float().norm(dim=-1)
            f_z = (f_norm - f_norm.mean(dim=1, keepdim=True)) / f_norm.std(
                dim=1, keepdim=True, unbiased=False).clamp_min(1e-4)
            c_mean = descriptors[..., 1]
            c_z = (c_mean - c_mean.mean(dim=1, keepdim=True)) / c_mean.std(
                dim=1, keepdim=True, unbiased=False).clamp_min(1e-4)
            var = descriptors[..., 2]
            v_z = (var - var.mean(dim=1, keepdim=True)) / var.std(
                dim=1, keepdim=True, unbiased=False).clamp_min(1e-4)
            bg_prior = -0.5 * f_z - 0.3 * v_z
            bd_prior = 0.7 * v_z + 0.3 * c_z
            in_prior = 0.5 * f_z - 0.3 * c_z
            return 0.5 * torch.stack((bg_prior, bd_prior, in_prior), dim=-1)

    def forward(self, features, tree_edges, edge_weights, valid_mask=None):
        batch, num_nodes, _ = features.shape
        if tree_edges.numel() == 0 or num_nodes <= 1:
            phi_in = features.new_ones((batch, num_nodes), dtype=torch.float32)
            phi_out = features.new_ones((batch, num_nodes, self.num_groups), dtype=torch.float32)
            labels = features.new_zeros((batch, num_nodes), dtype=torch.long)
            probs = features.new_full((batch, num_nodes, 3), 1.0 / 3.0, dtype=torch.float32)
            zero = features.sum() * 0.0
            return phi_in, phi_out, labels, zero, zero, probs

        w_for_desc = edge_weights if self.differentiable_descriptors else edge_weights.detach()
        descriptors = self._graph_descriptors(tree_edges, w_for_desc, num_nodes)
        p_norm = self.feat_norm(features.float())
        g_norm = self.desc_norm(descriptors.float())
        router_logits = self.router(torch.cat((p_norm, g_norm), dim=-1))
        router_logits = router_logits + self._structure_prior(features.detach(), descriptors.detach())

        probs = F.softmax(router_logits.float(), dim=-1)
        labels = probs.argmax(dim=-1)

        e_soft = torch.einsum('blc,cd->bld', probs, self.category_embeddings.float())
        modulated = features.float() * e_soft
        in_bias = torch.einsum('blc,c->bl', probs, self.cat_gate_in_bias.float())
        out_bias = torch.einsum('blc,cg->blg', probs, self.cat_gate_out_bias.float())
        phi_in = 2.0 * torch.sigmoid(self.phi_in_proj(modulated).squeeze(-1) + in_bias)
        phi_out = 2.0 * torch.sigmoid(self.phi_out_head(modulated) + out_bias)

        src, dst = tree_edges[..., 0].long(), tree_edges[..., 1].long()
        batch_index = torch.arange(batch, device=features.device)[:, None]
        if valid_mask is not None:
            valid_flat = valid_mask.reshape(batch, num_nodes)
            edge_valid = (valid_flat.gather(1, src) & valid_flat.gather(1, dst)).float()
        else:
            valid_flat = None
            edge_valid = features.new_ones((batch, tree_edges.shape[1]), dtype=torch.float32)

        w_det = edge_weights.detach().float()
        w_denom = edge_valid.sum(dim=1, keepdim=True).clamp_min(1.0)
        w_mean = (w_det * edge_valid).sum(dim=1, keepdim=True) / w_denom
        w_var = (((w_det - w_mean).square()) * edge_valid).sum(dim=1, keepdim=True) / w_denom
        w_std = w_var.clamp_min(1e-6).sqrt()
        bilateral_aff = torch.exp(-F.relu((w_det - w_mean) / w_std)) * edge_valid
        gap_in = (phi_in[batch_index, src] - phi_in[batch_index, dst]).abs()
        gap_out = (phi_out[batch_index, src] - phi_out[batch_index, dst]).abs().mean(dim=-1)
        loss_mod = (bilateral_aff * (gap_in + gap_out)).sum() / bilateral_aff.sum().clamp_min(1.0)

        loss_bal = phi_in.sum() * 0.0
        if self.training:
            if valid_flat is not None:
                vf = valid_flat.float().unsqueeze(-1)
                mean_p = (probs * vf).sum(dim=(0, 1)) / vf.sum().clamp_min(1.0)
            else:
                mean_p = probs.mean(dim=(0, 1))
            target_prior = features.new_tensor([0.50, 0.15, 0.35], dtype=torch.float32)
            loss_bal = 0.05 * (mean_p * (mean_p.clamp_min(1e-6).log() - target_prior.log())).sum()

        if getattr(self, 'capture_stats', False):
            with torch.no_grad():
                phi_out_mean = phi_out.mean(dim=-1)
                stats = {
                    'phi_std': phi_in.std(unbiased=False),
                    'phi_out_std': phi_out_mean.std(unbiased=False),
                    'hsm_bal_loss': loss_bal.detach(),
                }
                for category, name in enumerate(('bg', 'bd', 'in')):
                    mask = (labels == category) if valid_flat is None else ((labels == category) & valid_flat)
                    count = mask.sum()
                    denom_nodes = num_nodes * batch if valid_flat is None else valid_flat.sum().clamp_min(1)
                    stats[f'cluster_{name}_fraction'] = count.float() / denom_nodes
                    stats[f'phi_{name}_mean'] = (phi_in * mask).sum() / count.clamp_min(1)
                    stats[f'phi_out_{name}_mean'] = (phi_out_mean * mask).sum() / count.clamp_min(1)
                self.patch_stats = stats

        return phi_in, phi_out, labels, loss_mod, loss_bal, probs


class AdaptiveGraphDeformation(nn.Module):
    """Iterative deformable patch sampling for IGS."""

    def __init__(self, d_model, offset_step_scale=1.5):
        super().__init__()
        self.d_model = d_model
        self.offset_step_scale = float(offset_step_scale)
        hidden_dim = max(d_model // 4, 64)

        self.deform_predictor = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 4),
        )
        self.weight_coef = nn.Parameter(torch.ones(4))
        self.sample_weight_proj = nn.Linear(d_model, 5, bias=True)
        self.geom_proj = nn.Linear(4, d_model, bias=False)
        self.reset_deformation()

    def reset_deformation(self):
        nn.init.zeros_(self.deform_predictor[-1].weight)
        nn.init.zeros_(self.deform_predictor[-1].bias)
        nn.init.zeros_(self.sample_weight_proj.weight)
        with torch.no_grad():
            self.sample_weight_proj.bias.copy_(torch.tensor([6.0, 0.0, 0.0, 0.0, 0.0]))
        nn.init.zeros_(self.geom_proj.weight)

    def forward_iterative(self, features, H, W, graph_state=None):
        batch, length, channels = features.shape
        predictor_in = features
        if graph_state is not None and graph_state.get('scales') is not None:
            prev_scales = graph_state['scales'].to(device=features.device, dtype=features.dtype)
            prev_off = graph_state.get('prev_offset')
            if prev_off is None or prev_off.shape[:2] != prev_scales.shape[:2]:
                prev_off = torch.zeros_like(prev_scales)
            else:
                prev_off = prev_off.to(device=features.device, dtype=features.dtype)
            if prev_scales.shape[:2] == (batch, length):
                geom_vec = torch.cat((prev_off, torch.log2(prev_scales.clamp(0.5, 2.0))), dim=-1)
                predictor_in = features + self.geom_proj(geom_vec)

        raw = torch.tanh(self.deform_predictor(predictor_in) * self.weight_coef.view(1, 1, 4))

        y_grid = torch.linspace(-1.0, 1.0, H, device=features.device, dtype=features.dtype)
        x_grid = torch.linspace(-1.0, 1.0, W, device=features.device, dtype=features.dtype)
        base_y, base_x = torch.meshgrid(y_grid, x_grid, indexing='ij')
        base_coords = torch.stack((base_x, base_y), dim=-1).reshape(1, length, 2).expand(batch, -1, -1)
        base_scales = features.new_ones(batch, length, 2)
        if graph_state is not None:
            if graph_state.get('coordinates') is not None and graph_state['coordinates'].shape == base_coords.shape:
                base_coords = graph_state['coordinates'].to(device=features.device, dtype=features.dtype)
            if graph_state.get('scales') is not None and graph_state['scales'].shape == base_scales.shape:
                base_scales = graph_state['scales'].to(device=features.device, dtype=features.dtype)

        step = features.new_tensor((2.0 / max(W - 1, 1), 2.0 / max(H - 1, 1)))
        centers = (base_coords + raw[..., :2] * (step * self.offset_step_scale)).clamp(-1.0, 1.0)
        scales = (base_scales * torch.pow(2.0, raw[..., 2:4])).clamp(0.5, 2.0)

        radius_x = step[0] * scales[..., 0] * 0.5
        radius_y = step[1] * scales[..., 1] * 0.5
        sample_offsets = torch.stack((
            torch.stack((torch.zeros_like(radius_x), torch.zeros_like(radius_x)), dim=-1),
            torch.stack((radius_x, torch.zeros_like(radius_x)), dim=-1),
            torch.stack((-radius_x, torch.zeros_like(radius_x)), dim=-1),
            torch.stack((torch.zeros_like(radius_x), radius_y), dim=-1),
            torch.stack((torch.zeros_like(radius_x), -radius_y), dim=-1),
        ), dim=2)
        sample_grid = (centers.unsqueeze(2) + sample_offsets).clamp(-1.0, 1.0).reshape(batch, H, W * 5, 2)

        feature_map = features.transpose(1, 2).reshape(batch, channels, H, W)
        sampled = F.grid_sample(
            feature_map, sample_grid, mode='bilinear', padding_mode='border', align_corners=True)
        sample_weights = F.softmax(self.sample_weight_proj(features), dim=-1)
        sampled_tokens = sampled.reshape(batch, channels, length, 5).permute(0, 2, 1, 3)
        deformed = (sampled_tokens * sample_weights.unsqueeze(2)).sum(dim=-1).contiguous()

        params = torch.cat((raw[..., :2], scales), dim=-1)
        next_state = {'coordinates': centers, 'scales': scales, 'features': deformed, 'prev_offset': raw[..., :2]}
        return deformed, params, centers, next_state


class DynamicGraphPruning(nn.Module):
    """Differentiable 4/8-connected deformed graph construction with EMA inheritance and MST pruning."""

    def __init__(self, use_8conn=True, ema_inheritance=True):
        super().__init__()
        self.use_8conn = bool(use_8conn)
        self.ema_inheritance = bool(ema_inheritance)
        self.alpha = nn.Parameter(torch.tensor(-1.7346))
        self.ema_logit = nn.Parameter(torch.tensor(-0.8473))
        self.edge_index_cache = {}

    def grid_edges_4conn(self, H, W, device):
        key = ('4conn', H, W, device)
        if key not in self.edge_index_cache:
            nodes = torch.arange(H * W, device=device, dtype=torch.int32).reshape(H, W)
            parts = []
            if W > 1:
                parts.append(torch.stack((nodes[:, :-1].reshape(-1), nodes[:, 1:].reshape(-1)), dim=-1))
            if H > 1:
                parts.append(torch.stack((nodes[:-1, :].reshape(-1), nodes[1:, :].reshape(-1)), dim=-1))
            edges = torch.cat(parts, dim=0) if parts else torch.empty((0, 2), device=device, dtype=torch.int32)
            nominal = torch.ones(edges.shape[0], device=device, dtype=torch.float32)
            self.edge_index_cache[key] = (edges, nominal)
        return self.edge_index_cache[key]

    def grid_edges_8conn(self, H, W, device):
        key = ('8conn', H, W, device)
        if key not in self.edge_index_cache:
            nodes = torch.arange(H * W, device=device, dtype=torch.int32).reshape(H, W)
            parts, dists = [], []
            if W > 1:
                right = torch.stack((nodes[:, :-1].reshape(-1), nodes[:, 1:].reshape(-1)), dim=-1)
                parts.append(right)
                dists.append(torch.ones(right.shape[0], device=device, dtype=torch.float32))
            if H > 1:
                down = torch.stack((nodes[:-1, :].reshape(-1), nodes[1:, :].reshape(-1)), dim=-1)
                parts.append(down)
                dists.append(torch.ones(down.shape[0], device=device, dtype=torch.float32))
            if H > 1 and W > 1:
                diag_dr = torch.stack((nodes[:-1, :-1].reshape(-1), nodes[1:, 1:].reshape(-1)), dim=-1)
                diag_dl = torch.stack((nodes[:-1, 1:].reshape(-1), nodes[1:, :-1].reshape(-1)), dim=-1)
                sqrt2 = math.sqrt(2.0)
                parts.extend((diag_dr, diag_dl))
                dists.extend((
                    torch.full((diag_dr.shape[0],), sqrt2, device=device, dtype=torch.float32),
                    torch.full((diag_dl.shape[0],), sqrt2, device=device, dtype=torch.float32),
                ))
            edges = torch.cat(parts, dim=0) if parts else torch.empty((0, 2), device=device, dtype=torch.int32)
            nominal = torch.cat(dists, dim=0) if dists else torch.empty((0,), device=device, dtype=torch.float32)
            self.edge_index_cache[key] = (edges, nominal)
        return self.edge_index_cache[key]

    @staticmethod
    def edge_to_candidate_index(edges, H, W, use_8conn=True):
        src, dst = edges.long().unbind(-1)
        a = torch.minimum(src, dst)
        b = torch.maximum(src, dst)
        ra = a.div(W, rounding_mode='floor')
        ca = a - ra * W
        rb = b.div(W, rounding_mode='floor')
        cb = b - rb * W
        dr = rb - ra
        dc = cb - ca

        n_right = H * max(W - 1, 0)
        n_down = max(H - 1, 0) * W
        n_dr = max(H - 1, 0) * max(W - 1, 0)

        idx_right = ra * max(W - 1, 0) + ca
        idx_down = n_right + ra * W + ca
        if not use_8conn:
            return torch.where(dr == 1, idx_down, idx_right)
        idx_dr = n_right + n_down + ra * max(W - 1, 0) + ca
        idx_dl = n_right + n_down + n_dr + ra * max(W - 1, 0) + (ca - 1).clamp_min(0)
        index = torch.where((dr == 1) & (dc == 0), idx_down, idx_right)
        index = torch.where((dr == 1) & (dc == 1), idx_dr, index)
        index = torch.where((dr == 1) & (dc == -1), idx_dl, index)
        return index

    @staticmethod
    def edge_ids_general(edges, width, use_8conn=True):
        src, dst = edges.long().unbind(dim=-1)
        a = torch.minimum(src, dst)
        b = torch.maximum(src, dst)
        if not use_8conn:
            vertical = (b - a) == width
            return 2 * a + vertical.long()
        ra = a.div(width, rounding_mode='floor')
        ca = a - ra * width
        rb = b.div(width, rounding_mode='floor')
        cb = b - rb * width
        dr = rb - ra
        dc = cb - ca
        orient = torch.where((dr == 1) & (dc == 0), torch.ones_like(a), torch.zeros_like(a))
        orient = torch.where((dr == 1) & (dc == 1), torch.full_like(a, 2), orient)
        orient = torch.where((dr == 1) & (dc == -1), torch.full_like(a, 3), orient)
        return 4 * a + orient

    def edge_membership_general(self, edges, nodes, width, use_8conn=True):
        stride = 4 if use_8conn else 2
        seen = torch.zeros((edges.shape[0], stride * nodes), dtype=torch.bool, device=edges.device)
        return seen.scatter_(1, self.edge_ids_general(edges, width, use_8conn=use_8conn), True)

    def build_dynamic_graph(self, features, centers, H, W, graph_state=None, valid_mask=None):
        batch, nodes, _ = features.shape
        if self.use_8conn:
            base_edges, nominal = self.grid_edges_8conn(H, W, features.device)
        else:
            base_edges, nominal = self.grid_edges_4conn(H, W, features.device)
        edges = base_edges.unsqueeze(0).expand(batch, -1, -1).contiguous()
        src = base_edges[:, 0].long()
        dst = base_edges[:, 1].long()

        xy = centers.float() * centers.new_tensor(((W - 1) / 2.0, (H - 1) / 2.0), dtype=torch.float32)
        diff_xy = xy[:, src] - xy[:, dst]
        spatial_delta = (diff_xy.square().sum(dim=-1) + 1e-6).sqrt() / nominal.view(1, -1) - 1.0

        u = F.normalize(features.float(), p=2, dim=-1, eps=1e-6)
        semantic_cost = 1.0 - (u[:, src] * u[:, dst]).sum(dim=-1).clamp(-1.0, 1.0)

        alpha = self.alpha.sigmoid()
        costs_curr = (1.0 - alpha) * semantic_cost + alpha * spatial_delta

        if (self.ema_inheritance and graph_state is not None
                and graph_state.get('edge_costs') is not None
                and graph_state['edge_costs'].shape == costs_curr.shape):
            lam = self.ema_logit.sigmoid()
            costs = (1.0 - lam) * costs_curr + lam * graph_state['edge_costs'].to(costs_curr.dtype)
        else:
            costs = costs_curr

        if valid_mask is not None:
            valid_flat = valid_mask.reshape(batch, nodes)
            edge_valid = valid_flat[:, src] & valid_flat[:, dst]
        else:
            edge_valid = torch.ones((batch, base_edges.shape[0]), dtype=torch.bool, device=features.device)

        with torch.no_grad():
            mst_input = (costs.detach() + 10.0 * (~edge_valid).to(costs.dtype)).clamp(-10.0, 20.0).exp().contiguous()
        return edges, costs, mst_input, edge_valid


class _BFS(Function):
    @staticmethod
    def forward(ctx, edge_index, max_adj_per_vertex):
        return _C.bfs_forward(edge_index, max_adj_per_vertex)


class _Refine(Function):
    @staticmethod
    def forward(ctx, feature_in, edge_weight, sorted_index, sorted_parent, sorted_child, edge_coef):
        feature_in = feature_in.contiguous()
        edge_weight = edge_weight.contiguous()
        feature_aggr, feature_aggr_up = _C.tree_scan_refine_forward(
            feature_in, edge_weight, sorted_index, sorted_parent, sorted_child, edge_coef)
        ctx.save_for_backward(
            feature_in, edge_weight, sorted_index, sorted_parent,
            sorted_child, feature_aggr, feature_aggr_up, edge_coef)
        return feature_aggr

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        (feature_in, edge_weight, sorted_index, sorted_parent,
         sorted_child, feature_aggr, feature_aggr_up, edge_coef) = ctx.saved_tensors
        grad_feature = _C.tree_scan_refine_backward_feature(
            feature_in, edge_weight, sorted_index, sorted_parent, sorted_child,
            feature_aggr, feature_aggr_up, grad_output, edge_coef)
        grad_edge_weight = _C.tree_scan_refine_backward_edge_weight(
            feature_in, edge_weight, sorted_index, sorted_parent, sorted_child,
            feature_aggr, feature_aggr_up, grad_output, edge_coef)
        return grad_feature, grad_edge_weight, None, None, None, None


def batch_index_opr(data, index):
    with torch.no_grad():
        channel = data.shape[1]
        index = index.unsqueeze(1).expand(-1, channel, -1).long()
    return torch.gather(data, 2, index)


def tree_scanning(
        x, x_proj_weight, x_proj_bias, dt_projs_weight, dt_projs_bias, A_logs, Ds,
        out_norm=None, h_norm=None, deform_module=None, pruning_module=None,
        hsw_module=None, use_dynamic_tree=False, use_hsw=False, graph_state=None,
        debug_info=None, capture_stats=False, valid_mask=None):
    batch, channels, H, W = x.shape
    length = H * W
    grid_features = x.flatten(2).transpose(1, 2)
    scan_features = grid_features
    next_state = graph_state
    tree_costs = None
    tree_valid = None
    node_labels = None
    region_probs = None
    loss_bal = None

    use_8conn = bool(use_dynamic_tree and pruning_module is not None and pruning_module.use_8conn)
    max_adj = 8 if use_8conn else 4

    if use_dynamic_tree:
        scan_features, deform_params, centers, next_state = deform_module.forward_iterative(
            grid_features.float(), H, W, graph_state=graph_state)
        if length > 1:
            candidates, costs, mst_weights, edge_valid = pruning_module.build_dynamic_graph(
                scan_features, centers, H, W, graph_state=graph_state, valid_mask=valid_mask)
            tree = mst(candidates, mst_weights, length)
            next_state['edge_costs'] = costs.detach()
        else:
            tree = torch.empty((batch, 0, 2), device=x.device, dtype=torch.int32)
        next_state['tree_edges'] = tree
    else:
        tree = (MinimumSpanningTree('Cosine', torch.exp)(x.float()) if length > 1 else
                torch.empty((batch, 0, 2), device=x.device, dtype=torch.int32))

    if length > 1:
        sorted_index, sorted_parent, sorted_child = _BFS.apply(tree, max_adj)
        sorted_nodes = sorted_index.long()
        parent_nodes = sorted_nodes.gather(1, sorted_parent.long())
        parent_edges = torch.stack((sorted_nodes[:, 1:], parent_nodes[:, 1:]), dim=-1)
        if use_dynamic_tree:
            cand_idx = pruning_module.edge_to_candidate_index(parent_edges, H, W, use_8conn=use_8conn)
            tree_costs = costs.gather(1, cand_idx)
            tree_valid = edge_valid.gather(1, cand_idx)
    else:
        parent_edges = tree

    xs = scan_features.transpose(1, 2).unsqueeze(1)
    x_dbl = torch.einsum('b k d l, k c d -> b k c l', xs, x_proj_weight)
    if x_proj_bias is not None:
        x_dbl = x_dbl + x_proj_bias[None, :, :, None]
    state_size = A_logs.shape[-1]
    if state_size != 1:
        raise ValueError('TreeScan kernel requires one state per channel')
    dt_rank = dt_projs_weight.shape[-1]
    dts, Bs, Cs = torch.split(x_dbl, (dt_rank, state_size, state_size), dim=2)
    dts = torch.einsum('b k r l, k d r -> b k d l', dts, dt_projs_weight)
    dts = F.softplus(dts.reshape(batch, -1, length).float() + dt_projs_bias.reshape(1, -1, 1).float())
    deltaA = (dts * -A_logs.float().exp().unsqueeze(0)).exp()
    xs = xs.reshape(batch, -1, length).float()
    bx = (dts.unsqueeze(1) * Bs.float() * xs.unsqueeze(1)).reshape(batch, -1, length)

    phi_out = None
    if use_hsw and hsw_module is not None:
        if tree_costs is None:
            if length > 1:
                u = F.normalize(scan_features.float(), p=2, dim=-1, eps=1e-6)
                b_idx = torch.arange(batch, device=x.device)[:, None]
                u_src = u[b_idx, parent_edges[..., 0].long()]
                u_dst = u[b_idx, parent_edges[..., 1].long()]
                tree_costs = 1.0 - (u_src * u_dst).sum(dim=-1).clamp(-1.0, 1.0)
            else:
                tree_costs = xs.new_ones((batch, parent_edges.shape[1]))
        phi, phi_out, node_labels, loss_mod, loss_bal, region_probs = hsw_module(
            scan_features, parent_edges, tree_costs, valid_mask=valid_mask)
    else:
        phi = xs.new_ones((batch, length))
        loss_mod = xs.new_zeros(())
    feat_in = bx * phi.unsqueeze(1)

    edge_mask = None
    if length > 1:
        if use_dynamic_tree:
            deltaA_child = batch_index_opr(deltaA, sorted_index)
            deltaA_parent = batch_index_opr(deltaA, parent_nodes)
            deltaA_sym = torch.sqrt((deltaA_child * deltaA_parent).clamp_min(1e-12))
            edge_mask = tree_valid.float()
            deltaA_bfs = deltaA_sym * F.pad(edge_mask, (1, 0), value=1.0).unsqueeze(1)
        else:
            deltaA_bfs = batch_index_opr(deltaA, sorted_index)
        coef = torch.ones_like(sorted_index, dtype=feat_in.dtype)
        feature_out = _Refine.apply(feat_in, deltaA_bfs, sorted_index, sorted_parent, sorted_child, coef)
    else:
        feature_out = feat_in

    if debug_info is not None:
        debug_info.clear()
        debug_info.update(
            feature_hw=(H, W), sequence_length=length,
            tree_edges=tree.detach().cpu(), parent_edges=parent_edges.detach().cpu(),
            phi_weights=phi.detach().cpu().unsqueeze(1),
        )
        if node_labels is not None:
            debug_info['node_labels'] = node_labels.detach().cpu()
        if region_probs is not None:
            debug_info['region_probs'] = region_probs.detach().cpu()
        if phi_out is not None:
            debug_info['phi_out'] = phi_out.detach().cpu()
        if edge_mask is not None:
            debug_info['edge_gate'] = edge_mask.detach().cpu()
        if use_dynamic_tree:
            debug_info['deform_params'] = deform_params.detach().cpu()
            debug_info['deformed_coords'] = centers.detach().cpu()
            debug_info['tree_edge_weights'] = None if tree_costs is None else tree_costs.detach().cpu()

    if capture_stats and (use_dynamic_tree or use_hsw):
        with torch.no_grad():
            stats = {}
            if use_dynamic_tree:
                stats.update({
                    'alpha': pruning_module.alpha.sigmoid(),
                    'ema_lambda': pruning_module.ema_logit.sigmoid(),
                    'deformation_relative_change': (
                        (scan_features - grid_features).norm(dim=-1)
                        / grid_features.norm(dim=-1).clamp_min(1e-6)
                    ).mean(),
                    'offset_mean': deform_params[..., :2].norm(dim=-1).mean(),
                })
                if use_8conn and length > 1:
                    src_e, dst_e = parent_edges.long().unbind(-1)
                    is_diag = ((src_e // W) != (dst_e // W)) & ((src_e % W) != (dst_e % W))
                    stats['diag_edge_fraction'] = is_diag.float().mean()
                next_state['deform_params'] = deform_params.detach()
                if graph_state is not None and length > 1:
                    present = pruning_module.edge_membership_general(
                        graph_state['tree_edges'], length, W, use_8conn=use_8conn)
                    kept = present.gather(
                        1, pruning_module.edge_ids_general(tree, W, use_8conn=use_8conn)).float().mean()
                    prev = graph_state['deform_params']
                    stats['tur'] = 1.0 - kept
                    stats['ndu'] = ((deform_params - prev).norm(dim=-1) / (prev.norm(dim=-1) + 1e-6)).mean()
            if use_hsw and hasattr(hsw_module, 'patch_stats'):
                stats.update(hsw_module.patch_stats, mod_loss=loss_mod.detach())
            if next_state is None:
                next_state = {}
            next_state['stats'] = stats

    normalized = h_norm(feature_out.transpose(-1, -2).contiguous())
    y = normalized * Cs[:, 0, 0].float().unsqueeze(-1)
    y = y + Ds.float().view(1, 1, -1) * xs.transpose(1, 2)
    y_normed = out_norm(y)
    if phi_out is not None:
        group_size = channels // phi_out.shape[-1]
        y_normed = y_normed * phi_out.repeat_interleave(group_size, dim=-1)
    y_out = y_normed.reshape(batch, H, W, channels).to(x.dtype)
    return y_out, next_state, loss_mod, loss_bal


class Tree_SSM(nn.Module):
    def __init__(
            self,
            d_model=96,
            d_state=1,
            ssm_ratio=2.0,
            ssm_rank_ratio=2.0,
            dt_rank='auto',
            act_layer=nn.SiLU,
            d_conv=3,
            conv_bias=True,
            dropout=0.0,
            bias=False,
            dt_min=0.001,
            dt_max=0.1,
            dt_init='random',
            dt_scale=1.0,
            dt_init_floor=1e-4,
            use_dynamic_tree=True,
            use_hsw=True,
            use_8conn=True,
            ema_inheritance=True,
            offset_step_scale=1.5,
            hsm_num_groups=16,
            differentiable_descriptors=True,
            **kwargs,
    ):
        factory_kwargs = {'device': None, 'dtype': None}
        super().__init__()
        d_expand = int(ssm_ratio * d_model)
        d_inner = int(min(ssm_rank_ratio, ssm_ratio) * d_model) if ssm_rank_ratio > 0 else d_expand
        self.dt_rank = math.ceil(d_model / 16) if dt_rank == 'auto' else dt_rank
        self.d_state = math.ceil(d_model / 6) if d_state == 'auto' else d_state
        self.d_conv = d_conv
        self.use_dynamic_tree = bool(use_dynamic_tree)
        self.use_hsw = bool(use_hsw)
        self.debug_capture = False
        self.capture_stats = False
        self.last_scan_debug = {}
        self.last_mechanism_stats = {}
        self.last_cat_loss = None

        self.out_norm = nn.LayerNorm(d_inner)
        self.h_norm = nn.LayerNorm(d_inner)

        self.K = 1
        self.K2 = self.K

        self.in_proj = nn.Linear(d_model, d_expand * 2, bias=bias, **factory_kwargs)
        self.act = act_layer()

        if self.d_conv > 1:
            self.conv2d = nn.Conv2d(
                in_channels=d_expand,
                out_channels=d_expand,
                groups=d_expand,
                bias=conv_bias,
                kernel_size=d_conv,
                padding=(d_conv - 1) // 2,
                **factory_kwargs,
            )

        x_proj = [
            nn.Linear(d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs)
            for _ in range(self.K)
        ]
        self.x_proj_weight = nn.Parameter(torch.stack([t.weight for t in x_proj], dim=0))

        self.out_proj = nn.Linear(d_expand, d_model, bias=bias, **factory_kwargs)
        self.dropout = nn.Dropout(dropout) if dropout > 0. else nn.Identity()

        dt_projs = [
            self.dt_init(self.dt_rank, d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, **factory_kwargs)
            for _ in range(self.K)
        ]
        self.dt_projs_weight = nn.Parameter(torch.stack([t.weight for t in dt_projs], dim=0))
        self.dt_projs_bias = nn.Parameter(torch.stack([t.bias for t in dt_projs], dim=0))

        self.A_logs = self.A_log_init(self.d_state, d_inner, copies=self.K2, merge=True)
        self.Ds = self.D_init(d_inner, copies=self.K2, merge=True)

        if self.use_dynamic_tree:
            self.deform_module = AdaptiveGraphDeformation(d_inner, offset_step_scale=offset_step_scale)
            self.pruning_module = DynamicGraphPruning(use_8conn=use_8conn, ema_inheritance=ema_inheritance)
        else:
            self.deform_module = None
            self.pruning_module = None

        if self.use_hsw:
            self.hsw_module = UnsupervisedHSM(
                d_inner, num_groups=hsm_num_groups, differentiable_descriptors=differentiable_descriptors)
        else:
            self.hsw_module = None

    @staticmethod
    def dt_init(dt_rank, d_inner, dt_scale=1.0, dt_init='random', dt_min=0.001, dt_max=0.1,
                dt_init_floor=1e-4, **factory_kwargs):
        dt_proj = nn.Linear(dt_rank, d_inner, bias=True, **factory_kwargs)
        dt_init_std = dt_rank ** -0.5 * dt_scale
        if dt_init == 'constant':
            nn.init.constant_(dt_proj.weight, dt_init_std)
        elif dt_init == 'random':
            nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError
        dt = torch.exp(
            torch.rand(d_inner, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            dt_proj.bias.copy_(inv_dt)
        return dt_proj

    @staticmethod
    def A_log_init(d_state, d_inner, copies=-1, device=None, merge=True):
        A = repeat(torch.arange(1, d_state + 1, dtype=torch.float32, device=device), 'n -> d n', d=d_inner).contiguous()
        A_log = torch.log(A)
        if copies > 0:
            A_log = repeat(A_log, 'd n -> r d n', r=copies)
            if merge:
                A_log = A_log.flatten(0, 1)
        A_log = nn.Parameter(A_log)
        A_log._no_weight_decay = True
        return A_log

    @staticmethod
    def D_init(d_inner, copies=-1, device=None, merge=True):
        D = torch.ones(d_inner, device=device)
        if copies > 0:
            D = repeat(D, 'n1 -> r n1', r=copies)
            if merge:
                D = D.flatten(0, 1)
        D = nn.Parameter(D)
        D._no_weight_decay = True
        return D

    def forward_core(self, x, channel_first=False, graph_state=None, valid_mask=None):
        if not channel_first:
            x = x.permute(0, 3, 1, 2).contiguous()
        if self.hsw_module is not None:
            self.hsw_module.capture_stats = self.capture_stats
        y, state, loss_mod, loss_bal = tree_scanning(
            x, self.x_proj_weight, None, self.dt_projs_weight, self.dt_projs_bias,
            self.A_logs, self.Ds, out_norm=self.out_norm, h_norm=self.h_norm,
            deform_module=self.deform_module, pruning_module=self.pruning_module,
            hsw_module=self.hsw_module, use_dynamic_tree=self.use_dynamic_tree,
            use_hsw=self.use_hsw, graph_state=graph_state,
            debug_info=self.last_scan_debug if self.debug_capture else None,
            capture_stats=self.capture_stats, valid_mask=valid_mask,
        )
        self.last_cat_loss = loss_bal
        if self.capture_stats and state is not None and 'stats' in state:
            self.last_mechanism_stats = state.pop('stats')
        return y, state, loss_mod

    def forward(self, x, graph_state=None, valid_mask=None, **kwargs):
        x = self.in_proj(x)
        x, z = x.chunk(2, dim=-1)
        z = self.act(z)
        if self.d_conv > 0:
            x = self.conv2d(x.permute(0, 3, 1, 2).contiguous())
        x = self.act(x)
        y, next_graph_state, loss_mod = self.forward_core(
            x, channel_first=(self.d_conv > 1), graph_state=graph_state, valid_mask=valid_mask)
        out = self.dropout(self.out_proj(y * z))
        return out, next_graph_state, loss_mod


class Permute(nn.Module):
    def __init__(self, *args):
        super().__init__()
        self.args = args

    def forward(self, x):
        return x.permute(*self.args)


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.,
                 channels_first=False):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        linear_cls = partial(nn.Conv2d, kernel_size=1, padding=0) if channels_first else nn.Linear
        self.fc1 = linear_cls(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = linear_cls(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))
