"""CUDA unit tests for UIS-Mamba++ (IGS + HSM)."""

import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import torch

from mmdet.models.backbones.grootv import Backbone_GrootV
from mmdet.models.backbones.tree_scanning import DynamicGraphPruning, Tree_SSM


def test_8conn_edge_index_roundtrip():
    pruning = DynamicGraphPruning(use_8conn=True)
    for H, W in [(1, 5), (5, 1), (2, 2), (3, 4), (7, 9)]:
        edges, _ = pruning.grid_edges_8conn(H, W, torch.device('cuda'))
        idx = pruning.edge_to_candidate_index(edges.unsqueeze(0), H, W, use_8conn=True).squeeze(0)
        expected = torch.arange(edges.shape[0], device=edges.device)
        torch.testing.assert_close(idx, expected)
        rev_idx = pruning.edge_to_candidate_index(edges.flip(-1).unsqueeze(0), H, W, use_8conn=True).squeeze(0)
        torch.testing.assert_close(rev_idx, expected)


def test_unsupervised_tree_ssm_init_and_gradients():
    torch.manual_seed(7)
    base = Tree_SSM(d_model=16, d_state=1, use_dynamic_tree=False, use_hsw=False).cuda()
    ours = Tree_SSM(
        d_model=16, d_state=1, use_dynamic_tree=True, use_hsw=True,
        use_8conn=True, ema_inheritance=True, hsm_num_groups=8,
        differentiable_descriptors=True,
    ).cuda()
    ours.load_state_dict(base.state_dict(), strict=False)

    x = torch.randn(2, 7, 9, 16, device='cuda', requires_grad=True)
    y_base, _, _ = base(x)
    valid = torch.ones(2, 7, 9, dtype=torch.bool, device='cuda')
    valid[1, 6:, :] = False

    y_nopad, state1, loss_mod1 = ours(x, valid_mask=torch.ones_like(valid))
    rel_diff = (y_nopad - y_base).norm() / y_base.norm()
    assert rel_diff < 0.35, f'Unexpected init drift: {rel_diff:.4f}'

    y_b2, _, loss_mod2 = ours(y_nopad, graph_state=state1, valid_mask=valid)
    loss_bal = ours.last_cat_loss
    (y_b2.square().mean() + 0.1 * (loss_mod1 + loss_mod2) + loss_bal).backward()

    for name, param in [
        ('alpha', ours.pruning_module.alpha),
        ('ema_logit', ours.pruning_module.ema_logit),
        ('deform_w', ours.deform_module.deform_predictor[-1].weight),
        ('sample_w', ours.deform_module.sample_weight_proj.bias),
        ('router_w', ours.hsw_module.router[-1].weight),
        ('cat_emb', ours.hsw_module.category_embeddings),
        ('phi_in_w', ours.hsw_module.phi_in_proj.weight),
        ('phi_out_w', ours.hsw_module.phi_out_head[-1].weight),
    ]:
        assert param.grad is not None and torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0, name


def test_backbone_train_and_eval():
    torch.manual_seed(11)
    backbone = Backbone_GrootV(
        channels=16, depths=(1, 2, 2, 1), use_dynamic_tree=True, use_hsw=True,
        use_8conn=True, ema_inheritance=True, hsm_num_groups=8,
        differentiable_descriptors=True, mask_padding=True, loss_mod_weight=0.1,
    ).cuda()
    img = torch.randn(2, 3, 64, 64, device='cuda')
    metas = [{'img_shape': (64, 64, 3)}, {'img_shape': (48, 56, 3)}]

    backbone.train()
    backbone.set_runtime_context(img_metas=metas, input_hw=(64, 64))
    outs = backbone(img)
    assert len(outs) == 4
    aux = backbone.consume_aux_loss()
    bal = backbone.consume_cat_loss()
    assert aux is not None and bal is not None
    (sum(o.square().mean() for o in outs) + aux + bal).backward()

    backbone.eval()
    with torch.no_grad():
        backbone.set_runtime_context(img_metas=metas, input_hw=(64, 64))
        eval_outs = backbone(img)
    assert all(torch.isfinite(o).all() for o in eval_outs)


if __name__ == '__main__':
    test_8conn_edge_index_roundtrip()
    test_unsupervised_tree_ssm_init_and_gradients()
    test_backbone_train_and_eval()
    print('ALL UIS-MAMBA++ UNSUPERVISED CUDA UNIT TESTS PASSED!')
