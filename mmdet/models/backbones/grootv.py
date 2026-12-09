"""UIS-Mamba++ backbone built on GrootV/Tree-SSM with IGS and Unsupervised HSM."""

import torch
import torch.nn as nn
import torch.utils.checkpoint as checkpoint
from mmcv.runner import BaseModule
from timm.models.layers import DropPath, trunc_normal_
from torch.nn.modules.utils import _pair as to_2tuple

from ..builder import BACKBONES
from .box_coder import pointwhCoder
from .ms_deform_attn_func import MSDeformAttnFunction
from .tree_scanning import Tree_SSM


class to_channels_first(nn.Module):
    def forward(self, x):
        return x.permute(0, 3, 1, 2)


class to_channels_last(nn.Module):
    def forward(self, x):
        return x.permute(0, 2, 3, 1)


def build_norm_layer(dim, norm_layer, in_format='channels_last', out_format='channels_last', eps=1e-6):
    layers = []
    norm_layer = norm_layer.upper()
    if norm_layer == 'BN':
        if in_format == 'channels_last':
            layers.append(to_channels_first())
        layers.append(nn.BatchNorm2d(dim))
        if out_format == 'channels_last':
            layers.append(to_channels_last())
    elif norm_layer == 'LN':
        if in_format == 'channels_first':
            layers.append(to_channels_last())
        layers.append(nn.LayerNorm(dim, eps=eps))
        if out_format == 'channels_first':
            layers.append(to_channels_first())
    else:
        raise NotImplementedError(f'Unsupported norm_layer: {norm_layer}')
    return nn.Sequential(*layers)


def build_act_layer(act_layer):
    if act_layer == 'ReLU':
        return nn.ReLU(inplace=True)
    if act_layer == 'SiLU':
        return nn.SiLU(inplace=True)
    if act_layer == 'GELU':
        return nn.GELU()
    raise NotImplementedError(f'Unsupported act_layer: {act_layer}')


class StemLayer(nn.Module):
    def __init__(self, in_chans=3, out_chans=80, act_layer='GELU', norm_layer='BN'):
        super().__init__()
        self.conv1 = nn.Conv2d(in_chans, out_chans // 2, kernel_size=3, stride=2, padding=1)
        self.norm1 = build_norm_layer(out_chans // 2, norm_layer, 'channels_first', 'channels_first')
        self.act = build_act_layer(act_layer)
        self.conv2 = nn.Conv2d(out_chans // 2, out_chans, kernel_size=3, stride=2, padding=1)
        self.norm2 = build_norm_layer(out_chans, norm_layer, 'channels_first', 'channels_last')

    def forward(self, x):
        return self.norm2(self.conv2(self.act(self.norm1(self.conv1(x)))))


class PatchEmbed(nn.Module):
    def __init__(self, img_size=224, patch_size=16, patch_count=14, in_chans=3, embed_dim=768, with_norm=False):
        super().__init__()
        patch_stride = img_size // patch_count
        patch_pad = (patch_stride * (patch_count - 1) + patch_size - img_size) // 2
        self.img_size = to_2tuple(img_size)
        self.patch_size = to_2tuple(patch_size)
        self.num_patches = patch_count * patch_count
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=self.patch_size, stride=patch_stride, padding=patch_pad)
        if with_norm:
            self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x, **kwargs):
        x = self.proj(x).flatten(2).transpose(1, 2)
        if hasattr(self, 'norm'):
            x = self.norm(x)
        return x


class Simple_Patch(nn.Module):
    def __init__(self, offset_embed, img_size=224, patch_size=2, patch_pixel=3, patch_count=14,
                 in_chans=3, embed_dim=192, another_linear=False, use_GE=False, local_feature=False, with_norm=False):
        super().__init__()
        self.H, self.W = patch_count, patch_count
        self.num_patches = patch_count * patch_count
        self.another_linear = another_linear
        if self.another_linear:
            self.patch_embed = PatchEmbed(
                img_size, 1 if local_feature else patch_size, patch_count, in_chans, embed_dim, with_norm=with_norm)
            self.act = nn.GELU() if use_GE else nn.Identity()
            self.offset_predictor = nn.Linear(embed_dim, offset_embed, bias=False)
        else:
            self.patch_embed = PatchEmbed(img_size, 1 if local_feature else patch_size, patch_count, in_chans, offset_embed)
        self.img_size, self.patch_size, self.patch_pixel, self.patch_count = img_size, patch_size, patch_pixel, patch_count
        self.in_chans, self.embed_dim = in_chans, embed_dim

    def reset_offset(self):
        target = self.offset_predictor if self.another_linear else self.patch_embed.proj
        nn.init.constant_(target.weight, 0)
        if getattr(target, 'bias', None) is not None:
            nn.init.constant_(target.bias, 0)

    @torch.cuda.amp.autocast(enabled=False)
    def forward(self, x):
        _, _, H, W = x.shape
        img = x
        x = self.patch_embed(x)
        pred_offset = self.offset_predictor(self.act(x)) if self.another_linear else x.contiguous()
        output_size = (H // self.patch_size, W // self.patch_size)
        return self.get_output(img, pred_offset, img_size=(H, W), output_size=output_size), output_size


class Simple_DePatch(Simple_Patch):
    def __init__(self, box_coder, show_dim=4, **kwargs):
        super().__init__(show_dim, **kwargs)
        self.box_coder = box_coder
        self.register_buffer('value_level_start_index', torch.as_tensor([0], dtype=torch.long))
        self.output_proj = nn.Linear(self.in_chans * self.patch_pixel * self.patch_pixel, self.embed_dim)
        self.with_norm = bool(kwargs.get('with_norm', False))
        if self.with_norm:
            self.norm = nn.LayerNorm(self.embed_dim)

    def get_output(self, img, pred_offset, img_size, output_size):
        B = img.shape[0]
        value_spatial_shapes = torch.as_tensor(img_size, dtype=torch.long, device=pred_offset.device).view(1, 2)
        num_pts = self.patch_pixel * self.patch_pixel * output_size[0] * output_size[1]
        sample_location = self.box_coder(pred_offset, img_size=img_size, output_size=output_size)
        sampling_locations = sample_location.view(B, num_pts, 1, 1, 1, 2).to(torch.float)
        attention_weights = torch.ones((B, num_pts, 1, 1, 1), device=img.device)
        x = img.view(B, self.in_chans, 1, -1).transpose(1, 3).contiguous()
        output = MSDeformAttnFunction.apply(
            x, value_spatial_shapes, self.value_level_start_index, sampling_locations, attention_weights, 1)
        output = self.output_proj(
            output.view(B, output_size[0] * output_size[1], self.in_chans * self.patch_pixel * self.patch_pixel))
        return self.norm(output) if self.with_norm else output


class DePatchDownsampleLayer(nn.Module):
    def __init__(self, channels, norm_layer='LN', img_size=224):
        super().__init__()
        patch_size, patch_pixel = 2, 3
        patch_count = img_size // patch_size
        wh_bias = torch.tensor(5.0 / 3.0).sqrt().log()
        self.box_coder = pointwhCoder(
            input_size=img_size, patch_count=patch_count, weights=(1., 1., 1., 1.),
            pts=patch_pixel, tanh=True, wh_bias=wh_bias)
        self.depatch = Simple_DePatch(
            box_coder=self.box_coder, show_dim=4, img_size=img_size, patch_size=patch_size,
            patch_pixel=patch_pixel, patch_count=patch_count, in_chans=channels, embed_dim=2 * channels,
            another_linear=True, use_GE=True, local_feature=False, with_norm=True)
        self.depatch.reset_offset()

    def forward(self, x):
        x, (H, W) = self.depatch(x.permute(0, 3, 1, 2).contiguous())
        B, _, C = x.shape
        return x.view(B, H, W, C)


class DownsampleLayer(nn.Module):
    def __init__(self, channels, norm_layer='LN', img_size=224):
        super().__init__()
        self.conv = nn.Conv2d(channels, 2 * channels, kernel_size=3, stride=2, padding=1, bias=False)
        self.norm = build_norm_layer(2 * channels, norm_layer, 'channels_first', 'channels_last')

    def forward(self, x):
        return self.norm(self.conv(x.permute(0, 3, 1, 2)))


class MLPLayer(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer='GELU', drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = build_act_layer(act_layer)
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))


class GrootVLayer(nn.Module):
    def __init__(self, channels, mlp_ratio=4., drop=0., norm_layer='LN', drop_path=0.,
                 act_layer='GELU', post_norm=False, layer_scale=None, with_cp=False,
                 use_dynamic_tree=True, use_hsw=True, use_8conn=True, ema_inheritance=True,
                 offset_step_scale=1.5, hsm_num_groups=16, differentiable_descriptors=True):
        super().__init__()
        self.channels = channels
        self.mlp_ratio = mlp_ratio
        self.with_cp = with_cp
        self.post_norm = post_norm

        self.norm1 = build_norm_layer(channels, 'LN')
        self.TreeSSM = Tree_SSM(
            d_model=channels,
            d_state=1,
            ssm_ratio=2,
            ssm_rank_ratio=2,
            dt_rank='auto',
            act_layer=nn.SiLU,
            d_conv=3,
            conv_bias=False,
            dropout=0.0,
            use_dynamic_tree=use_dynamic_tree,
            use_hsw=use_hsw,
            use_8conn=use_8conn,
            ema_inheritance=ema_inheritance,
            offset_step_scale=offset_step_scale,
            hsm_num_groups=hsm_num_groups,
            differentiable_descriptors=differentiable_descriptors,
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = build_norm_layer(channels, 'LN')
        self.mlp = MLPLayer(channels, int(channels * mlp_ratio), act_layer=act_layer, drop=drop)
        self.layer_scale = layer_scale is not None
        if self.layer_scale:
            self.gamma1 = nn.Parameter(layer_scale * torch.ones(channels))
            self.gamma2 = nn.Parameter(layer_scale * torch.ones(channels))

    def forward(self, x, graph_state=None, valid_mask=None):
        def _inner_forward(inp, state):
            if not self.layer_scale:
                if self.post_norm:
                    tree_out, next_state, loss_mod = self.TreeSSM(inp, graph_state=state, valid_mask=valid_mask)
                    inp = inp + self.drop_path(self.norm1(tree_out))
                    inp = inp + self.drop_path(self.norm2(self.mlp(inp)))
                else:
                    tree_out, next_state, loss_mod = self.TreeSSM(
                        self.norm1(inp), graph_state=state, valid_mask=valid_mask)
                    inp = inp + self.drop_path(tree_out)
                    inp = inp + self.drop_path(self.mlp(self.norm2(inp)))
                return inp, next_state, loss_mod
            if self.post_norm:
                tree_out, next_state, loss_mod = self.TreeSSM(inp, graph_state=state, valid_mask=valid_mask)
                inp = inp + self.drop_path(self.gamma1 * self.norm1(tree_out))
                inp = inp + self.drop_path(self.gamma2 * self.norm2(self.mlp(inp)))
            else:
                tree_out, next_state, loss_mod = self.TreeSSM(
                    self.norm1(inp), graph_state=state, valid_mask=valid_mask)
                inp = inp + self.drop_path(self.gamma1 * tree_out)
                inp = inp + self.drop_path(self.gamma2 * self.mlp(self.norm2(inp)))
            return inp, next_state, loss_mod

        if self.with_cp and x.requires_grad and not self.TreeSSM.use_dynamic_tree:
            x = checkpoint.checkpoint(lambda v: _inner_forward(v, None)[0], x)
            return x, None, x.sum() * 0.0
        return _inner_forward(x, graph_state)


class GrootVBlock(nn.Module):
    def __init__(self, channels, depth, downsample=True, mlp_ratio=4., drop=0., drop_path=0.,
                 act_layer='GELU', norm_layer='LN', post_norm=False, layer_scale=None,
                 with_cp=False, use_depatch=False, img_size=224, use_dynamic_tree=True,
                 use_hsw=True, use_8conn=True, ema_inheritance=True, offset_step_scale=1.5,
                 hsm_num_groups=16, differentiable_descriptors=True):
        super().__init__()
        self.channels = channels
        self.depth = depth
        self.post_norm = post_norm
        self.center_feature_scale = False

        self.blocks = nn.ModuleList([
            GrootVLayer(
                channels=channels,
                mlp_ratio=mlp_ratio,
                drop=drop,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                act_layer=act_layer,
                norm_layer=norm_layer,
                post_norm=post_norm,
                layer_scale=layer_scale,
                with_cp=with_cp,
                use_dynamic_tree=use_dynamic_tree,
                use_hsw=use_hsw,
                use_8conn=use_8conn,
                ema_inheritance=ema_inheritance,
                offset_step_scale=offset_step_scale,
                hsm_num_groups=hsm_num_groups,
                differentiable_descriptors=differentiable_descriptors,
            ) for i in range(depth)
        ])
        self.norm = build_norm_layer(channels, 'LN')
        if downsample:
            ds_cls = DePatchDownsampleLayer if use_depatch else DownsampleLayer
            self.downsample = ds_cls(channels=channels, norm_layer=norm_layer, img_size=img_size)
        else:
            self.downsample = None

    def forward(self, x, return_wo_downsample=False, return_aux_loss=False, valid_mask=None):
        graph_state = None
        aux_losses, bal_losses = [], []
        for blk in self.blocks:
            x, graph_state, loss_mod = blk(x, graph_state=graph_state, valid_mask=valid_mask)
            if loss_mod is not None:
                aux_losses.append(loss_mod)
            bal_loss = getattr(blk.TreeSSM, 'last_cat_loss', None)
            if bal_loss is not None:
                bal_losses.append(bal_loss)
        self._last_cat_loss = torch.stack(bal_losses).mean() if bal_losses else None
        if not self.post_norm or self.center_feature_scale:
            x = self.norm(x)
        x_ = x
        if self.downsample is not None:
            x = self.downsample(x)
        aux_loss = torch.stack(aux_losses).mean() if aux_losses else x.sum() * 0.0
        if return_wo_downsample:
            return (x, x_, aux_loss) if return_aux_loss else (x, x_)
        return (x, aux_loss) if return_aux_loss else x


class GrootV(nn.Module):
    def __init__(self,
                 channels=80,
                 depths=(2, 2, 9, 2),
                 num_classes=7,
                 mlp_ratio=4.,
                 drop_rate=0.,
                 drop_path_rate=0.2,
                 drop_path_type='linear',
                 act_layer='GELU',
                 norm_layer='LN',
                 layer_scale=None,
                 post_norm=False,
                 with_cp=False,
                 cls_scale=1.5,
                 use_depatch=False,
                 img_size=224,
                 use_dynamic_tree=True,
                 use_hsw=True,
                 use_8conn=True,
                 ema_inheritance=True,
                 offset_step_scale=1.5,
                 hsm_num_groups=16,
                 differentiable_descriptors=True,
                 mask_padding=True,
                 loss_mod_weight=0.1,
                 **kwargs):
        super().__init__()
        self.num_classes = num_classes
        self.num_levels = len(depths)
        self.depths = list(depths)
        self.channels = channels
        self.num_features = int(channels * 2 ** (self.num_levels - 1))
        self.post_norm = post_norm
        self.mlp_ratio = mlp_ratio
        self.dims = [channels * (2 ** i) for i in range(self.num_levels)]
        self.img_size = img_size
        self.loss_mod_weight = float(loss_mod_weight)
        self.use_padding_mask = bool(mask_padding)
        self._last_aux_losses = []
        self._last_cat_losses = []
        self._runtime_img_metas = None
        self._runtime_input_hw = None

        self.patch_embed = StemLayer(3, channels, act_layer=act_layer, norm_layer=norm_layer)
        self.pos_drop = nn.Dropout(p=drop_rate)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(self.depths))]
        if drop_path_type == 'uniform':
            dpr = [drop_path_rate] * sum(self.depths)

        self.levels = nn.ModuleList()
        for i in range(self.num_levels):
            stage_img_size = img_size // (4 * (2 ** i))
            self.levels.append(GrootVBlock(
                channels=self.dims[i],
                depth=self.depths[i],
                mlp_ratio=self.mlp_ratio,
                drop=drop_rate,
                drop_path=dpr[sum(self.depths[:i]):sum(self.depths[:i + 1])],
                act_layer=act_layer,
                norm_layer=norm_layer,
                post_norm=post_norm,
                downsample=(i < self.num_levels - 1),
                layer_scale=layer_scale,
                with_cp=with_cp,
                use_depatch=use_depatch,
                img_size=stage_img_size,
                use_dynamic_tree=use_dynamic_tree,
                use_hsw=use_hsw,
                use_8conn=use_8conn,
                ema_inheritance=ema_inheritance,
                offset_step_scale=offset_step_scale,
                hsm_num_groups=hsm_num_groups,
                differentiable_descriptors=differentiable_descriptors,
            ))

        self.conv_head = nn.Sequential(
            nn.Conv2d(self.num_features, int(self.num_features * cls_scale), kernel_size=1, bias=False),
            build_norm_layer(int(self.num_features * cls_scale), 'BN', 'channels_first', 'channels_first'),
            build_act_layer(act_layer),
        )
        self.head = nn.Linear(int(self.num_features * cls_scale), num_classes) if num_classes > 0 else nn.Identity()
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.num_layers = len(self.depths)
        self.apply(self._init_weights)
        for module in self.modules():
            if isinstance(module, Tree_SSM):
                if module.deform_module is not None:
                    module.deform_module.reset_deformation()
                if module.hsw_module is not None:
                    module.hsw_module.reset_modulation()

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def set_runtime_context(self, img_metas=None, input_hw=None, **kwargs):
        self._runtime_img_metas = img_metas
        self._runtime_input_hw = input_hw

    def _build_valid_mask(self, H, W, batch, device):
        if not self.use_padding_mask or self._runtime_img_metas is None or self._runtime_input_hw is None:
            return None
        in_h, in_w = self._runtime_input_hw
        valid_mask = torch.zeros((batch, H, W), dtype=torch.bool, device=device)
        for b in range(min(batch, len(self._runtime_img_metas))):
            meta = self._runtime_img_metas[b]
            if isinstance(meta, dict) and 'img_shape' in meta:
                img_h, img_w = meta['img_shape'][:2]
                hv = max(1, min(H, int(round(img_h * H / max(in_h, 1)))))
                wv = max(1, min(W, int(round(img_w * W / max(in_w, 1)))))
                valid_mask[b, :hv, :wv] = True
            else:
                valid_mask[b] = True
        return valid_mask

    def forward_features_seq_out(self, x, return_aux_losses=False):
        x = self.pos_drop(self.patch_embed(x))
        seq_out, aux_losses, bal_losses = [], [], []
        for level in self.levels:
            B, H, W, _ = x.shape
            valid_mask = self._build_valid_mask(H, W, B, x.device)
            x, x_, aux_loss = level(x, return_wo_downsample=True, return_aux_loss=True, valid_mask=valid_mask)
            seq_out.append(x_)
            aux_losses.append(aux_loss)
            if getattr(level, '_last_cat_loss', None) is not None:
                bal_losses.append(level._last_cat_loss)
        self._last_cat_losses = bal_losses if self.training else []
        return (seq_out, aux_losses) if return_aux_losses else seq_out

    def forward(self, x):
        x = self.pos_drop(self.patch_embed(x))
        for level in self.levels:
            x = level(x)
        x = self.avgpool(self.conv_head(x.permute(0, 3, 1, 2)))
        return self.head(torch.flatten(x, 1))


class Backbone_GrootV(GrootV):
    def __init__(self, out_indices=(0, 1, 2, 3), pretrained=None, norm_layer='ln', **kwargs):
        kwargs.update(norm_layer=norm_layer)
        super().__init__(**kwargs)
        self.out_indices = out_indices
        self.channel_first = norm_layer.lower() in ('bn', 'ln2d')
        for i in out_indices:
            layer = build_norm_layer(
                dim=self.dims[i],
                norm_layer=norm_layer,
                in_format='channels_last',
                out_format='channels_first' if self.channel_first else 'channels_last',
                eps=1e-6,
            )
            self.add_module(f'outnorm{i}', layer)
        del self.head, self.conv_head, self.avgpool
        self.load_pretrained(pretrained)

    def load_pretrained(self, ckpt=None, key='model'):
        if ckpt is None:
            return
        payload = torch.load(ckpt, map_location='cpu')
        state = payload[key] if isinstance(payload, dict) and key in payload else payload
        self.load_state_dict(state, strict=False)

    def forward(self, x):
        try:
            seq_out, aux_losses = self.forward_features_seq_out(x, return_aux_losses=True)
        finally:
            self._runtime_img_metas = None
            self._runtime_input_hw = None
        self._last_aux_losses = aux_losses if self.training else []
        outputs = []
        for i, out in enumerate(seq_out):
            if i in self.out_indices:
                out = getattr(self, f'outnorm{i}')(out)
                if not self.channel_first:
                    out = out.permute(0, 3, 1, 2)
                outputs.append(out.contiguous())
        return outputs

    def consume_aux_loss(self):
        if not self._last_aux_losses:
            return None
        losses = self._last_aux_losses
        self._last_aux_losses = []
        if self.loss_mod_weight == 0.0:
            return None
        return torch.stack(losses).mean() * self.loss_mod_weight

    def consume_cat_loss(self):
        if not self._last_cat_losses:
            return None
        losses = self._last_cat_losses
        self._last_cat_losses = []
        if not any(loss.requires_grad for loss in losses):
            return None
        return torch.stack(losses).mean()


@BACKBONES.register_module()
class MM_GrootV(BaseModule, Backbone_GrootV):
    def __init__(self, *args, **kwargs):
        BaseModule.__init__(self)
        Backbone_GrootV.__init__(self, *args, **kwargs)
