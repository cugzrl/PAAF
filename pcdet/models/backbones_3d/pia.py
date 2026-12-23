from functools import partial

import spconv.pytorch as spconv
import torch
from torch import nn

from ..backbones_2d.fuser.amf import AMF
from ...utils.spconv_utils import replace_feature
from .spconv_backbone import post_act_block


class PIA(nn.Module):
    def __init__(self, model_cfg, input_channels, grid_size, **kwargs):
        super().__init__()
        if "point_cloud_range" in kwargs and not torch.allclose(
            torch.as_tensor(kwargs["point_cloud_range"], dtype=torch.float32),
            torch.as_tensor(model_cfg.PC_RANGE, dtype=torch.float32),
        ):
            raise ValueError("PIA PC_RANGE must match the dataset POINT_CLOUD_RANGE")
        if "voxel_size" in kwargs and not torch.allclose(
            torch.as_tensor(kwargs["voxel_size"], dtype=torch.float32),
            torch.as_tensor(model_cfg.VOXEL_SIZE, dtype=torch.float32),
        ):
            raise ValueError("PIA VOXEL_SIZE must match the dataset VOXEL_SIZE")
        self.sparse_shape = grid_size[::-1] + [1, 0, 0]
        norm_fn = partial(nn.BatchNorm1d, eps=1e-3, momentum=0.01)
        fusion = partial(
            AMF,
            pc_range=model_cfg.PC_RANGE,
            voxel_size=model_cfg.VOXEL_SIZE,
            pla_config=dict(model_cfg.PLA),
        )
        self.conv_input = spconv.SparseSequential(
            spconv.SubMConv3d(input_channels, 16, 3, padding=1, bias=False, indice_key="subm1"),
            norm_fn(16),
            nn.ReLU(),
        )
        self.img_levels = range(4)
        channels = (32, 64, 128, 128)
        self.lateral_convs_fpn = self.image_projections((256,) * 4, channels)
        block = partial(post_act_block, norm_fn=norm_fn)
        self.conv1 = spconv.SparseSequential(block(16, 16, 3, padding=1, indice_key="subm1"))
        self.fuse_layer1 = fusion(16, 32, 16, 1, 1)
        self.conv2 = self.encoder_stage(block, 16, 32, 2)
        self.fuse_layer2 = fusion(32, 64, 32, 2, 2)
        self.conv3 = self.encoder_stage(block, 32, 64, 3)
        self.fuse_layer3 = fusion(64, 128, 64, 4, 3)
        self.conv4 = self.encoder_stage(block, 64, 64, 4, padding=(0, 1, 1))
        self.fuse_layer4 = fusion(64, 128, 64, 8, 4)
        self.deconv1 = spconv.SparseSequential(
            block(64, 64, 3, indice_key="spconv4", conv_type="inverseconv"),
            block(64, 64, 3, padding=1, indice_key="de_subm1"),
            block(64, 64, 3, padding=1, indice_key="de_subm1"),
        )
        self.de_fuse_layer1 = fusion(64, 128, 64, 4, 3)
        self.down_fuse_from_s4_to_s8 = spconv.SparseSequential(
            block(
                64,
                64,
                3,
                stride=2,
                padding=(0, 1, 1),
                indice_key="spconv4_fuse",
                conv_type="spconv",
            )
        )
        self.conv_out = spconv.SparseSequential(
            spconv.SparseConv3d(
                64,
                128,
                (3, 1, 1),
                stride=(2, 1, 1),
                padding=model_cfg.get("last_pad", 0),
                bias=False,
                indice_key="spconv_down2",
            ),
            norm_fn(128),
            nn.ReLU(),
        )
        self.num_point_features = 128
        self.backbone_channels = {"x_conv1": 16, "x_conv2": 32, "x_conv3": 64, "x_conv4": 64}

    def _load_from_state_dict(self, state_dict, prefix, *args):
        for key in list(state_dict):
            if key.startswith(prefix + "lateral_convs_res.") or (
                key.startswith(prefix) and key.endswith((".point_cloud_range", ".voxel_size"))
            ):
                state_dict.pop(key)
        super()._load_from_state_dict(state_dict, prefix, *args)

    @staticmethod
    def image_projections(inputs, outputs):
        return nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1),
                nn.BatchNorm2d(cout, eps=1e-3, momentum=0.01),
                nn.ReLU(),
            )
            for cin, cout in zip(inputs, outputs)
        )

    @staticmethod
    def encoder_stage(block, cin, cout, level, padding=1):
        return spconv.SparseSequential(
            block(
                cin,
                cout,
                3,
                stride=2,
                padding=padding,
                indice_key=f"spconv{level}",
                conv_type="spconv",
            ),
            block(cout, cout, 3, padding=1, indice_key=f"subm{level}"),
            block(cout, cout, 3, padding=1, indice_key=f"subm{level}"),
        )

    @staticmethod
    def coordinate_aligned_add(
        base_sp: spconv.SparseConvTensor, add_sp: spconv.SparseConvTensor
    ) -> spconv.SparseConvTensor:

        if add_sp is None:
            return base_sp
        if base_sp.indices.numel() == 0 or add_sp.indices.numel() == 0:
            return base_sp

        if (list(base_sp.spatial_shape) != list(add_sp.spatial_shape)) or (
            base_sp.batch_size != add_sp.batch_size
        ):
            return base_sp

        Z, Y, X = base_sp.spatial_shape
        stride_y = X
        stride_z = Y * X
        stride_b = Z * Y * X

        base_idx = base_sp.indices.to(dtype=torch.long)
        add_idx = add_sp.indices.to(dtype=torch.long)
        base_lin = (
            base_idx[:, 0] * stride_b
            + base_idx[:, 1] * stride_z
            + base_idx[:, 2] * stride_y
            + base_idx[:, 3]
        )
        add_lin = (
            add_idx[:, 0] * stride_b
            + add_idx[:, 1] * stride_z
            + add_idx[:, 2] * stride_y
            + add_idx[:, 3]
        )

        order = torch.argsort(add_lin)
        add_lin_sorted = add_lin[order]
        add_feat_sorted = add_sp.features[order]

        pos = torch.searchsorted(add_lin_sorted, base_lin)

        valid = pos < add_lin_sorted.numel()
        hit = valid.clone()
        if valid.any():
            hit[valid] = add_lin_sorted[pos[valid]] == base_lin[valid]

        add_to_base = base_sp.features.new_zeros(base_sp.features.shape)
        if hit.any():
            add_to_base[hit] = add_feat_sorted[pos[hit]]

        return replace_feature(base_sp, base_sp.features + add_to_base)

    def forward(self, batch_dict):
        batch_dict["pia_image_features"] = [
            conv(batch_dict["image_fpn"][level])
            for level, conv in zip(self.img_levels, self.lateral_convs_fpn)
        ]
        x = spconv.SparseConvTensor(
            features=batch_dict["voxel_features"],
            indices=batch_dict["voxel_coords"].int(),
            spatial_shape=self.sparse_shape,
            batch_size=batch_dict["batch_size"],
        )
        s1 = self.fuse_layer1(self.conv1(self.conv_input(x)), batch_dict)
        s2 = self.fuse_layer2(self.conv2(s1), batch_dict)
        s4 = self.fuse_layer3(self.conv3(s2), batch_dict)
        s8 = self.fuse_layer4(self.conv4(s4), batch_dict)

        refined4 = self.de_fuse_layer1(self.deconv1(s8), batch_dict) + s4
        det8 = self.coordinate_aligned_add(s8, self.down_fuse_from_s4_to_s8(refined4))

        batch_dict.update(
            {
                "encoded_spconv_tensor": self.conv_out(det8),
                "encoded_spconv_tensor_stride": 8,
                "multi_scale_3d_features": {
                    "x_conv1": s1,
                    "x_conv2": s2,
                    "x_conv3": refined4,
                    "x_conv4": det8,
                },
                "multi_scale_3d_strides": {
                    "x_conv1": 1,
                    "x_conv2": 2,
                    "x_conv3": 4,
                    "x_conv4": 8,
                },
            }
        )
        return batch_dict
