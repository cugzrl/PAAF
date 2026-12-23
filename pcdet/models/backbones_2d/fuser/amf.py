from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

from .pla import PLA


class AMF(nn.Module):
    def __init__(
        self,
        voxel_channels,
        mid_channels,
        out_channels,
        voxel_stride,
        voxel_layer,
        pc_range,
        voxel_size,
        pla_config,
    ):
        super().__init__()
        self.voxel_stride = voxel_stride
        self.voxel_layer = voxel_layer
        self.register_buffer(
            "point_cloud_range",
            torch.as_tensor(pc_range, dtype=torch.float32).view(-1),
            persistent=False,
        )
        self.register_buffer(
            "voxel_size",
            torch.as_tensor(voxel_size, dtype=torch.float32).view(-1),
            persistent=False,
        )

        norm_1d_layer = partial(nn.BatchNorm1d, eps=1e-3, momentum=0.01)

        self.voxel_transform = nn.Sequential(
            nn.Linear(voxel_channels, mid_channels),
            norm_1d_layer(mid_channels),
            nn.ReLU(inplace=True),
        )

        self.depth_emb = nn.Sequential(nn.Linear(3, 64), nn.Tanh(), nn.Linear(64, 1), nn.Sigmoid())

        self.shared_layers_lidar = nn.Sequential(
            nn.Linear(mid_channels, 256),
            nn.ReLU(),
            nn.Linear(256, mid_channels),
            norm_1d_layer(mid_channels),
        )

        self.shared_layers_image = nn.Sequential(
            nn.Linear(mid_channels, 256),
            nn.ReLU(),
            nn.Linear(256, mid_channels),
            norm_1d_layer(mid_channels),
        )

        self.pla = PLA(mid_channels, **pla_config)
        self.fusion_gate = nn.Sequential(nn.Linear(mid_channels * 2, mid_channels), nn.Sigmoid())
        self.fuse_conv = nn.Sequential(
            nn.Linear(mid_channels, out_channels),
            norm_1d_layer(out_channels),
            nn.ReLU(inplace=True),
        )

    def voxel_centers(self, indices):
        cells = indices[:, 1:].flip(1).to(self.voxel_size.dtype)
        return (cells + 0.5) * self.voxel_stride * self.voxel_size + self.point_cloud_range[:3]

    def projected_image_prior(self, batch_dict, batch_index, img_feats_map, voxels_3d):
        height_feat, width_feat = img_feats_map.shape[-2:]
        height_img, width_img = batch_dict["images"].shape[-2:]
        with torch.cuda.amp.autocast(enabled=False):
            image_to_grid = voxels_3d.new_tensor((2 / width_img, 2 / height_img))
            clean_xyz, pixels, depth, jac = self.pla.project_with_jacobian(
                batch_dict, batch_index, voxels_3d, batch_dict["calib"][batch_index], image_to_grid
            )

            references = (pixels + 0.5) * image_to_grid - 1
            image_hw = batch_dict.get("image_shape")
            content_wh = (
                voxels_3d.new_tensor((width_img, height_img))
                if image_hw is None
                else torch.as_tensor(
                    image_hw[batch_index], device=pixels.device, dtype=pixels.dtype
                ).flip(0)
            )
            valid = (
                (depth > 0)
                & torch.isfinite(depth)
                & (pixels >= -0.5).all(dim=1)
                & (pixels < content_wh - 0.5).all(dim=1)
            )
            radius = None
            if self.pla.num_geo_heads:

                half_size = self.voxel_size * (self.voxel_stride / 2)
                radius = jac.abs() @ half_size
                valid = valid & torch.isfinite(radius).all(dim=1)
                radius = torch.where(valid[:, None], radius, torch.zeros_like(radius))
            references = references.clamp(-1, 1).nan_to_num(nan=0)

        feature_stride = pixels.new_tensor((width_img / width_feat, height_img / height_feat))
        lookup = (pixels / feature_stride).long()
        lookup_ok = (
            (lookup[:, 0] >= 0)
            & (lookup[:, 0] < width_feat)
            & (lookup[:, 1] >= 0)
            & (lookup[:, 1] < height_feat)
        )
        image_prior = torch.zeros(
            (voxels_3d.shape[0], img_feats_map.shape[0]), device=img_feats_map.device
        )
        uv = lookup[lookup_ok]
        image_prior[lookup_ok] = img_feats_map[:, uv[:, 1], uv[:, 0]].T.to(image_prior.dtype)
        modulation = self.depth_emb(torch.nan_to_num(clean_xyz, posinf=0, neginf=0))
        image_prior = image_prior * modulation
        return image_prior, references, radius, valid

    def align_image_features(self, voxels, batch_dict, image_map, lidar):
        batch_indices = voxels.indices[:, 0]
        centers = self.voxel_centers(voxels.indices)
        prior = centers.new_empty(len(centers), image_map.size(1))
        references = centers.new_empty(len(centers), 2)
        radius = torch.empty_like(references) if self.pla.num_geo_heads else None
        valid = torch.empty_like(batch_indices, dtype=torch.bool)
        for batch_index in range(batch_dict["batch_size"]):
            mask = batch_indices == batch_index
            image_prior, points, bounds, visible = self.projected_image_prior(
                batch_dict, batch_index, image_map[batch_index], centers[mask]
            )
            prior[mask] = image_prior
            references[mask] = points
            valid[mask] = visible
            if radius is not None:
                radius[mask] = bounds
        image = self.shared_layers_image(prior)
        return image + self.pla(lidar, references, image_map, batch_indices, radius, valid)

    def forward(self, voxels, batch_dict):
        image_map = batch_dict["pia_image_features"][self.voxel_layer - 1]
        lidar = self.shared_layers_lidar(self.voxel_transform(voxels.features))
        image = self.align_image_features(voxels, batch_dict, image_map, lidar)
        gate = self.fusion_gate(torch.cat((lidar, image), dim=1))
        fused = self.fuse_conv(F.relu(lidar + gate * image))
        return voxels.replace_feature(fused)
