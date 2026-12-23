import math

import torch
from torch import nn
from torch.nn import functional as F


class PLA(nn.Module):
    def __init__(self, embed_dim, num_heads=8, num_points=8, num_geo_heads=4, dropout=0.1):
        super().__init__()
        if num_heads <= 0 or embed_dim % num_heads or num_points <= 0:
            raise ValueError("Invalid attention dimensions")
        if not isinstance(num_geo_heads, int) or not 0 <= num_geo_heads <= num_heads:
            raise ValueError("Invalid number of geometric heads")
        self.num_heads = num_heads
        self.num_geo_heads = num_geo_heads
        self.num_points = num_points
        self.head_dim = embed_dim // num_heads
        self.sampling_offsets = nn.Linear(embed_dim, num_heads * num_points * 2)
        self.attention_weights = nn.Linear(embed_dim, num_heads * num_points)
        self.output_proj = nn.Linear(embed_dim, embed_dim)
        self.norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.constant_(self.sampling_offsets.weight, 0.0)
        nn.init.constant_(self.sampling_offsets.bias, 0.0)
        nn.init.xavier_uniform_(self.attention_weights.weight)
        nn.init.constant_(self.attention_weights.bias, 0.0)
        nn.init.xavier_uniform_(self.output_proj.weight)
        nn.init.constant_(self.output_proj.bias, 0.0)

        num_context = self.num_heads - self.num_geo_heads
        if num_context:
            with torch.no_grad():
                bias = self.sampling_offsets.bias.view(self.num_heads, self.num_points, 2)
                angle = torch.arange(num_context, device=bias.device, dtype=bias.dtype)
                angle *= 2 * math.pi / num_context
                directions = torch.stack((angle.cos(), angle.sin()), dim=-1)

                radii = torch.linspace(
                    0.25, 2.0, self.num_points, device=bias.device, dtype=bias.dtype
                )
                bias[self.num_geo_heads :].copy_(directions[:, None] * radii[None, :, None])

    def forward(
        self,
        query_feats,
        reference_points,
        img_feats_map,
        batch_inds,
        geo_radius=None,
        geo_valid=None,
    ):
        n = len(query_feats)
        batch_size, _, height, width = img_feats_map.shape
        offsets = self.sampling_offsets(query_feats).reshape(n, self.num_heads, self.num_points, 2)
        weights = (
            self.attention_weights(query_feats)
            .reshape(n, self.num_heads, self.num_points)
            .softmax(dim=-1)
        )
        cell_to_grid = offsets.new_tensor((2 / width, 2 / height))
        effective = offsets * cell_to_grid

        g = self.num_geo_heads
        if g:
            radius = geo_radius[:, None, None, :]

            divisor = torch.where(radius > 0, radius, torch.ones_like(radius))
            geometric = radius * torch.tanh(offsets[:, :g] / divisor)
            geometric = torch.where(geo_valid[:, None, None, None], geometric, effective[:, :g])
            effective = torch.cat((geometric, effective[:, g:]), dim=1)

        locations = reference_points[:, None, None, :] + effective
        output = torch.zeros_like(query_feats)
        for b in range(batch_size):
            mask = batch_inds == b
            if not mask.any():
                continue
            feature = img_feats_map[b].reshape(self.num_heads, self.head_dim, height, width)
            grid = locations[mask].permute(1, 0, 2, 3)
            sampled = F.grid_sample(
                feature, grid, mode="bilinear", padding_mode="zeros", align_corners=False
            )

            weighted = (sampled * weights[mask].permute(1, 0, 2)[:, None]).sum(-1)
            output[mask] = weighted.permute(2, 0, 1).flatten(1).to(output.dtype)

        return self.norm(query_feats + self.dropout(self.output_proj(output)))

    @staticmethod
    @torch.no_grad()
    def project_with_jacobian(batch, b, xyz, calib, pixel_to_norm):

        def field(name, default):
            return (
                xyz.new_tensor(default)
                if name not in batch
                else torch.as_tensor(batch[name][b], dtype=xyz.dtype, device=xyz.device)
            )

        angle = field("noise_rot", 0.0)
        c, s = angle.cos(), angle.sin()
        zero, one = torch.zeros_like(c), torch.ones_like(c)
        rot_inv = torch.stack((c, s, zero, -s, c, zero, zero, zero, one)).reshape(3, 3)
        signs = torch.stack((1 - 2 * field("flip_y", 0.0), 1 - 2 * field("flip_x", 0.0), one))
        inv = signs[:, None] * rot_inv / field("noise_scale", 1.0)
        clean = (xyz - field("noise_translate", 0.0).reshape(-1)) @ inv.T

        def matrix(m):
            return torch.as_tensor(m, device=xyz.device, dtype=xyz.dtype)

        if "trans_lidar_to_cam" in batch and "trans_cam_to_img" in batch:
            rect_mat = matrix(batch["trans_lidar_to_cam"][b])[:3]
            p = matrix(batch["trans_cam_to_img"][b])[:2]
        else:
            rect_mat = matrix(calib.R0) @ matrix(calib.V2C)
            p = matrix(calib.P2)[:2]
        rect = clean @ rect_mat[:, :3].T + rect_mat[:, 3]
        z = rect[:, 2:3]
        uv = (rect @ p[:, :3].T + p[:, 3]) / z

        linear = rect_mat[:, :3] @ inv
        jac = ((p[:, :3] @ linear) - uv[:, :, None] * linear[2]) / z[:, :, None]
        return clean, uv, z[:, 0], jac * pixel_to_norm[:, None]
