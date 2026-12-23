from contextlib import nullcontext

import numpy as np
import torch

from .. import backbones_image
from ..backbones_image import img_neck
from .detector3d_template import Detector3DTemplate


def checkpoint_types():
    if not hasattr(torch.serialization, "safe_globals"):
        return nullcontext()
    scalar_types = [np.core.multiarray.scalar, np.dtype]
    scalar_types.extend(type(np.dtype(dtype)) for dtype in (np.int64, np.float32, np.float64))
    return torch.serialization.safe_globals(scalar_types)


class PAAF(Detector3DTemplate):
    def __init__(self, model_cfg, num_class, dataset):
        super().__init__(model_cfg=model_cfg, num_class=num_class, dataset=dataset)
        self.module_topology = [
            "image_backbone",
            "neck",
            "vfe",
            "backbone_3d",
            "map_to_bev_module",
            "pfe",
            "backbone_2d",
            "dense_head",
            "point_head",
            "roi_head",
        ]

        self.module_list = self.build_networks()

    def build_image_backbone(self, model_info_dict):
        if self.model_cfg.get("IMAGE_BACKBONE", None) is None:
            return None, model_info_dict
        image_backbone_module = backbones_image.__all__[self.model_cfg.IMAGE_BACKBONE.NAME](
            model_cfg=self.model_cfg.IMAGE_BACKBONE
        )
        image_backbone_module.init_weights()
        model_info_dict["module_list"].append(image_backbone_module)

        return image_backbone_module, model_info_dict

    def build_neck(self, model_info_dict):
        if self.model_cfg.get("NECK", None) is None:
            return None, model_info_dict
        neck_module = img_neck.__all__[self.model_cfg.NECK.NAME](model_cfg=self.model_cfg.NECK)
        model_info_dict["module_list"].append(neck_module)

        return neck_module, model_info_dict

    def load_params_from_file(self, filename, logger, to_cpu=False, pre_trained_path=None):
        with checkpoint_types():
            return super().load_params_from_file(filename, logger, to_cpu, pre_trained_path)

    def load_params_with_optimizer(self, filename, to_cpu=False, optimizer=None, logger=None):
        with checkpoint_types():
            return super().load_params_with_optimizer(filename, to_cpu, optimizer, logger)

    def forward(self, batch_dict):
        batch_dict["dataset"] = self.dataset.dataset_cfg["DATASET"]
        for cur_module in self.module_list:
            batch_dict = cur_module(batch_dict)
        if self.training:
            loss, tb_dict, disp_dict = self.get_training_loss()

            ret_dict = {"loss": loss}
            return ret_dict, tb_dict, disp_dict
        else:
            pred_dicts, recall_dicts = self.post_processing(batch_dict)
            return pred_dicts, recall_dicts

    def get_training_loss(self):
        disp_dict = {}
        loss = 0

        loss_rpn, tb_dict = self.dense_head.get_loss()
        loss_rcnn, tb_dict = self.roi_head.get_loss(tb_dict)

        loss = loss + loss_rpn + loss_rcnn

        if hasattr(self.backbone_3d, "get_loss"):
            loss_backbone3d, tb_dict = self.backbone_3d.get_loss(tb_dict)
            loss += loss_backbone3d

        return loss, tb_dict, disp_dict
