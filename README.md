# 🚘 PAAF

PAAF is a camera-LiDAR 3D object detector for infrastructure-side perception. It is built on [OpenPCDet](https://github.com/open-mmlab/OpenPCDet).

The released training setting is the infrastructure split of [DAIR-V2X](https://github.com/AIR-THU/DAIR-V2X), stored in KITTI layout, with classes `Car`, `Pedestrian`, and `Cyclist`.

## 🔭 Overview

The detector fuses LiDAR voxels and image features with three modules: Progressive Image-voxel Alignment (PIA), Projection-guided Local Aggregation (PLA), and Adaptive Modality Fusion (AMF).

<p align="center">
  <img src="docs/figures/framework.png" alt="Overall framework of PAAF" width="90%">
</p>

<p align="center">
  <img src="docs/figures/method_detail.png" alt="Projection-guided local aggregation and adaptive modality fusion" width="90%">
</p>

Qualitative comparison on the bird's-eye view. Black boxes are ground truth and yellow boxes are predictions.

<p align="center">
  <img src="docs/figures/bev_visualization.png" alt="BEV detection visualization" width="90%">
</p>


## 🧩 Method

| Module | Implementation |
| --- | --- |
| PIA | `pcdet/models/backbones_3d/pia.py` |
| PLA | `pcdet/models/backbones_2d/fuser/pla.py` |
| AMF | `pcdet/models/backbones_2d/fuser/amf.py` |
| Detector | `pcdet/models/detectors/paaf.py` |
| Image tower | frozen ResNet-50 + FPN |
| Config | `tools/cfgs/dair/paaf.yaml` |

## 🛠️ Installation

Tested with Python 3.8, PyTorch 2.0.1, CUDA 11.7, spconv 2.3.6, and mmcv-full 1.7.1. The versions in `requirements.txt` match that environment. See `docs/` for additional setup notes and dataset layout details.

```bash
conda create -n paaf python=3.8 -y
conda activate paaf

pip install torch==2.0.1+cu117 torchvision==0.15.2+cu117 --extra-index-url https://download.pytorch.org/whl/cu117
pip install spconv-cu117==2.3.6
pip install mmcv-full==1.7.1 -f https://download.openmmlab.com/mmcv/dist/cu117/torch2.0/index.html
pip install -r requirements.txt

python setup.py develop
```

`python setup.py develop` compiles the CUDA ops (`iou3d_nms`, `roiaware_pool3d`, `roipoint_pool3d`, `pointnet2`). A C++/CUDA compiler and a matching CUDA toolkit are required.

Download the image-backbone weights:

```bash
mkdir -p checkpoints
wget -P checkpoints https://download.pytorch.org/models/resnet50-19c8e357.pth
```

## 📦 Data Preparation

### 1. Download DAIR-V2X

Download the infrastructure-side subset (`single-infrastructure-side`) and its official split file from [DAIR-V2X](https://github.com/AIR-THU/DAIR-V2X). The raw folders used by the converter are `image`, `velodyne`, `calib/camera_intrinsic`, `calib/virtuallidar_to_camera`, and the lidar labels.

### 2. Convert to KITTI format

Run the official converter from the root of the DAIR-V2X repository. The example assumes that PAAF and DAIR-V2X are sibling directories. The default class merge maps `Bus`, `Van`, and `Truck` into `Car`. This codebase trains and evaluates `Car`, `Pedestrian`, and `Cyclist`.

```bash
python tools/dataset_converter/dair2kitti.py \
    --source-root ./data/single-infrastructure-side \
    --target-root ../PAAF/data/dair-kitti \
    --split-path data/split_datas/single-infrastructure-split-data.json \
    --label-type lidar \
    --sensor-view infrastructure
```

Place the converted dataset at `data/dair-kitti` inside this repository. The loader accepts `.jpg` or `.png` images and `float32` point clouds with four values `(x, y, z, intensity)`.

```
data/dair-kitti
├── ImageSets
│   ├── train.txt
│   └── val.txt
└── training
    ├── calib
    ├── image_2
    ├── label_2
    └── velodyne
```

Each `calib/*.txt` file must contain KITTI keys `P2`, `R0_rect`, and `Tr_velo_to_cam`. Each `label_2/*.txt` line follows the KITTI object format. Sample ids in `ImageSets` match the file stems, for example `000000`. The detector keeps points inside the camera field of view.

### 3. Generate info files and the GT database

From the repository root:

```bash
python -m pcdet.datasets.kitti.kitti_dataset create_kitti_infos \
    tools/cfgs/dataset_configs/dair_kitti_dataset.yaml
```

An optional third argument overrides the data directory. The default is `data/dair-kitti`. This writes:

- `dair_infos_train.pkl`, `dair_infos_val.pkl`, `dair_infos_trainval.pkl`
- `dair_dbinfos_train.pkl`
- `gt_database/`

Image GT-sampling reads the 2D boxes stored in these info files and pastes the corresponding image crops during training.

## 🚀 Training

The point-cloud range is `[0, -40, -4, 184, 40, 4]` in meters. The dataset and PIA use the same 0.1 m voxel size, giving a grid of 1840  800  80.

Run training and evaluation from `tools/` so the relative dataset and ResNet paths resolve correctly. KITTI evaluation uses Numba to compile rotated IoU kernels. If your Python environment provides a CUDA toolkit under `cuda_home`, run this in the same shell before training or evaluation.

```bash
toolkit="$(python -c 'import sys; print(sys.prefix)')/cuda_home"
if [ -f "$toolkit/nvvm/lib64/libnvvm.so" ]; then
    export CUDA_HOME="$toolkit"
    export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$CUDA_HOME/nvvm/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
```

Single GPU:

```bash
cd tools
python train.py --cfg_file cfgs/dair/paaf.yaml --batch_size 4 --epochs 60 --workers 4 --seed 42 --logger_iter_interval 10
```

Multiple GPUs:

```bash
cd tools
python -m torch.distributed.launch --nproc_per_node=4 train.py \
    --launcher pytorch \
    --tcp_port 18888 \
    --cfg_file cfgs/dair/paaf.yaml \
    --batch_size 16 \
    --workers 4
```

`--batch_size` is the total batch size and is split across GPUs. Override any config value without editing the yaml:

```bash
python train.py --cfg_file cfgs/dair/paaf.yaml --set OPTIMIZATION.NUM_EPOCHS 30
```

## 📈 Evaluation

```bash
cd tools
python test.py \
    --cfg_file cfgs/dair/paaf.yaml \
    --ckpt ../output/dair/paaf/default/ckpt/checkpoint_epoch_60.pth \
    --batch_size 4
```

The metric is the KITTI AP protocol on the validation split (`ImageSets/val.txt`), reported at the standard difficulties for `Car`, `Pedestrian`, and `Cyclist`. Add `--save_to_file` to write the prediction txt files under the experiment directory.

## Acknowledgements

This repository is built on [OpenPCDet](https://github.com/open-mmlab/OpenPCDet) and uses [spconv](https://github.com/traveller59/spconv), [MMCV](https://github.com/open-mmlab/mmcv), and the [DAIR-V2X](https://github.com/AIR-THU/DAIR-V2X) dataset. Please also cite those projects when you use this code.

## 📝 Citation

```bibtex
@misc{paaf2026,
  title = {PAAF},
  howpublished = {\url{https://github.com/cugzrl/PAAF}},
  year = {2026}
}
```

## 📄 License

The codebase is released under the Apache License 2.0. See [LICENSE](LICENSE). It includes code from OpenPCDet, which is also Apache 2.0.
