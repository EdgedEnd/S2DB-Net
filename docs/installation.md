# Installing S²DB-Net

The release targets Linux, Python 3.10.13, PyTorch 2.1.1, CUDA Toolkit 12.1 and MMCV 2.1.0. Training uses NCCL even when running on a single GPU. Evaluation uses one CUDA device.

## 1. Check the build environment

Install a compatible NVIDIA driver, the CUDA Toolkit with `nvcc`, a C++ compiler and Conda. Check that the GPU and compiler are visible in the shell used to build the extension.

```bash
nvidia-smi
nvcc --version
c++ --version
git clone https://github.com/EdgedEnd/S2DB-Net.git
cd S2DB-Net
conda create -n S2DB python=3.10.13 -y
conda activate S2DB
```

Use the same environment for installation, training and evaluation. If several toolkits are installed, set `CUDA_HOME` to the CUDA 12.1 directory and put its `bin` directory first in `PATH`.

## 2. Install the Python packages

Install PyTorch before the compiled MMCV wheel. The wheel index below targets PyTorch 2.1 and CUDA 12.1.

```bash
python -m pip install numpy==1.23.5
python -m pip install torch==2.1.1 torchvision==0.16.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install mmcv==2.1.0 --only-binary=mmcv -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.1/index.html
python -m pip install -r requirements.txt
python -m pip check
```

## 3. Build the selective scan extension

Build the included CUDA sources with the active environment's PyTorch headers. The build script imports PyTorch and uses `CUDA_HOME` to locate the compiler.

```bash
python -c "import torch; from torch.utils.cpp_extension import CUDA_HOME; print(torch.__version__, torch.version.cuda, CUDA_HOME)"
python -m pip install --no-build-isolation ./src/models/backbones/kernels/selective_scan
```

For a machine with limited build memory, set `MAX_JOBS=2` before the build. Rebuild the extension after changing PyTorch or the CUDA Toolkit.

## 4. Verify the installation

Run these checks from the repository root. The first command prints the visible GPU count and checks CUDA and NCCL. The remaining commands load the CUDA extension, the model imports and the entry points without starting training.

```bash
python -c "import torch; print(torch.cuda.device_count()); assert torch.cuda.is_available() and torch.distributed.is_nccl_available()"
python -c "import torch, mmcv.ops, mmdet, mmseg, triton, selective_scan_cuda_oflex"
python src/train.py --help
python src/evaluate.py --help
python -c "from mmengine.config import Config; print(Config.fromfile('src/configs/berlin.py').data)"
```

The default training configuration expects four visible GPUs. Set `CUDA_VISIBLE_DEVICES` to select devices. For a single GPU, use the city configuration override in the [training instructions](../README.md#training). If the data loader exhausts system resources, reduce `n_workers` to a positive integer in the same `training_setting` dictionary.

## 5. Prepare the inputs

Follow the [dataset instructions](../README.md#dataset-preparation) and [checkpoint instructions](../README.md#checkpoints). All default paths are relative to the repository root. Directory names are case-sensitive on Linux. Check that `data.root` and `data.gt_folder` match the city and mask directories on your machine.
