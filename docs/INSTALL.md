# Installation

The tested Linux environment uses Python 3.11, PyTorch 2.2.0, torchvision 0.17.0 and CUDA 11.8.
Run the commands below from the repository root.

```bash
conda create -n motip-dca python=3.11 -y
conda activate motip-dca
python -m pip install torch==2.2.0 torchvision==0.17.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
```

## Deformable attention

To build the CUDA extension, make a CUDA 11.8 toolkit with `nvcc` and a compatible C++ compiler available to this environment. The build uses the visible GPU's compute capability. Set `CUDA_HOME` to the toolkit location if PyTorch cannot find it.

```bash
python -m pip install --no-build-isolation ./models/ops
python -c 'import torch, MultiScaleDeformableAttention as op; print(torch.version.cuda, op.__file__)'
```

GPU training and inference use the compiled extension when installed. The PyTorch implementation uses `grid_sample` on CPU or when the extension is unavailable. Multi-GPU training uses NCCL on Linux.

## Tests

```bash
python -m unittest discover -s tests -v
```

The suite checks the epoch shuffle, group ownership and state reuse, one-frame gradients, checkpoint loading, and the ordered ID training path. The 1×1 GroupNorm backward test runs when CUDA is available.
