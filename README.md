# GTF-MOT

Official implementation of **Encoder-Level Temporal Fusion Transformers for Robust Multi-Object Tracking**.

Jinho Kim and Kuk-Jin Yoon

## Overview

We propose **Gated Temporal Fusion (GTF)**, an encoder-level temporal reasoning framework for robust multi-object tracking (MOT). Unlike approaches that primarily incorporate temporal information at the decoder stage, GTF integrates historical tracklet information directly into the Transformer encoder to improve temporal consistency and identity association.

The proposed framework consists of three main components:

- **Reliability-aware temporal memory:** maintains historical tracklet representations and accounts for their reliability.
- **Dual cross-attention:** spatially grounds historical features and injects them into current-frame encoder representations.
- **Adaptive gated temporal fusion:** selectively combines historical and current features. The paper introduces entropy regularization to mitigate premature gate saturation.

## Architecture

### Overall framework

![Overall GTF framework](assets/figure1.png)

*Figure 1. Overall pipeline of the proposed GTF framework.*

### GTF encoder layer

![GTF encoder layer](assets/figure2.png)

*Figure 2. Dual cross-attention and adaptive gated temporal fusion within the Transformer encoder.*

## Main Results

The following results are reported in the paper for the DanceTrack and SportsMOT test sets under settings with extra training data.

| Dataset | Method | HOTA | DetA | AssA | IDF1 |
|---|---|---:|---:|---:|---:|
| DanceTrack | MOTIP* | 72.0 | 81.8 | 63.5 | 78.4 |
| DanceTrack | MOTIP** | 73.7 | 82.6 | 65.9 | 78.4 |
| DanceTrack | MOTIP+GTF | **74.0** | **83.0** | **66.0** | **78.6** |
| SportsMOT | MOTIP | 75.2 | 86.5 | 65.4 | 78.2 |
| SportsMOT | MOTIP+GTF | **76.7** | **87.8** | **67.0** | **78.8** |

MOTIP\* denotes the baseline reproduced using the earlier version of the official MOTIP implementation. MOTIP\*\* denotes the improved results later reported in the official MOTIP repository with additional training refinements.

MOT17 results will be added after further verification.

## Installation

The current repository documents a Linux environment with Python 3.11, PyTorch 2.2.0, torchvision 0.17.0, and CUDA 11.8.

Please refer to [INSTALL.md](docs/INSTALL.md) for environment setup, CUDA extension compilation, and unit tests.

## Dataset Preparation

The benchmarks considered in the paper are:

- [MOT17](https://motchallenge.net/)
- [DanceTrack](https://github.com/DanceTrack/DanceTrack)
- [SportsMOT](https://github.com/MCG-NJU/SportsMOT)

Detailed dataset preparation instructions, including the extra training data used for the reported settings, will be provided with the verified experiment configurations.

## Training and Evaluation

The repository currently includes training and evaluation entry points, configuration files, and a SportsMOT training script. The code and configurations are being verified against the journal experiments. Exact reproduction commands for the reported results will be added after verification.

## Model Zoo

Pretrained checkpoints and corresponding configurations will be provided when available.

## Acknowledgements

This project is based on [MOTIP (Multiple Object Tracking as ID Prediction)](https://github.com/MCG-NJU/MOTIP). We thank the authors for releasing their code.

## License

See [LICENSE](LICENSE) for the license terms. Third-party components are subject to their respective licenses.

## Citation

If you find this work useful, please cite our paper. The full bibliographic information and BibTeX entry will be added upon publication.
