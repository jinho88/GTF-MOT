
# GTF-MOT

Official implementation of
**Encoder-Level Temporal Fusion Transformers
for Robust Multi-Object Tracking**.

Jinho Kim and Kuk-Jin Yoon

## Overview

We propose Gated Temporal Fusion (GTF),
an encoder-level temporal reasoning framework
for robust multi-object tracking.

GTF consists of three main components:

- Reliability-aware temporal memory
- Dual cross-attention
- Adaptive gated temporal fusion with
  entropy regularization

The proposed framework integrates historical
tracklet information directly into the
Transformer encoder.

## Architecture

<!-- Add the architecture figure here. -->

## Main Results

| Dataset | Method | HOTA | AssA | IDF1 |
|---|---|---:|---:|---:|
| DanceTrack | MOTIP* | 72.0 | 63.5 | 78.4 |
| DanceTrack | MOTIP+GTF | 74.0 | 66.0 | 78.6 |
| SportsMOT | MOTIP | 75.2 | 65.4 | 78.2 |
| SportsMOT | MOTIP+GTF | 76.7 | 67.0 | 78.8 |

MOTIP* denotes the baseline reproduced using the earlier version of the official MOTIP implementation.
The DanceTrack and SportsMOT comparisons
shown above use extra data.

## Installation

Installation instructions will be provided.

## Dataset Preparation

- MOT17
- DanceTrack
- SportsMOT

## Training

Training commands will be provided.

## Evaluation

Evaluation commands will be provided.

## Model Zoo

Pretrained checkpoints will be provided
when available.

## Acknowledgements

This project is based on MOTIP:
https://github.com/MCG-NJU/MOTIP

We thank the authors for releasing their code.

## Citation

Citation information will be updated
upon publication.
