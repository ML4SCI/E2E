# Explicit Equivariance/Invariance Disentanglement

A PyTorch implementation for learning interpretable equivariant and invariant molecular and image representations through explicit feature separation.

## Overview

This project implements a novel approach for explicitly separating equivariant and invariant features in neural networks. Unlike traditional methods that learn symmetry-aware representations implicitly, our approach uses a learnable mask to explicitly allocate features into:

- **Equivariant branch (z_e)**: Features that transform predictably under symmetry operations (rotations, translations)
- **Invariant branch (z_i)**: Features that remain unchanged under transformations

The key innovation is using **oracle-guided learning** where rotation-invariant prediction tasks (molecular properties, image energy) provide natural learning pressure to discover which features should be invariant versus equivariant.

## Architecture

- **Dual-branch network** with learnable feature mask
- **Position-aware molecular GNN** that integrates 3D coordinates with chemical features
- **Semi-supervised learning** using only 5% labeled data
- **Explicit symmetry losses** to enforce equivariance/invariance properties

## Datasets & Results

### Rotated MNIST
- **Task**: Digit classification on randomly rotated images
- **Oracle**: Image energy norm (rotation-invariant)

### QM9 Molecules  
- **Task**: Molecular property prediction with 3D coordinate awareness
- **Oracle**: Atomization energy (rotation-invariant)

## Quick Start

### Prerequisites
```bash
pip install -r requirements.txt
```

### Training
```
python main.py
```

This will train our approach on both datasets for 100 epochs and save results to runs/ directory.

