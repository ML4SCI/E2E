## Symmetry Discovery with Kolmogorov-Arnold Networks

This repository contains the code for a GSoC project with ML4SCI, focused on discovering hidden symmetries in physical systems using Kolmogorov-Arnold Networks (KANs).

-----

### Project Overview

This project explores deep learning frameworks to uncover hidden symmetries and their corresponding conservation laws from data. We implement two architectures enhanced with KANs for their function-fitting and interpretability advantages:

1.  **LaLiGAN with KANs**: An implementation of the Latent Space Symmetry Discovery framework that maps data to a latent space where symmetries become linear.
2.  **DecorrelVAE with KANs**: A Decorrelating Variational Autoencoder that disentangles invariant (e.g., mass) and equivariant (e.g., momentum) features into separate latent spaces.

-----

### Repository Contents

#### 1\. `hidden_transformation_given_symmetry.ipynb`

  * **Objective**: Implements the LaLiGAN framework to discover the rotational symmetry of the Lotka-Volterra equations.
  * **Method**: Uses a KAN-based autoencoder to learn a coordinate transformation that linearizes the symmetry. The Lie group generator is fixed, allowing the autoencoder to learn the corresponding latent space structure via adversarial training.
  * **Outcome**: Successfully learns the rotational symmetry and visualizes the original, latent, and transformed phase spaces.

#### 2\. `e2e_decorKAN.ipynb`

  * **Objective**: Implements a DecorrelVAE to disentangle invariant and equivariant features and symbolically discover the formula for the invariant mass.
  * **Method**: A learned mask routes features to respective latent spaces, while a KAN-based mass predictor acts as an adversary to force a clean separation.
  * **Outcome**: The model successfully disentangles the features, and the KAN architecture allows for the extraction of the precise, interpretable formula for the conserved quantity ($mass = x^2 + y^2$).

-----

### How to Run

1.  **Clone the repository.**
2.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```
3.  **Launch Jupyter Notebook** and open either notebook file to explore the models.
