# Foundation Models for End-to-End Event Reconstruction

![GSoC 2025](https://img.shields.io/badge/GSoC-2025-orange)
![ML4Sci](https://img.shields.io/badge/ML4Sci-blue)
![License](https://img.shields.io/badge/License-MIT-green.svg)

<p align="center">
  <img src="images/image-1.png" width="800" alt="Project Banner" />
</p>

**GSoC 2025 Project for ML4SCI | [Official Project Link](https://ml4sci.org/gsoc/2025/proposal_E2E7.html)**

This repository contains the official code for my [Google Summer of Code 2025 project](https://summerofcode.withgoogle.com/programs/2025/projects/qZDekrLE) with the Machine Learning for Science (ML4SCI) organization. The goal is to develop and benchmark self-supervised foundation models for end-to-end particle reconstruction in the CMS experiment.

**Author:** Aaditya Porwal  
**Mentors:** Sergei Gleyzer, Diptarko Choudhury, Eric Reinhardt, Ruchi Chudasama  
**Read my Progress on Medium:** **[Foundation Models for End-to-End Event Reconstruction](https://medium.com/@aadityaporwal234/foundation-models-for-end-to-end-event-reconstruction-for-the-cms-experiment-08f2e1a45487)**

---

## 📝 About The Project

At the Large Hadron Collider (LHC), the accurate identification and reconstruction of particles and jets are crucial for new physics searches. This project contributes to the **End-to-End Deep Learning (E2E) initiative** within the CMS experiment by evaluating a modern **self-supervised foundation model** against a traditional **supervised baseline**. The project covers both classification (Quark vs. Gluon jets) and regression (jet mass and pT) tasks to analyze the effectiveness of these approaches in data-limited scenarios.

## 🔬 Methodology Overview

The core of this project is a comparative study between two training paradigms using a ResNet-15 architecture on the Quark-Gluon dataset:

1.  **Supervised Baseline:** The model is trained from scratch using only the available labeled data. This serves as the performance benchmark.
2.  **Self-Supervised Learning (SSL):** A foundation model is first **pre-trained** on unlabeled data using contrastive learning frameworks (SimCLR with NTXent loss, and VICReg). The resulting powerful feature encoder is then evaluated via **linear probing** on downstream tasks using a small fraction of labeled data.

## 💻 Notebooks and Code

This repository provides a set of Jupyter notebooks to reproduce the experiments for pre-training, classification, and regression. The notebooks are organized by task and training strategy.

-----

## 📊 Key Results

Performance was evaluated by training on varying percentages of labeled data and testing on a fixed, held-out set.

### **Regression (Mean Absolute Error)**

The MAE metric shows the model's average error in predicting jet mass and pT. Lower is better.

| Target Variable | Labeled Data | Self-Supervised MAE | Supervised Baseline MAE |
| :--- | :--- | ---:| ---:|
| **MASS** | 1% | 20.2417 | 20.3302 |
| **MASS** | 10% | 19.3553 | 19.5291 |
| **MASS** | 25% | 18.9364 | 18.9880 |
| **MASS** | 50% | 18.6915 | 17.8018 |
| **MASS** | 100% | 18.5610 | 17.2157 |
| **PT** | 1% | 4.8885 | 4.8736 |
| **PT** | 10% | 4.5764 | 4.1730 |
| **PT** | 25% | 4.3403 | 3.9876 |
| **PT** | 50% | 4.1481 | 3.5416 |
| **PT** | 100% | 4.0841 | 3.0765 |

### **Classification (ROC AUC Score)**

The model's ability to distinguish between Quark and Gluon jets is quantified by the ROC AUC score, where higher is better. The current self-supervised results for SimCLR and VICReg were generated via linear probing. Full fine-tuning will be implemented later, in conjunction with a larger dataset.

| Labeled Data | Supervised (Baseline) AUC | SimCLR (NTXent) AUC | VICReg (3-Layer Head) AUC |
| :--- | :--- | :--- | :--- |
| **1%** | 0.6881 | 0.6378 | 0.6231 |
| **10%** | 0.7522 | 0.7262 | 0.7206 |
| **25%** | 0.7687 | 0.7328 | 0.7044 |
| **50%** | 0.7734 | 0.7361 | 0.7111 |
| **100%** | 0.7753 | 0.7375 | 0.7222 |

-----

## 💡 Conclusion

The results from this initial phase have successfully established a robust training and evaluation pipeline.

  * **For Regression:** The supervised baseline currently shows a clear advantage, especially on the **pT task**, where its performance scales effectively with more data. The self-supervised model is competitive on the more challenging **MASS task**, particularly in low-data scenarios.
  * **For Classification:** The supervised model again sets a strong benchmark.

These findings are expected for initial experiments on a smaller pre-training dataset. The next steps will focus on scaling up the self-supervised approach by using larger datasets and deeper model architectures (like ResNet-50), where the benefits of pre-training are expected to become much more significant.

## 📄 License

This project is licensed under the MIT License.