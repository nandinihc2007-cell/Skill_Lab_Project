# Food Attribute Classification (Multi-Scale CNN)

A deep learning computer vision system that classifies food photographs by **cuisine** (multi-class) and **flavour profile** (multi-label) using a multi-scale ResNet-50 architecture, packaged with a FastAPI inference service and web UI.

---

## Overview

Single-scale Convolutional Neural Networks often struggle with food attribute recognition because **cuisine** relies on macro-level plating and dish structure, whereas **flavour** depends on micro-level surface textures such as spices, char marks, and glazes.

This project evaluates a standard pretrained **ResNet-50 baseline** against a **Multi-Scale ResNet-50 (`FoodAttributeClassifier`)** that fuses intermediate feature maps from `layer2`, `layer3`, and `layer4` via Global Average Pooling before passing concatenated representations (`3584` dimensions) into dual classification heads.

### Key Features
* **Multi-Task Dual-Head Architecture:** Simultaneously predicts primary cuisine (Cross-Entropy Loss) and multiple flavour attributes (`BCEWithLogitsLoss`).
* **Multi-Scale Feature Extraction:** Combines fine texture (`layer2`), ingredient-level (`layer3`), and global dish (`layer4`) representations to outperform single-scale baselines.
* **Automated Food-101 Attribute Mapping:** Maps the 101 dish classes in Food-101 to structured cuisine categories and multi-label flavour tags.
* **Comprehensive Evaluation Pipeline:** Tracks Top-1 accuracy, Top-5 accuracy, and per-class F1 scores across both baseline and multi-scale models.
* **Production-Ready Inference API:** FastAPI service featuring strict image upload validation (MIME type, magic bytes, file size limits), YAML-driven configuration, and singleton model caching.

