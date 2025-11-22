
# Adversarial Training for Image Classification

This repository contains the implementation, experiments, and trained model artifacts for a semester long Computer Vision project on **adversarial training**.  
The project evaluates how **CNN** models behave under **FGSM** and **PGD** adversarial attacks on the **MNIST** and **CIFAR-10** datasets, including adversarial training pipelines and saved models.

---

## Repository Structure

```
adversarial-training/
│
├── Artifacts/
│   ├── cifar_adversarial.pth
│   ├── cifar_baseline.pth
│   ├── mnist_adversarial.pth
│   ├── mnist_baseline.pth
│
├── MNIST.ipynb
├── CIFAR10.ipynb
│
├── utils.py
│
├── requirements.txt
├── LICENSE
└── .gitignore
```

---

## Project Overview

Deep learning models especially CNNs are highly effective at image classification but are vulnerable to **adversarial attacks**, where small, human imperceptible perturbations force incorrect predictions.

This project:

- Implements **FGSM** and **PGD** attacks in PyTorch  
- Trains baseline CNN models on MNIST & CIFAR-10  
- Trains **adversarially robust** models  
- Compares accuracy on clean vs adversarial images  
- Saves trained model weights under the `Artifacts/` directory  

---

## Features

### Implemented Attacks
- Fast Gradient Sign Method (FGSM)
- Projected Gradient Descent (PGD) with configurable ϵ, α, and steps

### Models Included
- MNIST baseline CNN  
- MNIST adversarially trained CNN  
- CIFAR-10 baseline CNN  
- CIFAR-10 adversarially trained CNN  

### Visualizations
- Clean vs adversarial images  
- Accuracy comparisons  
- Perturbation patterns  

---

## How to Run the Notebooks

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the MNIST experiments

```bash
jupyter notebook MNIST.ipynb
```

### 3. Run the CIFAR-10 experiments

```bash
jupyter notebook CIFAR10.ipynb
```

---

## 🗂 Model Artifacts

The `Artifacts/` folder contains trained PyTorch models:

| File | Description |
|------|-------------|
| `mnist_baseline.pth` | MNIST clean baseline model |
| `mnist_adversarial.pth` | MNIST adversarially trained model |
| `cifar_baseline.pth` | CIFAR-10 clean baseline model |
| `cifar_adversarial.pth` | CIFAR-10 adversarially trained model |

Load them in PyTorch:

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
baseline_state_dict = torch.load("/Artifacts/mnist_baseline.pth", map_location=device)
baseline_model_load.load_state_dict(baseline_state_dict)
```

---

## Results Summary

### **MNIST**
- Baseline: excellent clean accuracy, poor robustness  
- Adversarially trained: ~98% robust to FGSM & PGD  

### **CIFAR-10**
- Baseline: moderate clean accuracy, near‑zero robustness  
- Adversarial training improves robustness but lowers clean accuracy due to training shallower model on limited compute

---

## 📜 License

This project is licensed under the terms of the included **LICENSE** file.

---

## 🙌 Acknowledgments

Developed as part of **CSE 6367 – Computer Vision** class at The University of Texas at Arlington.
