# Activation Function Comparison (ReLU vs LeakyReLU vs ELU)

## Overview
This project demonstrates how different activation functions affect
the training behavior and performance of a neural network.

A simple neural network is trained on the "Digits dataset" using
three activation functions:
- ReLU
- LeakyReLU
- ELU

An interactive "Streamlit web interface" allows users to select
an activation function and view its accuracy and training time.


## Objectives
- Compare ReLU, LeakyReLU, and ELU activation functions
- Analyze accuracy and training time differences
- Visualize performance using a Streamlit interface
- Understand the impact of activation choice in neural networks


## Activation Functions Compared
- ReLU – Fast convergence, simple, but can cause dead neurons
- LeakyReLU – Allows small gradients for negative inputs
- ELU – Smooth negative values for stable learning


## Dataset
- Digits Dataset (scikit-learn)
- 1,797 samples
- 64 features (8×8 pixel images)
- 10 output classes (digits 0–9)


## Tech Stack
- Python
- PyTorch
- Scikit-learn
- Streamlit
- Matplotlib


## Installation
```bash
pip install -r requirements.txt
