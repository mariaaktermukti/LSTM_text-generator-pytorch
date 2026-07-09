# 📖 LSTM Next-Word Prediction (The Last Train Journey)

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org)
[![NLTK](https://img.shields.io/badge/NLTK-3.9+-green.svg)](https://nltk.org)

This repository contains a complete implementation of a **Long Short-Term Memory (LSTM) network** built with PyTorch for **next-word prediction**. The model is trained on a custom narrative short story called *"The Last Train Journey"*, making it a practical introduction to Language Modeling and Text Generation.

## Objective
The primary goal is to predict the most probable next word given a sequence of preceding words. The model learns the syntactic structure and vocabulary patterns from the story, achieving a high training accuracy of **~96.76%**.

## Dataset
Unlike generic pre-processed datasets, this project uses a **hand-crafted English story** embedded directly in the notebook. The story follows a man named Daniel on a snowy winter train journey and his conversation with an elderly woman named Eleanor.

- **Content**: 52 sentences (including empty lines).
- **Unique Vocabulary**: 284 distinct words/tokens (including punctuation and the `<unk>` token).
- **Preprocessing**: Tokenization performed using `nltk.word_tokenize`, followed by lowercasing.

##  Model Architecture
The model is built using PyTorch's `nn.Module` with the following structure:

| Layer | Type | Parameters |
| :--- | :--- | :--- |
| 1 | **Embedding** | 284 (vocab) → 100 (embedding dims) |
| 2 | **LSTM** | 100 (input) → 150 (hidden dims), `batch_first=True` |
| 3 | **Fully Connected (Linear)** | 150 → 284 (vocab size) |
| - | **Activation / Loss** | Logits passed directly to `CrossEntropyLoss` |

### Key Hyperparameters
- **Sequence Length**: 25 (padded with 0s for shorter sequences).
- **Epochs**: 50
- **Batch Size**: 32
- **Optimizer**: Adam (`lr = 0.001`)
- **Trainable Parameters**: ~120k

##  Results
After 50 epochs of training on the custom dataset:

- **Cross-Entropy Loss**: `~2.75`
- **Accuracy**: `96.76%`
