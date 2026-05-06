# lstm-ai-text-detector
In this Jupyter notebook, I am using an LSTM Approach to detect text written by LLMs.

## Overview
This project trains a bidirectional Long Short-Term Memory (LSTM) neural network to perform 
binary classification of text as either human-written or AI-generated. The model is built 
in PyTorch and evaluated on multiple datasets.

## Model Architecture
- Word-level tokenization with a 30,000 word vocabulary built from training data
- 128-dimensional learned word embeddings
- 2-layer bidirectional LSTM with hidden size 256 (512-dim output)
- Mean pooling across all time steps
- Fully connected classification head (512 → 64 → 2)
- Dropout (p=0.3) for regularization

## Datasets
- **HC3 (Human ChatGPT Comparison Corpus)** — primary training dataset containing 
human-written and ChatGPT 3.5 responses across ~24,000 prompts
- **ahmadreza13/human-vs-Ai-generated-dataset** — supplementary dataset containing 
AI-generated text from GPT-4, Claude, and Gemini used for combined model training
- **Kaggle holdout datasets** — used for out-of-distribution evaluation only

## Included Functions (everything within model_lstm.ipynb file)
- Load in all relevant datasets
- Tokenize all text and create a vocabulary class encompassing the 30,000 most common words from the dataset
- Split data into 80/10/10 train/test/validation split
- Train and test muliple different LSTM models
- Visualize model performance
