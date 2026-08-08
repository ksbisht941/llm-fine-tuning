<!-- prettier-ignore -->
<div align="center">


# llm-fine-tuning

*Practical experiments for fine-tuning Large Language Models (LLMs) and Vision Transformers (ViT)*

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-orange?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-yellow?style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/)
[![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white)](https://jupyter.org/)

⭐ If you like this project, star it on GitHub — it helps a lot!

[Overview](#overview) • [Projects](#projects) • [Getting started](#getting-started) • [Usage](#usage)

<img src="assets/project-ecosystem.svg" alt="Project Ecosystem" align="center" height="150" />

</div>

This repository is a collection of practical experiments and implementations for fine-tuning Large Language Models (LLMs) and training Computer Vision (CV) models. Each project is a standalone notebook demonstrating how to use the Hugging Face ecosystem, PyTorch, and PEFT (Parameter-Efficient Fine-Tuning) methods to build specific capabilities. You can use these samples as a starting point for your own models or to learn more about AI development.

> [!NOTE]  
> **What's QLoRA?**<br>
> The models trained in this repository use 4-bit quantization (QLoRA) to allow fine-tuning on consumer-grade hardware. This significantly reduces memory footprint while maintaining performance.

## Overview

Building and fine-tuning AI applications can be complex, but using modern libraries like `transformers`, `peft`, and `trl` greatly simplifies the process. This workspace is structured into dedicated projects exploring different model architectures, NLP concepts, and optimization techniques.

While walking through this collection of ready-to-use notebooks, you'll learn how to solve common problems and build models across text and image domains.

## Projects

### 💬 Gemma English Quotes
Fine-tuning the `google/gemma-2b` model on an English quotes dataset. 
- **Techniques**: LoRA (Low-Rank Adaptation) and QLoRA for parameter-efficient fine-tuning.
- **Libraries**: `transformers`, `peft`, `trl`, and `bitsandbytes`.
- **Location**: [`/gemma-english-quotes`](./gemma-english-quotes)

### 🍛 ViT Indian Food Classification 
Training a Vision Transformer (ViT) model to classify images of traditional Indian food.
- **Techniques**: Image preprocessing, feature extraction, and fine-tuning an image classification head.
- **Libraries**: `torchvision`, `evaluate`, and `transformers`.
- **Location**: [`/vit-indian-food-classification`](./vit-indian-food-classification)

### 🎭 Sentiment Classification
Fine-tuning a BERT-based model (`bert-base-uncased`) for text classification.
- **Techniques**: Text classification, trainer API, dataset processing.
- **Libraries**: `transformers`, `datasets`.
- **Location**: [`/sentiment-classification`](./sentiment-classification)

### 📚 NLP Lessons & Basics
A collection of introductory notebooks exploring foundational NLP and LLM concepts.
- **Topics Covered**: Tokenization, NLP Pipelines, Batching and Padding, Temperature, Repeatability, and Model Bias.
- **Location**: [`/lessons`](./lessons)

## Getting started

There are multiple ways to get started with this project. Ensure you have the following installed on your local machine:

- [Python 3.10+](https://www.python.org/downloads/)
- [Git](https://git-scm.com/downloads)

You will also need a [Hugging Face token](https://huggingface.co/settings/tokens) with read/write access to download gated models (like Gemma) or push your trained models to the hub. 

### Local Environment

1. Clone the repository and navigate to the project directory:
   ```bash
   git clone https://github.com/ksbisht941/llm-fine-tuning.git
   cd llm-fine-tuning
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

3. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Create a `.env` file in the root directory and add your Hugging Face token:
   ```env
   HF_TOKEN=your_hugging_face_token
   ```

## Usage

Each project is self-contained within its respective Jupyter Notebook. To run the experiments:

1. Launch Jupyter Notebook or JupyterLab from the root directory:
   ```bash
   jupyter notebook
   ```
2. Navigate to the project folder you wish to explore (e.g., `gemma-english-quotes`).
3. Open the `.ipynb` file and run the cells sequentially. 

> [!WARNING]  
> Fine-tuning LLMs requires a GPU for reasonable execution times. Ensure you have access to a CUDA-enabled GPU (or use cloud environments like Google Colab, Azure ML, or AWS SageMaker) before running the intensive fine-tuning notebooks.
