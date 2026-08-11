<div align="center">

# LLM Fine-Tuning Workspace

*Practical experiments for fine-tuning Large Language Models (LLMs) and Vision Transformers (ViT)*

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-orange?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-yellow?style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/)
[![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white)](https://jupyter.org/)

[Overview](#overview) • [Projects](#projects) • [Getting Started](#getting-started) • [Usage](#usage)

<img src="assets/project-ecosystem.svg" alt="Project Ecosystem" align="center" height="250" />

</div>

This repository provides a collection of practical experiments and implementations for fine-tuning Large Language Models (LLMs) and training Computer Vision (CV) models. Each project is structured as a standalone notebook demonstrating how to use the Hugging Face ecosystem, PyTorch, and PEFT (Parameter-Efficient Fine-Tuning) methods.

> [!NOTE]
> **Hardware Requirements**  
> The models trained in this repository use 4-bit quantization (QLoRA) to allow fine-tuning on consumer-grade hardware, significantly reducing memory footprint while maintaining performance.

## Overview

Building and fine-tuning AI applications requires understanding modern libraries like `transformers`, `peft`, and `trl`. This workspace is organized into dedicated numerical directories, exploring different model architectures, NLP concepts, and optimization techniques. 

By working through these ready-to-use notebooks, you will learn how to solve common AI challenges and build models across both text and image domains.

## Projects

### 0. Lessons (`/0_lessons`)
Introductory notebooks exploring foundational NLP and LLM concepts, model evaluation metrics, model bias, and explainability.

### 1. Sentiment Classification (`/1_sentiment-classification`)
Fine-tuning a BERT-based model (`bert-base-uncased`) for text classification.
- **Techniques:** Text classification, Trainer API, LoRA, QLoRA, Gradio UI.
- **Libraries:** `transformers`, `datasets`, `gradio`, `peft`.

### 2. Question Answering (`/2_question-and-answering`)
Developing extractive Question and Answering capabilities using the IMDB dataset.
- **Techniques:** Extractive QA pipeline, text context parsing.
- **Libraries:** `transformers`, `pandas`.

### 3. Text Generation (`/3_text-generation`)
Fine-tuning the `google/gemma-2b` model on an English quotes dataset.
- **Techniques:** Causal Language Modeling, LoRA (Low-Rank Adaptation), QLoRA.
- **Libraries:** `transformers`, `peft`, `trl`, `bitsandbytes`.

### 4. Image Classification (`/4_image-classification`)
Training a Vision Transformer (ViT) model to classify images of traditional Indian food.
- **Techniques:** Image preprocessing, feature extraction, fine-tuning an image classification head.
- **Libraries:** `torchvision`, `evaluate`, `transformers`.

## Getting Started

Follow these steps to set up the local environment and run the experiments.

### Prerequisites

- [Python 3.10+](https://www.python.org/downloads/)
- [Git](https://git-scm.com/downloads)
- A [Hugging Face token](https://huggingface.co/settings/tokens) (required to download gated models like Gemma or push your trained models to the Hub).

### Local Environment Setup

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

Each project is entirely self-contained within its respective Jupyter Notebook.

1. Launch Jupyter Notebook or JupyterLab from the root directory:
   ```bash
   jupyter notebook
   ```
2. Navigate to the project folder you wish to explore.
3. Open the `.ipynb` file and execute the cells sequentially.

> [!WARNING]
> Fine-tuning LLMs generally requires a dedicated GPU for reasonable execution times. Ensure you have access to a CUDA-enabled GPU (locally or via cloud environments like Google Colab, Azure ML, or AWS SageMaker) before running the intensive fine-tuning notebooks.
