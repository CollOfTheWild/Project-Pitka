# Project Pitka: The Decompression Protocol

**Can a 3B parameter model running locally on a Mac beat its own benchmarks by 35%?**

Project Pitka is an experimental reasoning engine built on **MLX** (Apple Silicon) that demonstrates the power of "Inference-Time Compute." By treating Chain-of-Thought (CoT) as a **decompression algorithm**, this project allows small, compressed models to "unzip" latent knowledge into active memory, dramatically improving accuracy on hard reasoning tasks.

## 🧠 The Thesis: Decompression Theory

When we train a model like **Llama-3.2-3B**, we compress roughly **9 Trillion tokens** of human knowledge into a **1.6 GB** file. This is a compression ratio of ~22,000x.

* **Compressed State (Weights):** ~0.00018 bytes per training token.

* **Active State (KV Cache):** ~115 Kilobytes per thinking token.

When a model answers "Zero-Shot," it is querying the compressed file directly. If the knowledge is faint, it hallucinates.

**Project Pitka** proves that by spending compute to generate reasoning tokens (Chain of Thought), we physically expand the problem space in RAM, "unzipping" low-fidelity implicit weights into high-fidelity explicit context.

## 📊 The Results

We ran the **Decompression Protocol** against the **ARC-Challenge (AI2 Reasoning Challenge)**, a dataset of 1,172 grade-school science questions designed to be "Google-proof."

| Metric | Result | 
 | ----- | ----- | 
| **Model** | Llama-3.2-3B-Instruct (4-bit) | 
| **Hardware** | M2 Mac Mini (16GB RAM) | 
| **Baseline Accuracy (Zero-Shot)** | **53.75%** | 
| **Decompressed Accuracy (System 2)** | **88.23%** | 
| **Rescue Rate** | **74.5%** | 

### The "Smoking Gun" Example

**Question:** *A physicist conducts three trials. In trials two and three, the speed of the car is increased by 20 mph. What is the physicist investigating?*

* **System 1 (Zero-Shot):** Guessing "C) The Experimental Standard" (Wrong) 5/5 times.

* **System 2 (Pitka):** "The speed is being manipulated... The variable being manipulated is the Independent Variable." $\to$ **D) Independent Variable** (Correct).

## 🚀 Quick Start

### Requirements

* Apple Silicon Mac (M1/M2/M3)

* Python 3.10+

* 16GB RAM recommended (runs on 8GB with tight margins)

### Installation

```bash
git clone [https://github.com/CollOfTheWild/project-pitka.git](https://github.com/CollOfTheWild/Project-Pitka.git)
cd project-pitka

# Install dependencies (MLX and HuggingFace Datasets)
pip install mlx-lm datasets
