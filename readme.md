# Soft Token Prediction for Language Modeling

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)

Code for **"Soft Token Prediction for Language Modeling,"** a work-in-progress presented (non-archivally) at UMD's 2026 Language Science Day.

Standard language modeling penalizes every wrong token equally. This project modifies the Cross-Entropy loss to give **partial credit ($\epsilon$)** to tokens that share the target word's Part-of-Speech (POS) tag. The goal is to test how models behave on a spectrum from **item-based** (word-specific) to **class-first** (syntax-first) learning, helping improve syntactic generalization when training data is limited.

## Key Concept: POS-Aware Loss

Instead of treating token prediction as all-or-nothing, we blend exact-match loss with POS-category loss:

$$\text{Loss} = (1 - \epsilon) \cdot \text{CE}(y_{\text{gold}}) + \epsilon \cdot \text{CE}(S_{\text{POS}})$$

Here, $S_{\text{POS}}$ is the set of all tokens sharing the target token's POS tag. Adjusting $\epsilon$ lets you interpolate between standard token prediction ($\epsilon = 0$) and pure POS-class prediction ($\epsilon = 1.0$).

## Results

## Quick Start

### Installation
```bash
git clone [https://github.com/Aatlantise/partial-credit-lm](https://github.com/Aatlantise/partial-credit-lm)
cd partial-credit-lm
pip install -r requirements.txt
python -m spacy download en_core_web_sm