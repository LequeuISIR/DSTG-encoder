# Give it Space! Explicit Disentangling of Positional and Semantic Representations in Encoders

This repository contains the official implementation, experiment scripts, evaluation pipelines, and results for the paper:

> **Give it Space! Explicit Disentangling of Positional and Semantic Representations in Encoders**  
> *[Pierre-Antoine Lequeu](https://palequeu.github.io/), [Camille Barboule](https://www.linkedin.com/in/camille-barboule-353829147/), [Benjamin Piwowarski](https://www.piwowarski.fr/)*  
> Sorbonne Université, CNRS, ISIR & Orange Innovation  
> [ArXiv preprint](https://arxiv.org/abs/2605.30022) 

accepted at **EMNLP 2026 Main Conference**.

This codebase is built upon and extends [NeoBERT](https://arxiv.org/abs/2502.19587) to implement **DSTG-NeoBERT**, an encoder Transformer that explicitly decouples semantic, absolute positional (AP), and relative positional (RP) representation streams. Note that the original name of DSTG-NeoBERT is PosBERT, so most references to it in the code is under the name PosBERT or PosNeoBERT.

The repository uses `uv` as python environment manager, and it is strongly recommended to use it. To initialize the environment, simply type `uv sync`. Then, all python files can be run using `uv run script.py` instead of `python script.py`. 

You can contact me (Pierre-Antoine Lequeu) at lequeu@isir.upmc.fr if you have any question or inquiry. I'll be more than happy to discuss :) 

The following parts of the README are agent-generated. I overviewed them and corrected some mistakes, but I might have missed others.

---

## 📁 Repository Structure Overview

```
├── conf/              # Hydra configuration files for models, training, datasets, and evaluations
├── figures/           # Figures and visual artifacts generated for the paper
├── holmes_results/    # Benchmark results on the Flash-Holmes linguistic probing suite
├── jobs/              # Slurm / bash execution scripts for pretraining, ablations, and downstream evaluations
├── probing/           # Structural probing experiments, code, and evaluation results
├── scripts/           # Standalone Python scripts for pretraining, evaluation (GLUE, MTEB, SQuAD), etc.
├── src/               # Core library source code (model architectures, trainers, layers, tokenizers)
├── utils.py           # Checkpoint loading and model initialization utilities
└── viz.ipynb          # Jupyter notebook for paper visualizations, PCA/DCT analyses, and result plotting
```

---

## 🔬 Experiments, Code, and Results Directory

Below is the detailed mapping of the experiments, analyses, and results presented in the paper to their respective code, configurations, and result files.

### 1. Model Architecture & Core Implementation
The disentangled Transformer encoder processes separate AP and semantic streams, computes attention logits from semantic, AP, and relative positional components (Equation 2), and decouples feed-forward down-projections (Equation 3):
- **Model Architecture (`src/neobert/model/`):**
  - `src/neobert/model/model.py`: PosBERT / DSTG-NeoBERT architecture implementation with disentangled AP and semantic streams.
  - `src/neobert/model/relative_position_bias.py`: Bucket-based relative position bias (T5-style, Section 3.1 & Appendix A.1).
  - `src/neobert/model/override_CLS_SEP.py`: Special token handling for `[CLS]` and `[SEP]` in the relative position bias (Equation 1).
  - `src/neobert/model/swiglu.py`: Post-attention SwiGLU feed-forward network with shared up/gating projection and separated down-projection (Equation 3).
  - `src/neobert/model/rmsnorm.py`: Disentangled RMSNorm applied separately to AP and semantic streams.
  - `src/neobert/model/rotary.py`: RoPE implementation for baseline comparisons.
- **Model Configurations (`conf/model/`):**
  - `conf/model/posneobert.yaml`: Configuration for PosBERT / DSTG-NeoBERT ($d_{\text{sem}}=720$, $d_{\text{AP}}=48$).
  - `conf/model/neobert.yaml`: Configuration for baseline NeoBERT (RoPE, AP-NeoBERT, RP-NeoBERT).
  - `conf/model/bert.yaml`: Configuration for standard BERT baseline.
- **Checkpoint Loading (`utils.py`):**
  - Helper functions `load_model_from_checkpoint` and `load_squad_model_from_checkpoint` to load trained model checkpoints with the appropriate configuration flags.

---

### 2. Pretraining & Architectural Ablations
- **Pretraining Scripts (`scripts/pretraining/`):**
  - `scripts/pretraining/pretrain.py`: Main pretraining entrypoint with Hydra configuration.
  - `scripts/pretraining/preprocess.py`: Tokenization and preprocessing for pretraining corpora (WikiBooks, FineWeb, RefinedWeb).
  - `scripts/pretraining/longer_seq.py`: Data preparation for long sequence experiments.
- **Trainer Implementation (`src/neobert/pretraining/`):**
  - `src/neobert/pretraining/trainer.py`: Pretraining loop implementing MLM decoding restricted to the semantic subspace ($\mathbb{R}^{d_{\text{sem}} \times d_{\text{vocab}}}$) and random position shifting.
- **Pretraining Configurations (`conf/`):**
  - `conf/pretraining.yaml`: Hydra configuration for pretraining hyperparameters (AdamW optimizer, cosine decay schedule, batch sizes).
- **Pretraining & Ablation Job Scripts (`jobs/`):**
  - `jobs/posbert_trainer.sh`: Launch script for training PosBERT / DSTG-NeoBERT.
  - `jobs/preprocess/`: Corpus preprocessing scripts (`wikibook_google.sh`, `refinedweb_google.sh`, etc.).
  - `jobs/ablations/` (`bert-ablation-00.sh` to `bert-ablation-11.sh`): Training scripts for architectural ablation variants (e.g., mixed vs. separated SwiGLU, semantic-only vs. full-embedding MLM decoding, relative bias variations).

---

### 3. Mechanistic Analysis & Geometry of Positional Space
The mechanistic investigation of the learned AP subspace, principal components, frequency analysis, and attention head specialization:
- **Analysis & Visualization Notebook (`viz.ipynb`):**
  - **PCA & Subspace Geometry (Figure 4, Figure 6, Figure 9):** Computes PCA on AP hidden states across layers, cumulative explained variance, and top principal components across models (DSTG-NeoBERT, AP-NeoBERT, BERT, ALBERT, RoBERTa, ELECTRA).
  - **Disentangled Attention Heatmaps (Figure 3):** Analyzes and plots independent semantic, AP, and RP attention weights on structured text examples (`DOC-A + DOC-B + DOC-A`).
  - **Head Specialization & Taxonomy (Figure 2):** Calculates per-head KL-divergence influence vectors on WikiText ($[\text{Score}_{\text{sem}}, \text{Score}_{\text{AP}}, \text{Score}_{\text{RP}}]$) and generates the head specialization ternary plot.
- **Figures (`figures/`):**
  - `figures/head_triangle.png`: Attention head specialization triangle plot (Figure 2).
  - `figures/layer_5_attentions.png`: Disentangled attention score breakdown for layer 5 (Figure 3).
  - `figures/pos_PCA.png`: 2D PCA sentence clustering across network layers (Figure 4).
  - `figures/svd_learned_embed.png` / `figures/svd_learned_embed.pdf`: Cumulative explained variance of AP embeddings (Figure 6).
  - `figures/*_acp.pdf` (`posbert_acp.pdf`, `bert_acp.pdf`, `albert_acp.pdf`, `electra_acp.pdf`, `roberta_acp.pdf`, `ap-neobert_acp.pdf`): Top 3 principal component amplitudes across position indices (Figure 9).
  - `figures/ap_frequency_analysis.pdf`, `figures/ap_frequency_analysis_bars.pdf`: DCT and frequency spectrum analysis of AP embeddings.

---

### 4. Structural Representation Probing
Linear Ridge regression probes evaluating token-level, segment-level, and intra-segment position encoding across layers and representational subspaces:
- **Probing Code (`probing/probing.py`):**
  - `probe_positional_info()`: **Token-level AP probe** ($y_i = \text{pos}(t_i) / 512$, Section 5.1, Table 2).
  - `get_structure_position_labels()`: **Segment-level AP probe** ($y_i = \sigma(t_i)$, Section 5.2, Table 3).
  - `get_local_position_labels()`: **Intra-segment token AP probe** ($y_i^{\text{rel}}$, Section 5.3, Table 4).
  - **MLM Objective Probing Ablation (Section 5.4, Appendix B.2, Figure 7):** Structural probing on models trained with semantic-only MLM vs. full-embedding MLM.
  - `probe_cross_model_positional_info()`: **Inter-Model Probing (Appendix B.2, Figure 8):** Ridge regression predicting DSTG-NeoBERT AP and semantic subspaces from baseline representations.
  - `compute_cross_model_cka()`, `probe_cross_model_svcca()`: Cross-model representation similarity metrics (CKA and SVCCA).
- **Probing Results (`probing/results/`):**
  - `probing/results/AP_probing.jsonl`: Token-level absolute position probing results and MLM ablation runs.
  - `probing/results/structure_position_probing.jsonl`: Segment-level structural probing results.
  - `probing/results/local_position_probing.jsonl`: Intra-segment local position probing results.
- **Probing Figures (`figures/`):**
  - `figures/AP_probing.png`: Structural probe comparison between semantic MLM and full MLM (Figure 7).
  - `figures/reg_neobert_to_pos.pdf`, `figures/reg_neobert_to_sem.pdf`: Inter-model Ridge regression $R^2$ scores across layers (Figure 8).
  - `figures/DSTG_AP_probe.png`, `figures/DSTG_structure_probe.png`, `figures/DSTG_local_probe.png`: Subspace probing plots.

---

### 5. Flash-Holmes Linguistic Probing Benchmark
Evaluation of linguistic competence across 65 phenomena grouped into 5 subfields (Discourse, Morphology, Reasoning, Semantics, Syntax):
> **Note on Benchmark Execution:** Flash-Holmes evaluation was executed directly using the official [Flash-Holmes benchmark repository](https://github.com/idiap/holmes). Therefore, benchmark runner code is not included in this repository. All evaluation results for PosBERT and comparison baselines are provided in `holmes_results/`.

All results are found in the `holmes_results/` folder.

---

### 6. Downstream Benchmark Evaluations
#### A. GLUE Benchmark (Appendix C.1, Table 7)
- **Code:** `scripts/evaluation/run_glue.py` and `src/neobert/glue/` (`train.py`, `process.py`, `evaluate_glue.py`).
- **Configurations:** `conf/glue.yaml`, `conf/trainer/glue.yaml`, `conf/dataset/glue.yaml`, `conf/scheduler/glue.yaml`.
- **Job Script:** `jobs/glue/train_launcher.sh`.

#### B. MTEB Benchmark (Appendix C.2, Table 8)
- **Code:** `scripts/evaluation/run_mteb.py`, `scripts/evaluation/avg_mteb.py`, `scripts/evaluation/wrappers.py`.
- **Configurations:** `conf/mteb.yaml`, `conf/mteb_task_to_instruction_corpus.json`, `conf/mteb_task_to_instruction_query.json`.
- **Job Scripts & Logs:** `jobs/mteb/` (`run_posbert_rep.sh`, `run_neobert.sh`, `run_norope_neobert.sh`, `run_posbias_neobert.sh`, with execution logs in `jobs/mteb/logs/`).

#### C. SQuAD v2.0 Question Answering (Appendix C.4)
- **Code:** `scripts/evaluation/run_squad.py`, `scripts/evaluation/evaluate_official.py`, `src/neobert/squad/run_squad.py`.
- **Job Scripts:** `jobs/squad/` (`run_posbert.sh`, `run_AP_neobert.sh`, `run_RP_neobert.sh`, `run_neobert.sh`).
