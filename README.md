# Archaeological Retrieval Models

Research repository accompanying the paper:

**Digging through archaeological data: Towards semantic search using neural retrieval models**

Stelios Manousopoulos and James Herbst
American School of Classical Studies at Athens (ASCSA)

This study investigates the effectiveness of neural retrieval models for semantic search over archaeological documentation associated with the Corinth Excavations. Particular attention is given to domain adaptation through supervised contrastive fine-tuning and the retrieval of information involving implicit archaeological relationships, complex query constraints and archaeological uncertainty.

This repository provides the training and evaluation scripts, publicly available training data, evaluation dataset and experimental results accompanying the paper.

## Research resources

- **[Interactive results explorer](https://smanousopoulos.github.io/archaeo-retrieval/)** – Explore and compare retrieval results across all evaluation queries.
- **[Hugging Face](https://huggingface.co/smanousopoulos/archaeo-bge)** – Domain-adapted BGE model, model documentation and usage instructions.
- **[Zenodo](https://doi.org/10.5281/zenodo.23670935)** – Versioned archive of research materials.

## Evaluation and results

The evaluation dataset comprises **46 archaeological queries** and **300 short synthetic archaeological document descriptions**, including 100 in-domain distractors. Each query–document pair is assigned a graded relevance judgement.

| Grade | Meaning |
|---|---|
| 0 | Non-relevant |
| 1 | Partially or potentially relevant |
| 2 | Fully relevant |

Six retrieval configurations are evaluated, representing lexical retrieval, dense retrieval, late-interaction retrieval and cross-encoder relevance scoring.

Precision@10, Recall@10 and F1@10 treat grades 1 and 2 as relevant, while nDCG@10 incorporates graded relevance and serves as the primary comparison metric.

### Overall retrieval effectiveness

Mean scores across all 46 evaluation queries:

| Model | P@10 | R@10 | F1@10 | nDCG@10 |
|---|---:|---:|---:|---:|
| BM25 | 0.304 | 0.255 | 0.239 | 0.354 |
| ColBERT | 0.433 | 0.374 | 0.351 | 0.493 |
| ColBERT-A | 0.528 | 0.434 | 0.419 | 0.572 |
| Cross-encoder (mxbai-rerank) | 0.550 | 0.488 | 0.458 | 0.653 |
| BGE | 0.470 | 0.409 | 0.382 | 0.534 |
| BGE-A | **0.596** | **0.502** | **0.479** | **0.662** |

ColBERT-A and BGE-A denote the domain-adapted models. Domain adaptation improved mean nDCG@10 by 16.0% for ColBERT and 23.9% for BGE.

The results should be interpreted as exploratory findings on a controlled, researcher-curated benchmark rather than definitive comparisons between retrieval architectures.

### Exploring the results

The [interactive results explorer](https://smanousopoulos.github.io/archaeo-retrieval/) allows users to compare the top-10 rankings of all six configurations, inspect full document descriptions and relevance grades, and examine per-query nDCG@10 scores.

The evaluation results are also available as CSV files:

- [Overall metrics](results/overall_metrics.csv)
- [Category-level metrics](results/category_metrics.csv)
- [Per-query metrics](results/per_query_metrics.csv)
- [Top-10 rankings](results/top10_rankings.csv)

## Research data

### Training data

Two collections of query–document pairs were used for domain adaptation:

| Collection | Source | Full training count |
|---|---|---:|
| General pairs | Archaeological reports and scholarly publications | 8,413 |
| Dataset pairs | Corinth Excavations database records | 4,268 |

The publicly available training data are provided in:

- [`data/general_pairs.csv`](data/general_pairs.csv)
- [`data/dataset_pairs.csv`](data/dataset_pairs.csv)

Both files contain `query` and `document` columns.

**Training data availability:** The publicly available `general_pairs.csv` contains only pairs derived from openly accessible archaeological reports. Pairs derived from copyrighted scholarly publications are excluded from the public release due to copyright restrictions. The count of 8,413 refers to the complete general-pair collection used in the study, not the publicly available subset.

The supplied data and scripts support reproduction of the adaptation methodology. However, retraining using the publicly available data alone does not reproduce the complete training conditions described in the paper.

### Evaluation data

The complete evaluation dataset, including all 13,800 query–document relevance judgements, is available in [`evaluation/evaluation_data.csv`](evaluation/evaluation_data.csv).

The accompanying paper provides details of the dataset construction, query categories and graded relevance assessment framework.

## Reproducing the experiments

### Installation

Run the following commands from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

A compatible PyTorch/CUDA environment is required for the default GPU-based training and evaluation settings.

### Domain adaptation

Train the dense retrieval model (BGE-A):

```bash
python supervised-learn-bge-2-stage.py
```

Train the BERT encoder for late-interaction retrieval (ColBERT-A):

```bash
python supervised-learn-colbert-transplant-2-stage.py
```

Both adaptation procedures use supervised contrastive fine-tuning with Multiple Negatives Ranking Loss (MNRL), following the same two-stage training sequence:

1. General pairs.
2. Dataset pairs.

For ColBERT-A, the adapted BERT encoder weights are transferred into the pretrained ColBERTv2 architecture during evaluation. This procedure does not involve end-to-end fine-tuning of ColBERT.

### Evaluation

After training the adapted encoders, run:

```bash
python compare-models.py
```

The evaluation script compares the six retrieval configurations examined in the paper using the supplied evaluation dataset. Model checkpoint locations can be configured through the `models_to_test` dictionary.

Evaluation outputs are saved to the `compare_results/` directory. The `results/` directory contains the experimental results accompanying the paper and used by the interactive explorer.

### Reproducibility considerations

- Training and validation sets are split by unique document text to prevent identical documents associated with multiple queries from appearing in both sets.
- Model checkpoints are selected based on validation loss.
- Exact reproduction of the reported adaptation experiments requires access to the complete training collection, including publication-derived pairs not included in the public release.
- The selection of the final adaptation configurations was informed by preliminary experiments on the evaluation collection, potentially introducing model-selection bias.

Consult the accompanying paper for further methodological details and limitations. Model-specific usage instructions are available on [Hugging Face](https://huggingface.co/smanousopoulos/archaeo-bge).

## Citation

When using the models, datasets or evaluation framework in your research, please cite the accompanying paper:

Manousopoulos, S. and Herbst, J. *Digging through archaeological data: Towards semantic search using neural retrieval models.*

Please also cite the associated [research archive on Zenodo](https://doi.org/10.5281/zenodo.23670935).

## Licence

The source code is released under the Apache License 2.0. See [LICENSE](LICENSE).

Datasets and model checkpoints may be subject to separate licences, as specified in their accompanying documentation or model cards. Third-party archaeological texts and pretrained model components remain subject to their original licences and applicable rights.