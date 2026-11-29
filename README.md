# Archaeological retrieval models

This repository accompanies *Digging through archaeological data: Towards semantic search using neural retrieval models*. It provides scripts for domain adaptation and evaluation of neural retrieval models using English-language archaeological documentation from the Corinth Excavations of the American School of Classical Studies at Athens (ASCSA).

The study compares lexical, dense, late-interaction and cross-encoder retrieval, with particular attention to archaeological terminology, implicit semantic relationships and graded relevance.

## Resources

- **Published model:** [Domain-adapted BGE on Hugging Face](https://huggingface.co/smanousopoulos/archaeo-bge)
- **Research archive:** [Zenodo](https://doi.org/10.5281/zenodo.23858292)
- **Interactive explorer:** [Compare top-10 rankings](https://smanousopoulos.github.io/archaeo-retrieval/)

The revised evaluation uses 46 queries and 300 descriptions. The archive and interactive explorer should be updated to the corresponding release before they are used as sources for these revised results.

## Quick start: semantic search

Use the published BGE model to rank archaeological descriptions. No training data or GPU is required for this example. An internet connection is required for the initial model download.

```bash
pip install sentence-transformers numpy
```

```python
from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer("smanousopoulos/archaeo-bge")
query = "prehistoric drinking vessel"
documents = [
    "A Late Helladic kylix with a shallow bowl and two handles.",
    "A Late Antique bronze coin depicting the emperor Justinian.",
    "Palestinian amphora with broad, bag-shaped body and short collar rim.",
    "A Mycenaean goblet dating to the 12th century BCE.",
    "A Classical black-glazed kantharos.",
]

query_embedding = model.encode(query, normalize_embeddings=True)
document_embeddings = model.encode(documents, normalize_embeddings=True)
scores = document_embeddings @ query_embedding

for rank, index in enumerate(np.argsort(scores)[::-1], start=1):
    print(f"{rank}. Score: {scores[index]:.4f}")
    print(f"   {documents[index]}\n")
```

Similarity scores represent relative semantic similarity, not probabilities of relevance. Modify the query and descriptions to experiment with your own examples.

## Evaluation and results

The revised evaluation comprises **46 queries**, **300 short synthetic archaeological document descriptions**, and researcher-curated graded relevance judgements. The collection includes 100 in-domain distractors assigned grade 0 for every query.

| Grade | Meaning |
|---|---|
| 0 | Non-relevant |
| 1 | Partially or potentially relevant |
| 2 | Fully relevant |

Precision, recall and F1 treat grades 1 and 2 as relevant; nDCG@10 retains the graded distinctions and is the primary comparison metric.

### Overall retrieval effectiveness

Mean scores across all 46 queries for the six configurations reported in the paper:

| Model | P@10 | R@10 | F1@10 | nDCG@10 |
|---|---:|---:|---:|---:|
| BM25 | 0.304 | 0.255 | 0.239 | 0.354 |
| ColBERT | 0.433 | 0.374 | 0.351 | 0.493 |
| ColBERT-A | 0.528 | 0.434 | 0.419 | 0.572 |
| Cross-encoder (mxbai-rerank) | 0.550 | 0.488 | 0.458 | 0.653 |
| BGE | 0.470 | 0.409 | 0.382 | 0.534 |
| BGE-A | **0.596** | **0.502** | **0.479** | **0.662** |

ColBERT-A and BGE-A denote the domain-adapted configurations. ColBERT-A corresponds to configuration 2B in the evaluation outputs. The cross-encoder was evaluated directly over the document collection, without additional archaeological fine-tuning.

BGE-A achieved the highest observed mean nDCG@10, followed by the cross-encoder. Domain adaptation improved mean nDCG@10 by 16.0% for ColBERT and 23.9% for BGE. These are descriptive findings on a controlled benchmark, not evidence of statistical significance or general architectural superiority.

### Result files and interactive explorer

The repository uses the following paths for curated results:

- [Overall metrics](results/overall_metrics.csv)
- [Category-level metrics](results/category_metrics.csv)
- [Per-query metrics](results/per_query_metrics.csv)
- [Top-10 rankings with full descriptions](results/top10_rankings_full.csv)

The [interactive explorer](https://smanousopoulos.github.io/archaeo-retrieval/) compares top-10 rankings, relevance grades, full descriptions and per-query nDCG@10. For the revised benchmark, the six reported configurations produce 2,760 top-10 entries (46 × 6 × 10). The rankings and explorer must be regenerated from the revised run; do not treat an earlier release as the revised evaluation.

## Research data and availability

### Training data

The full training collection described in the paper consists of:

| File | Training source | Full training count |
|---|---|---:|
| `data/general_pairs.csv` | Archaeological reports and scholarly publications | 8,413 |
| `data/dataset_pairs.csv` | Corinth Excavations database records | 4,268 |

Each CSV requires `query` and `document` columns. Additional metadata columns may be retained.

**Copyright and public release.** The publicly distributed `general_pairs.csv` contains only pairs derived from openly accessible archaeological reports. Pairs derived from copyrighted scholarly publications are excluded from the public release due to copyright restrictions. The count of 8,413 refers to the complete general-pair collection used in the study, not the publicly distributed subset.

The public data therefore support reproduction of the adaptation methodology, but retraining on them alone cannot exactly reproduce the training conditions or guarantee the model checkpoints and results reported in the paper.

### Evaluation data

Obtain the revised evaluation CSV from the accompanying research materials and place it at `data/evaluation/evaluation_data.csv`. Expected columns:

```text
query_id,query,category,doc,relevance
```

The revised evaluation contains 46 × 300 = 13,800 query–document relevance judgements. Consult the paper for the relevance framework, including documentary and interpretative uncertainty and the treatment of negation.

## Training and evaluation

### Installation

Run commands from the repository root. Create a Python environment with a compatible PyTorch/CUDA installation for GPU training and evaluation.

```bash
python -m venv .venv
source .venv/bin/activate
# Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The training scripts use `fp16=True`, and model comparison defaults to CUDA. Install a compatible PyTorch build if needed.

### Domain-adapted BGE (BGE-A)

```bash
python supervised-learn-bge-2-stage.py
```

The script starts from `BAAI/bge-large-en-v1.5` and applies supervised contrastive fine-tuning in two stages:

1. General pairs.
2. Dataset pairs.

Expected final checkpoint: `bge_results/bge_large_stage2/`.

### Domain-adapted ColBERT (ColBERT-A)

The reported configuration (2B) starts from `bert-base-uncased` and uses the same general-to-dataset training order, without preliminary MLM.

```bash
python supervised-learn-colbert-transplant-2-stage.py
```

Ensure the script is configured for **general pairs followed by dataset pairs** before running it. The expected final checkpoint for the reported configuration is:

```text
colbert_transplant_two_stage_runs/general_then_dataset/stage2/
```

The comparison configuration corresponding to ColBERT-A is:

```python
"2B Colbert Domain Adapted (bert->sft->colbert)": (
    "colbert_transplant_two_stage_runs/general_then_dataset/stage2",
    "transplant",
),
```

The script fine-tunes a BERT encoder using mean-pooled representations and Multiple Negatives Ranking Loss (MNRL). During evaluation, its weights are transferred into the pretrained `colbert-ir/colbertv2.0` architecture, retaining late interaction and MaxSim scoring. This is encoder adaptation, not end-to-end ColBERT training. Inspect the reported missing and unexpected weight keys when reproducing the transfer.

### Run the evaluation

Ensure the evaluation CSV and required model checkpoints are available. Adjust the `models_to_test` dictionary in `compare-models.py` to match their locations. Use configuration 2B for ColBERT-A when reproducing the six-model comparison in the paper.

```bash
python compare-models.py
```

Generated outputs:

```text
compare_results/
├── overall_summary.csv
├── category_summary.csv
├── per_query_model_results.csv
└── query_counts_by_category.csv
```

The raw evaluation may contain additional experimental configurations. The curated `results/` files should retain the six configurations reported in the paper. Keep model revisions, evaluation data and settings consistent when generating the explorer and result tables.

## Reproducibility and limitations

- Both adaptation procedures use MNRL and validation-based checkpoint selection.
- The training scripts split training and validation by row; documents associated with multiple queries may appear in both sets. Document-grouped splitting would provide document-disjoint validation.
- The custom document-unique batch sampler does not eliminate all semantic false negatives.
- The public training release excludes copyrighted publication-derived pairs, as described above.
- The final configuration selection was informed by preliminary experiments on the evaluation benchmark itself, potentially introducing model-selection bias.
- The evaluation is exploratory and uses a small, researcher-curated collection of short descriptions. Results should not be generalised directly to longer texts or other collections.
- Preserve the exact BM25 tokenisation and tie-handling settings. Record dependency versions, hardware, random seeds, model revisions and training hyperparameters for reproducibility.

See the accompanying paper for the experimental design, relevance assessment and interpretation of the results.

## Repository layout

```text
.
├── README.md
├── example_search.py
├── requirements.txt
├── compare-models.py
├── supervised-learn-bge-2-stage.py
├── supervised-learn-colbert-transplant-2-stage.py
├── docs/
│   └── index.html
├── results/
│   ├── overall_metrics.csv
│   ├── category_metrics.csv
│   ├── per_query_metrics.csv
│   └── top10_rankings_full.csv
├── scripts/
│   └── parse_results_log.py
└── data/                       # Training and evaluation inputs
    ├── general_pairs.csv       # Public subset
    ├── dataset_pairs.csv
    └── evaluation/
        └── evaluation_data.csv
```

The layout includes expected input paths; separately distributed files may need to be downloaded and placed there.

## Licence

The source code is released under the Apache License 2.0. See [LICENSE](LICENSE).

Datasets and model checkpoints may be subject to separate licences, as specified in their accompanying documentation or model cards. Third-party archaeological texts and pretrained model components remain subject to their original licences and applicable rights. The source-code licence does not extend to copyrighted third-party publications.