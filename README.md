# HistCaliper

Official Python implementation for **HistCaliper: A Scholar-Calibrated LLM Framework for Quantitative Historical Analysis via Idea Graph Induction** (AAAI 2027).  
Yating Pan, Qi Su and Jun Wang · Peking University

[IdeaGraph on Hugging Face](https://huggingface.co/datasets/YatingPan/HistCaliper_IdeaGraph) · [Data schema](https://huggingface.co/datasets/YatingPan/HistCaliper_IdeaGraph#schema) · [Citation](#citation)

HistCaliper extracts typed, directed graphs from Chinese and Latin text with an LLM. This repository contains the prompts, extraction interface, graph evaluator and analysis routines.

| Module | Input | Output |
| --- | --- | --- |
| [`induction.py`](induction.py) | Passage, language and a model callback | A graph with `entities` and `relations` |
| [`prompts/`](prompts/) | Language and prompt variant | System instructions, task templates and annotation protocols |
| [`evaluation.py`](evaluation.py) | Paired predictions and references, plus a text encoder | Micro precision, recall and F1 for entities and directed relations |
| [`analysis.py`](analysis.py) | Graphs, idea embeddings or dated occurrences | Communities, clusters, idea lineages and temporal statistics |

## Installation

Use Python 3.10 or later. Run the examples from the repository root.

```bash
git clone https://github.com/YatingPan/HistCaliper.git
cd HistCaliper
python -m pip install -r requirements.txt
python -m unittest -v
```

To load the companion datasets, install the optional Hugging Face packages.

```bash
python -m pip install datasets huggingface_hub
```

## Load IdeaGraph

**Gold** contains 831 reviewed passage graphs. **Silver** contains two corpus-level graphs with 361,590 entities and 390,393 directed links across Chinese and Latin.

```python
from datasets import load_dataset

repo = "YatingPan/HistCaliper_IdeaGraph"
dev = load_dataset(repo, "gold", split="validation")
test = load_dataset(repo, "gold", split="test")

print(len(dev), len(test))  # 167 664
print(list(dev[0]))         # ['language', 'sources', 'entities', 'relations']
```

## Extract a graph

Use `messages(text, language, arm)` to build a chat prompt or `induce(text, language, complete, arm)` to run extraction. The language codes are `zh` for Chinese and `la` for Latin.

The `complete` callback accepts a list of chat messages and returns a JSON string or Python dictionary. This adapter works with a client that implements the OpenAI chat completions interface.

```python
from induction import induce

def extract(text, language, client, model):
    def complete(messages):
        response = client.chat.completions.create(model=model, messages=messages)
        return response.choices[0].message.content

    return induce(text, language, complete, arm="protocol")
```

The default `protocol` prompt uses the [Chinese](prompts/Protocol_ZH.md) or [Latin](prompts/Protocol_EN.md) annotation instructions. Other options are `base` for direct extraction, `cot` for the reasoning baseline and `general_protocol` for the alternative development prompt.

The [output specification](prompts/task.txt) uses local string IDs. Each predicted entity has `id`, `type`, `original_name`, `name`, `description` and `quotes`. Each relation has `id`, `type`, `head`, `tail` and `quotes`. The evaluator accepts Gold references directly and handles their integer endpoints internally.

## Evaluate predictions

Pass one prediction per reference in the same order. The encoder maps a list of strings to a matrix of shape `(n_texts, embedding_dim)`. The paper uses BGE-M3 and a cosine threshold of 0.70 for idea alignment.

```python
from evaluation import evaluate

def score(predictions, references, encoder):
    pairs = zip(predictions, references, strict=True)
    result = evaluate(pairs, encode=encoder.encode, theta=0.70)
    return {key: metrics["f1"] for key, metrics in result.items()}
```

The five output keys are `Idea`, `Person`, `Work`, `Entity` and `Relation`. Relation matching requires the ordered endpoints and label to agree. F1 values range from 0 to 1. Undefined metrics return `None`.

Public Gold supports graph matching using the released annotations. The full evaluation also uses source text, original mention forms and local string IDs. To compute `joint_f1`, supply these fields and `evidence.spans` on each reference entity and relation, with character offsets in `[start, end)` format.

## Analyze Silver

Download one language at a time. The example loads the Chinese graph, fits a Leiden partition and measures the fraction of links crossing communities.

```python
from huggingface_hub import snapshot_download
from analysis import load_silver, communities, cross_share

language = "zh"  # or "la"
folder = snapshot_download(
    repo_id="YatingPan/HistCaliper_IdeaGraph",
    repo_type="dataset",
    allow_patterns=[f"silver/{language}_*.jsonl"],
)
nodes, edges = load_silver(folder, language)
print(len(nodes), len(edges))  # 186771 195105 for zh

labels = communities(len(nodes), edges)
print(cross_share(labels, edges))
```

This example uses unit weights. For weighted analysis, pass `weights` in edge order. The [analysis module](analysis.py) also includes `clusters` and `lineages` for idea embeddings, `diversity` for cluster labels, and `survival_median`, `recurrence` and `dormant_return` for independently dated observations.

## Citation

```bibtex
@inproceedings{pan2027histcaliper,
  title     = {HistCaliper: A Scholar-Calibrated {LLM} Framework for Quantitative Historical Analysis via Idea Graph Induction},
  author    = {Pan, Yating and Su, Qi and Wang, Jun},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

Code · [MIT](LICENSE)  
Data · [CC BY 4.0](https://huggingface.co/datasets/YatingPan/HistCaliper_IdeaGraph)
