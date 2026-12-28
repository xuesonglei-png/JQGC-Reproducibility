# JQGC reproducibility code

This repository contains the Python implementation, experiment entry points, and unit tests for the JQGC attributed-graph compression study.

## Setup

Python 3.10 or later is recommended. Install the declared dependencies in a virtual environment.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

Place the four NPZ benchmark files in `data/gnn-benchmark/npz/` and the official WikiCS `data.json` at `data/wikics/data.json`, or pass the dataset paths accepted by the experiment scripts. Dataset files are not included. Obtain each dataset from its official or cited source and follow its terms of use.

## Reproducing the study

See [`experiments/README.md`](experiments/README.md) for the main experiment entry points. Each driver accepts `--help` for its options. Use a fresh output directory with `--output`. Full experiments can be computationally intensive.

Generated results, downloaded datasets, and model artifacts are excluded from version control. This repository contains code and instructions, not a deposit of the study's numerical result tables.

## Tests

```bash
python -m pytest -q
```

## Layout

- `graphcompress/` contains graph, attribute, feedback, quotient, and inference components.
- `experiments/` contains experiment scripts and an entry-point index.
- `tests/` contains unit and integration tests.

No license file is included. Reuse permissions should be clarified with the authors before redistribution.
