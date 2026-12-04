# RE-Insight AI
### Evidence-Grounded AI for Software Reverse Engineering

RE-Insight AI is an AI-powered software reverse engineering research platform combining static binary analysis, machine learning, explainable AI, and local language models.

## Key Features

- Ghidra 12.2 headless binary analysis
- LIEF-based static binary inspection
- ELF, PE and Mach-O format support
- SHA-256 hashing and metadata extraction
- Sections, segments, imports and exports
- Function extraction and decompilation
- Control-flow graph generation
- EMBER 2018 malware classification
- Logistic Regression, Random Forest and LightGBM
- SHAP global and local explainability
- Optional Ollama integration
- 10-page Streamlit dashboard
- FastAPI REST API
- PDF and JSON report generation

## Machine Learning Results

| Model | ROC-AUC |
|---|---:|
| Logistic Regression | 0.8491 |
| Random Forest | 0.9442 |
| LightGBM | 0.9611 |

Reported evaluation: 7,844 training samples and 4,000 held-out test samples.

## Architecture

The platform combines five major components:

1. Binary inspection using LIEF.
2. Reverse engineering using Ghidra.
3. Malware classification using trained ML models.
4. Explainability using SHAP.
5. Evidence-grounded explanations using optional Ollama.

## Screenshots

### Dashboard Overview

![RE-Insight AI dashboard overview](docs/screenshots/dashboard-overview.png)

### SHAP Explainability

![SHAP Summary](docs/screenshots/shap_global_summary.png)

### Model Evaluation

![Model Evaluation](docs/screenshots/model_evaluation_summary.png)

### Control-Flow Graph

![Sample CFG](docs/screenshots/sample_cfg_graph.png)

## Technology Stack

Python, Ghidra, LIEF, Scikit-learn, LightGBM, SHAP, Ollama, Streamlit, FastAPI and ReportLab.

## Installation

```bash
git clone https://github.com/saloniganvir2004-sketch/re-insight-ai.git
cd re-insight-ai

python3 -m venv .venv
source .venv/bin/activate

python -m pip install -r requirements.txt
```

## Run Dashboard

Launch using: `streamlit run ui/dashboard.py`

## Run API

Launch using: `python -m uvicorn api.main:app --reload --host 127.0.0.1 --port 8001`

API documentation: http://127.0.0.1:8001/docs

## Run Tests

Run: `python -m pytest -v`

## Dataset

EMBER 2018 is used for malware classification research. Raw datasets are excluded from this repository.

## Security

The platform performs static binary analysis. Uploaded binaries are not executed.

## Limitations

Ghidra and Ollama require local installation. Some features may not be available in cloud deployments.

## Testing & Validation

- Automated tests: **46 passed**
- Python compilation: successful
- Dashboard launch: verified

## Creator & Project Ownership

**Developed by Saloni Ganvir**

MSc Artificial Intelligence & Data Analytics
Amity University, Noida

## License

License not yet specified.
