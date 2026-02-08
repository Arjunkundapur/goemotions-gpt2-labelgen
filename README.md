# GoEmotions GPT-2 Label-as-Text (Multi-Label) — Production-Grade Repo

This repo fine-tunes **GPT-2** on the Hugging Face **GoEmotions** dataset for **multi-label emotion recognition**, framed as a **causal language modeling** task where the model **generates comma-separated emotion labels**.

Key properties:
- Multi-label classification via **generation** (`"Emotions: joy, gratitude"`)
- **Versioned prompt template** (single source of truth)
- **Frozen label ontology** saved at training time and reused for evaluation/inference
- Deterministic evaluation (default `do_sample=False`)
- FastAPI service with robust parsing/validation and telemetry fields
- Tests for prompting, parsing, and API health/behavior

---

## Setup

### 1) Create env + install deps
```bash
python -m venv .venv
source .venv/bin/activate
make install
```

(Windows PowerShell)
```powershell
python -m venv .venv
. .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## Train

Default config trains for 1 epoch on CPU (slow) or GPU (faster if available).

```bash
make train
```

Artifacts written to:
- `artifacts/label_ontology.json` (frozen ontology)
- `artifacts/metadata.json`
- `artifacts/model/` (HF model dir, also includes ontology + metadata copies)

To swap model size:
- Edit `configs/train.yaml` and set `model_name_or_path: gpt2-medium`

---

## Evaluate

Generation-based evaluation on `test` split:

```bash
make eval
```

Outputs:
- `artifacts/metrics_test.json`
- `artifacts/predictions_test.jsonl`

Metrics include micro/macro F1 + per-label F1, and unknown-label rate.

---

## Serve (FastAPI)

```bash
make serve
```

Endpoints:
- `GET /health`
- `POST /predict`

Example:
```bash
curl -s http://localhost:8000/health | jq

curl -s http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"text":"I am so happy and grateful today!", "return_raw": true}' | jq
```

Model directory can be overridden:
```bash
MODEL_DIR=artifacts/model uvicorn serving.app:app --host 0.0.0.0 --port 8000
```

---

## Docker (CPU)

Build + run:
```bash
docker build -t goemotions-gpt2 .
docker run -p 8000:8000 -v $(pwd)/artifacts:/app/artifacts goemotions-gpt2
```

Or compose:
```bash
docker compose up --build
```

---

## Tests

```bash
make test
```

---

## Notes on Performance

- CPU training will be slow. For free GPU:
  - Run in Colab, install deps, and run `make train` / `make eval`.
- You can reduce `train_max_examples` / `eval_max_examples` in `configs/train.yaml` to iterate quickly.
