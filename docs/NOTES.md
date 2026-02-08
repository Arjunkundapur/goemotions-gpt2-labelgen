# NOTES — Iteration Strategy (Living Feature)

This project is designed so the “label-as-text” behavior can evolve safely over time.

## What to Version
1) **Prompt template version** (`data/prompting.py`)
   - Any change to instructions, formatting, delimiter, or style should bump `prompt_template_version`.
   - Keep delimiter stable if possible; evaluation parsing depends on it.

2) **Label ontology version**
   - At training time, we freeze labels from dataset features into `label_ontology.json`.
   - Any dataset config change (e.g., different source or label mapping) should produce a new ontology hash.

## Telemetry Fields (in every inference response)
- `model_name_or_path`
- `label_ontology_hash`
- `prompt_template_version`
- `timestamp`
- `parsing_warnings`

## Eval Cadence
- Run `make eval` on every model change.
- Maintain a rolling “golden set” (`evaluation/golden_set.json`).

## Data Drift
Watch:
- unknown label rate (parsing)
- abstain rate
- average input length
- delimiter-missing outputs

## Safety / Robustness
- Parsing is strict to ontology; unknown labels are filtered and logged.
- Abstain is heuristic and conservative.
