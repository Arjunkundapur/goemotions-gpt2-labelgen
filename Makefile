.PHONY: install fmt test train eval serve smoke clean

install:
	python -m pip install --upgrade pip
	pip install -r requirements.txt

test:
	PYTHONPATH=. pytest -q

train:
	PYTHONPATH=. python -m training.train --config configs/train.yaml

eval:
	PYTHONPATH=. python -m evaluation.eval --config configs/eval.yaml

serve:
	PYTHONPATH=. uvicorn serving.app:app --host 0.0.0.0 --port 8000

smoke:
	bash scripts/run_smoke.sh

clean:
	rm -rf __pycache__ .pytest_cache artifacts runs outputs
