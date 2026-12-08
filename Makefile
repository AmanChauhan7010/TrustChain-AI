.PHONY: install dataset train evaluate test backend frontend

install:
	python3.12 -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -r requirements-full.txt
	cd frontend && npm install

dataset:
	.venv/bin/python scripts/generate_dataset.py --seed 42 --num-invoices 10000 --num-vendors 400

train:
	.venv/bin/python backend/app/ml/train_models.py

evaluate:
	.venv/bin/python experiments/run_evaluation.py

test:
	.venv/bin/pytest backend/tests -v

backend:
	TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 .venv/bin/uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload

frontend:
	cd frontend && npm run dev
