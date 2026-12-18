PY := .venv/bin/python

.PHONY: setup data train train-fast test lint api dashboard stream drift notebook docker all

setup:            ## create venv and install everything
	python3 -m venv .venv && $(PY) -m pip install -U pip && $(PY) -m pip install -r requirements-dev.txt

data:             ## download + verify the dataset
	$(PY) main.py download

train:            ## all models with 5-fold out-of-fold selection (~15 min on an M2 laptop)
	$(PY) main.py train

train-fast:       ## only the fast models (~2 min)
	$(PY) main.py train --models logreg_baseline logreg hist_gb

test:
	$(PY) -m pytest

lint:
	.venv/bin/ruff check .

api:
	$(PY) main.py serve

dashboard:
	.venv/bin/streamlit run dashboard/app.py

stream:           ## replay demo transactions against the running API
	$(PY) scripts/simulate_stream.py --n 300

drift:
	$(PY) scripts/drift_check.py

notebook:         ## re-execute the EDA notebook in place
	.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb

docker:
	docker compose up --build

all: data train test
