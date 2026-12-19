PYTHON ?= .venv/bin/python

.PHONY: validate splits eda experiments ablation demo app all

validate:
	$(PYTHON) scripts/03_validate_corpus.py --corpus data/corpus --metadata data/metadata.csv

splits:
	$(PYTHON) scripts/04_make_splits.py

eda:
	$(PYTHON) scripts/05_eda.py

experiments:
	$(PYTHON) experiments/run_all.py --config config/experiment.yaml

ablation:
	$(PYTHON) experiments/run_ablation.py --config config/experiment.yaml

demo:
	$(PYTHON) experiments/train_demo_model.py

app:
	$(PYTHON) -m streamlit run app/streamlit_app.py

all: validate splits eda experiments ablation demo app
