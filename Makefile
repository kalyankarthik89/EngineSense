.PHONY: help env-conda install install-dev data prepare train-cv train-final predict test dashboard setup-fast

PYTHON ?= python

help:
	@echo "EngineSense — Reproducible Workflows"
	@echo "  make env-conda    Create isolated Conda environment (enginesense)"
	@echo "  make install      Install runtime/test dependencies via pip"
	@echo "  make install-dev  Install runtime + Jupyter notebook dependencies"
	@echo "  make data         Download & verify official NASA C-MAPSS FD001 dataset"
	@echo "  make prepare      Run Phase 2 preparation & split metadata check"
	@echo "  make train-cv     Run full 27-experiment grouped CV & held-out evaluation"
	@echo "  make train-final  Refit frozen final model (100 engines) & evaluate test set"
	@echo "  make predict      Run batch inference CLI on data/raw/test_FD001.txt"
	@echo "  make test         Run automated pytest suite"
	@echo "  make dashboard    Launch interactive Streamlit dashboard"
	@echo "  make setup-fast   Fast reproducible setup: data + train-final + predict + test"

env-conda:
	conda env create -f environment.yml

install:
	$(PYTHON) -m pip install -r requirements.txt

install-dev:
	$(PYTHON) -m pip install -r requirements-dev.txt

data:
	$(PYTHON) scripts/download_dataset.py

prepare:
	$(PYTHON) -m src.prepare_data

train-cv:
	$(PYTHON) -m src.prepare_data
	$(PYTHON) -m src.train

train-final:
	$(PYTHON) -m src.final_train
	$(PYTHON) -m src.final_evaluate

predict:
	$(PYTHON) -m src.predict --input data/raw/test_FD001.txt --model models/final_model.joblib --output reports/batch_predictions.csv

test:
	$(PYTHON) -m pytest -v

dashboard:
	$(PYTHON) -m streamlit run app/streamlit_app.py

setup-fast: data train-final predict test
