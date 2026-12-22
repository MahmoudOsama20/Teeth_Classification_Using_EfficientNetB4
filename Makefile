.PHONY: install install-train install-app lint format test check envcheck

install:        ## core + dev tools
	pip install -e ".[dev]"
	pre-commit install

install-train:  ## training stack (Kaggle)
	pip install -e ".[train]"

install-app:    ## serving stack
	pip install -e ".[app]"

lint:
	ruff check .

format:
	ruff format .
	ruff check --fix .

test:
	pytest

check: lint test

envcheck:       ## make envcheck DATA=/kaggle/input/teeth-dataset/Teeth_Dataset
	python -m oralcls.env_check --data-root $(DATA)
