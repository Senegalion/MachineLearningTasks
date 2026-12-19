PYTHON ?= python3
RUN = PYTHONPATH=src $(PYTHON) -m movie_mf

.PHONY: install evaluate tune submission test zip

install:
	$(PYTHON) -m pip install -r requirements.txt

evaluate:
	$(RUN) evaluate

tune:
	$(RUN) tune

submission:
	$(RUN) predict --output submission.csv

test:
	PYTHONPATH=src $(PYTHON) -m pytest -q tests

zip:
	rm -f code.zip
	zip -r code.zip src tests movie resources Makefile pyproject.toml requirements.txt README.md TASK.md \
		-x '*/__pycache__/*' '*.pyc' '*/.DS_Store'
