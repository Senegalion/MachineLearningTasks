PYTHON ?= .venv/bin/python
RUN = PYTHONPATH=src $(PYTHON) -m face_analysis

.PHONY: install train test-celeba select-widerface label-widerface test-widerface train-detector camera camera-cnn test zip

install:
	python3 -m venv .venv
	$(PYTHON) -m pip install -r requirements.txt

train:
	$(RUN) train eyeglasses
	$(RUN) train male

test-celeba:
	$(RUN) test-celeba

select-widerface:
	$(RUN) select-widerface

label-widerface:
	$(RUN) label-widerface

test-widerface:
	$(RUN) test-widerface

train-detector:
	$(RUN) train-detector

camera:
	PYTHONPATH=src $(PYTHON) camera.py --detector cascade

camera-cnn:
	PYTHONPATH=src $(PYTHON) camera.py --detector cnn

test:
	PYTHONPATH=src $(PYTHON) -m pytest -q tests

zip:
	rm -f source.zip
	zip -r source.zip src tests resources camera.py Makefile pyproject.toml requirements.txt README.md \
		-x '*/__pycache__/*' '*.pyc' '*/.DS_Store'
