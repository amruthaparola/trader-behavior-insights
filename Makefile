# Reproduce everything:  make setup && make all
PY := .venv/bin/python

.PHONY: setup prices test results all clean

setup:            ## create the venv and install pinned dependencies + the package
	python3 -m venv .venv
	$(PY) -m pip install --upgrade pip setuptools wheel
	$(PY) -m pip install -r requirements.txt
	$(PY) -m pip install -e .

prices:           ## (re)download daily BTC candles; the CSV is committed, so this is optional
	$(PY) -m sentiment_quant prices

test:             ## run the unit and integration tests
	$(PY) -m pytest -q

results:          ## regenerate reports/results.json, tables and figures
	$(PY) -m sentiment_quant run

all: test results

clean:            ## delete generated outputs (they are fully reproducible)
	rm -rf reports/tables reports/results.json reports/figures/*.png
