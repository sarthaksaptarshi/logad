DS ?= hdfs
PY = python

.PHONY: selftest clean paper

# End-to-end smoke test on synthetic data (no downloads needed)
selftest:
	$(PY) -m src.make_synthetic
	$(PY) -m src.parse   --dataset $(DS)
	$(PY) -m src.windows --dataset $(DS)
	$(PY) -m src.train   --dataset $(DS) --precision fp32 --epochs 2
	$(PY) -m src.quantize_ptq --dataset $(DS)
	$(PY) -m src.train   --dataset $(DS) --precision qat  --epochs 2
	$(PY) -m src.evaluate --dataset $(DS) --precision all

# One real dataset end-to-end (after downloading into data/raw/)
run:
	$(PY) -m src.parse   --dataset $(DS)
	$(PY) -m src.windows --dataset $(DS)
	$(PY) -m src.train   --dataset $(DS) --precision fp32
	$(PY) -m src.quantize_ptq --dataset $(DS)
	$(PY) -m src.train   --dataset $(DS) --precision qat --epochs 3
	$(PY) -m src.evaluate --dataset $(DS) --precision all

paper:
	cd paper && latexmk -pdf main.tex

clean:
	rm -rf models results/*.csv data/proc/* __pycache__ src/__pycache__
