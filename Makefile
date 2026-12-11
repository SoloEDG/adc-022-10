PYTHON ?= python3
.PHONY: check demo bench clean

check:
	$(PYTHON) -m compileall -q dptrain tests
	$(PYTHON) -m unittest discover -s tests -v

demo:
	$(PYTHON) -m dptrain train --steps 8 --batch 64 --workers 1 --chunks 0 \
		--sigma 0.1 --clip 1.0 --lr 0.5 --seed 7 --save /tmp/adc022-demo.npz
	$(PYTHON) -m dptrain audit --checkpoint /tmp/adc022-demo.npz

bench:
	$(PYTHON) benchmarks/baseline.py

clean:
	rm -rf __pycache__ dptrain/__pycache__ tests/__pycache__ benchmarks/__pycache__
