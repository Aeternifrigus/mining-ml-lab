.PHONY: install data test train benchmark
install:
	pip install -r requirements.txt
data:
	python scripts/fetch_minelib.py newman1
test:
	python -m pytest -q tests
train:
	python scripts/train_ppo.py --steps 250000
benchmark:
	python scripts/run_benchmark.py --n 3 --hind-time 60
