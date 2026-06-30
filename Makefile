# Makefile - convenience wrapper around the build, test, and demo flows.
# `make help` lists targets.

PYTHON ?= python3

.PHONY: help build install test train chaos bench all clean

help:
	@echo "Distributed GPU Cluster Coordinator"
	@echo ""
	@echo "  make build     Compile the C++ ring extension and install the package"
	@echo "  make test      Run the full test suite (pytest)"
	@echo "  make train     Run the end-to-end training simulation"
	@echo "  make chaos     Run the node-failure + checkpoint-recovery demo"
	@echo "  make bench     Run performance benchmarks"
	@echo "  make all       build -> test -> train -> chaos -> bench"
	@echo "  make clean     Remove build artifacts and checkpoint stores"

build install:
	$(PYTHON) -m pip install -e . --break-system-packages -q || $(PYTHON) -m pip install -e . -q

test:
	$(PYTHON) -m pytest tests/ -v

train:
	$(PYTHON) src/coordinator/main.py --config configs/cluster_config.yaml

chaos:
	$(PYTHON) scripts/chaos_injector.py --world 4 --steps 40 --victim 2

bench:
	$(PYTHON) benchmarks/bench.py

all: build test train chaos bench

clean:
	rm -rf build *.egg-info dist
	rm -rf _ckpt_store _bench_ckpt _chaos_ckpt
	find . -name '__pycache__' -type d -prune -exec rm -rf {} +
	find . -name '*.so' -delete
	rm -rf .pytest_cache
