PYTEST ?= $(shell if [ -x .venv/bin/pytest ]; then echo .venv/bin/pytest; else echo pytest; fi)
MATURIN ?= $(shell if [ -x .venv/bin/maturin ]; then echo .venv/bin/maturin; else echo maturin; fi)

.PHONY: verify test-rust test-python build clean

build:
	$(MATURIN) develop --release

test-rust:
	cargo test --manifest-path epistemic_core/Cargo.toml

test-python:
	$(PYTEST) -v

verify: test-rust test-python

clean:
	cargo clean --manifest-path epistemic_core/Cargo.toml
	rm -rf .pytest_cache dist build src/epistemic_engine/*.so src/epistemic_engine/*.pyd
