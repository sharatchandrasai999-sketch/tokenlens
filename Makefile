.PHONY: install test lint typecheck benchmark run count analyze app
install:
	pip install -e ".[dev,app]"
test:
	pytest
lint:
	ruff check src tests evals scripts
	ruff format --check src tests evals scripts
typecheck:
	mypy src/tokenlens evals
benchmark:
	.venv/bin/python -m evals.run_benchmark --out docs/BENCHMARK.md --json-out docs/BENCHMARK.json
run:
	uvicorn tokenlens.api.main:app --host 0.0.0.0 --port 8000 --reload
count:
	tokenlens count --text "Summarize this contract in plain English." --output-tokens 200
analyze:
	tokenlens analyze data/sample_log.jsonl
app:
	streamlit run src/tokenlens/app.py
