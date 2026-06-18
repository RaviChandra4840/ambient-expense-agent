.PHONY: install playground test lint run-service generate-traces grade

# Install project dependencies
install:
	agents-cli install

# Start the local playground UI with the custom FastAPI app
playground:
	uv run uvicorn expense_agent.fast_api_app:app --host 127.0.0.1 --port 8585

# Run integration tests
test:
	uv run pytest tests/integration

# Run code linter
lint:
	agents-cli lint

# Run the ambient web service on port 8585
run-service:
	uv run uvicorn expense_agent.fast_api_app:app --host 127.0.0.1 --port 8585

# Generate evaluation traces
generate-traces:
	uv run python tests/eval/generate_traces.py

# Grade the evaluation traces using the custom metrics configuration
grade:
	agents-cli eval grade --traces artifacts/traces/generated_traces.json --config tests/eval/eval_config.yaml

