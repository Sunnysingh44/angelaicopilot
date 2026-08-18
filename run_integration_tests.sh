#!/bin/bash

# Run integration tests

echo "Running integration tests..."

# Install test dependencies
pip install -r tests/integration/requirements.txt

# Run pytest
pytest tests/integration/ -v
