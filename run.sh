#!/bin/bash
# Run the Srawung Retention website with the project's own Python (.venv),
# so it never picks up another Python installation (e.g. Miniconda).
cd "$(dirname "$0")"

if [ ! -x .venv/bin/python ]; then
  echo "Setting up the Python environment (first run only)..."
  python3 -m venv .venv && .venv/bin/pip install -q -r requirements.txt || exit 1
fi
if [ ! -f models/model.joblib ]; then
  echo "Training the model (first run only)..."
  .venv/bin/python -m src.train || exit 1
fi
exec .venv/bin/python -m streamlit run app.py "$@"
