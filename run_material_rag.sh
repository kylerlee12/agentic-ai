#!/bin/bash
# Run material_rag using the project's venv (no activation needed)
cd "$(dirname "$0")"
./venv/bin/python -m material_rag.run "$@"
