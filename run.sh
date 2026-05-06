#!/bin/bash
# Run agent_rag using the project's venv (no activation needed)
cd "$(dirname "$0")"
# PYTHONUNBUFFERED=1 so you see output immediately (avoids "nothing runs" while loading)
PYTHONUNBUFFERED=1 ./venv/bin/python agent_rag.py
