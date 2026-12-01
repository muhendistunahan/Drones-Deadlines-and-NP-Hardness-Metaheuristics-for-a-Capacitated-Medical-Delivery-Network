"""
Main entry point to run all CMP 3005 experiments and reproduce all tables and figures.
Usage:
    python3 run_all.py
"""

from pathlib import Path
from src.experiments import run_all_experiments

if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent
    run_all_experiments(project_root)
