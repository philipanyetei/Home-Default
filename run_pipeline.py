"""Run the full analysis: profile -> clean -> features -> explore -> charts.

Usage:  python run_pipeline.py            (everything)
        python run_pipeline.py --no-charts
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from home_default.pipeline import run  # noqa: E402

if __name__ == "__main__":
    run(charts="--no-charts" not in sys.argv)
