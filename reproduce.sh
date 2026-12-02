#!/usr/bin/env bash
# Runs the test suite and every experiment of Section 5 of the paper.
set -uo pipefail

cd "$(dirname "$0")"

python -m pytest

python -m exp.exp1
python -m exp.exp2
python -m exp.exp3
python -m exp.exp4
