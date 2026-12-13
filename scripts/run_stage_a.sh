#!/usr/bin/env bash
set -euo pipefail
python -m nclm.cli dataset generate --out datasets/generated
python -m nclm.cli train --dataset datasets/generated --output artifacts/models/stage_a_v0_1.json
python -m nclm.cli evaluate --model artifacts/models/stage_a_v0_1.json --dataset datasets/generated --split test
python -m pytest
