from __future__ import annotations

import sys
from pathlib import Path

# Allow direct execution from a source checkout without requiring editable install.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nclm.datasets.visual_alphabet import prepare_emnist

if __name__ == "__main__":
    import argparse
    import json
    parser = argparse.ArgumentParser(description="Prepare NCLM Phase 1.1 EMNIST ByClass visual alphabet data")
    parser.add_argument("--root", default="datasets/stage1_phase1_1_visual_alphabet")
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=20261212)
    args = parser.parse_args()
    print(json.dumps(prepare_emnist(args.root, validation_ratio=args.validation_ratio, seed=args.seed), indent=2, ensure_ascii=False))
