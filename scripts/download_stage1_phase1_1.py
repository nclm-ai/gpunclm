from __future__ import annotations

import sys
from pathlib import Path

# Allow direct execution from a source checkout without requiring editable install.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nclm.datasets.visual_alphabet import download_emnist

if __name__ == "__main__":
    import argparse
    import json
    parser = argparse.ArgumentParser(description="Download official NIST EMNIST ByClass data for NCLM Phase 1.1")
    parser.add_argument("--root", default="datasets/stage1_phase1_1_visual_alphabet")
    parser.add_argument("--retries", type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(download_emnist(args.root, retries=args.retries), indent=2, ensure_ascii=False))
