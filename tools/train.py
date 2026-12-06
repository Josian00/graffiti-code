"""Stage 2: train a model.

    python -m tools.train --model convnext_tiny --out_dir runs/convnext
    python -m tools.train --model swint --data.color_policy scanner
    python -m tools.train --data.dual_view false --data.rotation dihedral
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run by path or with -m

from printpipe.config import TrainConfig
from printpipe.engine import train

from tools._cli import from_command_line


def main(cfg: TrainConfig | None = None) -> None:
    cfg = cfg or from_command_line(TrainConfig(), __doc__)
    checkpoint = train(cfg)
    print(f"best checkpoint: {checkpoint}")


if __name__ == "__main__":
    main()
