"""Create a small demo part (an L bracket with a rib) as a closed STL."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import slm_distortion as S  # noqa: E402


def bracket(h=2.0):
    occ = np.zeros((30, 10, 20), bool)      # 60 x 20 x 40 mm
    occ[:, :, :3] = True                    # base
    occ[:3, :, :] = True                    # wall
    for k in range(20):                     # rib
        occ[:max(0, 24 - k), 4:6, k] = True
    P, C, _ = S.voxel_mesh(occ, h)
    q = S.surface_nodes(C)[1]
    return P[np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])]


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "bracket.stl"
    S.write_stl(out, bracket())
    print("saved:", out)
