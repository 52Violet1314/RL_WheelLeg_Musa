#!/usr/bin/env python3
"""Print the MUSA / Warp / MJWarp / torch stack used by training."""

import mujoco
import mujoco_warp as mjw
import torch
import torch_musa  # noqa: F401
import warp as wp


def main():
    wp.init()
    print("torch       ", torch.__version__)
    print("torch_musa  ", torch_musa.__version__)
    print("musa avail  ", torch.musa.is_available(), "count", torch.musa.device_count())
    print("warp        ", wp.__version__)
    print("mjwarp      ", mjw.__version__)
    print("mujoco      ", mujoco.__version__)
    print("toolkit     ", wp.get_musa_toolkit_version())
    print("driver      ", wp.get_musa_driver_version())
    for d in wp.get_devices():
        print("device      ", d)


if __name__ == "__main__":
    main()
