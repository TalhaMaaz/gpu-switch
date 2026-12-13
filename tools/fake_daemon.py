"""Run the real service logic against a simulated GPU, without root.

For developing the Quick Settings toggle:

    python3 tools/fake_daemon.py /tmp/gpu-switch-test.sock
    GPU_SWITCH_SOCKET=/tmp/gpu-switch-test.sock gpu-switch status

Programs "using" the GPU are read from <socket>.users (one name per line), so
you can try the refusal and HDMI log-out paths by editing that file.
"""

import logging
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from fakes import FakeMachine  # noqa: E402
from gpuswitch.daemon import Switcher, run  # noqa: E402


class SlowMachine(FakeMachine):
    def __init__(self, users_file):
        super().__init__()
        self.users_file = users_file

    def load(self):
        time.sleep(1.5)
        super().load()

    def unload(self):
        time.sleep(1)
        super().unload()

    def users(self):
        try:
            with open(self.users_file) as f:
                names = [n.strip() for n in f if n.strip()]
        except OSError:
            names = []
        self.holders = {1000 + i: n for i, n in enumerate(names)}
        return dict(self.holders)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/gpu-switch-test.sock"
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    return run(Switcher(SlowMachine(path + ".users")), path)


if __name__ == "__main__":
    sys.exit(main())
