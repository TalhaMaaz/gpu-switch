"""A stand-in for gpuswitch.gpu.Machine that records what it was asked to do."""

from gpuswitch.gpu import LOAD_ORDER, Stuck


class FakeMachine:
    def __init__(self, gpu=True, driver="595.112.07"):
        self.gpu = "/sys/bus/pci/devices/0000:01:00.0" if gpu else None
        self.driver = driver
        self.loaded = {}
        self.rule = False
        self.power = "D3cold"
        self.holders = {}
        self.calls = []
        self.fail_load = None
        self.stuck = False
        self.power_cut_on_unload = True
        self.fail_unload = None
        self.holders_leave_after = None   # users() calls before holders go away

    def address(self):
        return "0000:01:00.0" if self.gpu else None

    def power_state(self):
        return self.power if self.gpu else ""

    def modules(self):
        return dict(self.loaded)

    def driver_version(self):
        self.calls.append("modinfo")
        return self.driver

    def rule_present(self):
        return self.rule

    def users(self):
        if self.holders_leave_after is not None:
            if self.holders_leave_after == 0:
                self.holders = {}
            self.holders_leave_after -= 1
        return dict(self.holders)

    def describe(self, pid):
        return self.holders.get(pid, "?")

    def load(self):
        self.calls.append("load")
        self.loaded["nvidia"] = "Live"
        self.power = "D0"
        if self.fail_load:
            raise RuntimeError(self.fail_load)
        for m in LOAD_ORDER:
            self.loaded[m] = "Live"

    def unload(self):
        self.calls.append("unload")
        if self.stuck:
            self.loaded["nvidia_drm"] = "Unloading"
            raise Stuck("nvidia_drm didn't unload within 20 s")
        if self.fail_unload:
            for m in ("nvidia_drm", "nvidia_modeset"):
                self.loaded.pop(m, None)
            raise RuntimeError(self.fail_unload)
        self.loaded = {}
        if self.power_cut_on_unload:
            self.power = "D3cold"

    def wait_power_off(self):
        return self.power == "D3cold"

    def set_rule(self, present):
        if present != self.rule:
            self.calls.append(f"rule {'on' if present else 'off'}")
        self.rule = present

    def announce_display(self):
        self.calls.append("announce")
