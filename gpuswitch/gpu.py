"""Everything that touches the machine: sysfs, /proc, modprobe, udev and systemd.

The rest of the program only talks to `Machine`, so tests can swap in a fake.
`root` lets tests point the file reads and writes at a temporary folder.
"""

import glob
import os
import subprocess
import time

LOAD_ORDER = ("nvidia", "nvidia_uvm", "nvidia_modeset", "nvidia_drm")
UNLOAD_ORDER = tuple(reversed(LOAD_ORDER))

# NVIDIA's own helpers keep the device open; they're started by udev when the
# driver appears and must be stopped before it can be unloaded.
HELPER_SERVICES = ("nvidia-persistenced.service", "nvidia-powerd.service")
HELPER_PROCESSES = ("nvidia-persistenced", "nvidia-powerd")

# Compositors: when one of these holds the GPU (HDMI in use), the only way to
# make it let go is a new login session.
DESKTOP_PROCESSES = ("gnome-shell", "Xwayland", "mutter", "kwin_wayland")

IGNORE_RULE = "run/udev/rules.d/61-gpu-switch.rules"
RULE_TEXT = """\
# Written by gpu-switch while the NVIDIA GPU is on without HDMI. Tells GNOME
# (mutter) to leave the GPU alone, so it can be switched off without logging out.
# Lives in /run, so it is gone after a reboot.
SUBSYSTEM=="drm", KERNEL=="card[0-9]*", ATTRS{vendor}=="0x10de", TAG+="mutter-device-ignore"
"""

# modprobe reads only this folder (-C), so the "alias nvidia off" that
# prime-select writes to keep the driver from loading at boot doesn't apply.
MODPROBE_DIR = "run/gpu-switch/modprobe.d"
SYSTEM_MODPROBE_DIRS = ("usr/lib/modprobe.d", "lib/modprobe.d", "etc/modprobe.d", "run/modprobe.d")
OVERRIDES = (
    # Keep the GPU awake while the driver is loaded. The driver's own runtime
    # power-off failed to wake again on a Dell G15 5515 (GFW_BOOT timeout,
    # Xid 119 and 154) and only a reboot recovered it. Power is cut by
    # unloading the driver instead, which hands the GPU to the kernel's
    # generic power management.
    "options nvidia NVreg_DynamicPowerManagement=0x00",
    # No text console on the NVIDIA GPU: it would keep the driver loaded.
    "options nvidia_drm modeset=1 fbdev=0",
)

# Never take this from the system config: the driver's own runtime power-off
# is what crashed the GPU (see OVERRIDES).
DROPPED_OPTIONS = ("NVreg_DynamicPowerManagement=",)

RMMOD_TIMEOUT = 20
POWER_OFF_TIMEOUT = 15


class Stuck(Exception):
    """The driver didn't respond: only a reboot recovers the GPU."""


class Machine:
    def __init__(self, root="/", run=subprocess.run, sleep=time.sleep):
        self.root = root
        self._run = run
        self._sleep = sleep
        self.gpu = self.find_gpu()

    # ---- reading ---------------------------------------------------------

    def path(self, rel):
        return os.path.join(self.root, rel.lstrip("/"))

    def _read(self, path, default=""):
        try:
            with open(path) as f:
                return f.read().strip()
        except OSError:
            return default

    def find_gpu(self):
        """sysfs folder of the NVIDIA display controller, or None."""
        for dev in sorted(glob.glob(self.path("sys/bus/pci/devices/*"))):
            if self._read(os.path.join(dev, "vendor")) != "0x10de":
                continue
            if self._read(os.path.join(dev, "class"))[:6] in ("0x0300", "0x0302"):
                return dev
        return None

    def address(self):
        return os.path.basename(self.gpu) if self.gpu else None

    def power_state(self):
        """D0 (on), D3hot or D3cold (power cut); "" if unknown."""
        return self._read(os.path.join(self.gpu, "power_state")) if self.gpu else ""

    def modules(self):
        """Loaded NVIDIA driver modules -> their state (Live, Loading, Unloading)."""
        found = {}
        try:
            with open(self.path("proc/modules")) as f:
                for line in f:
                    parts = line.split()
                    if len(parts) >= 5 and parts[0] in LOAD_ORDER:
                        found[parts[0]] = parts[4]
        except OSError:
            pass
        return found

    def driver_version(self):
        """Version of the NVIDIA module for the running kernel, or None."""
        try:
            r = self._run(["modinfo", "-F", "version", "nvidia"],
                          capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            return None
        out = r.stdout.strip()
        return out.splitlines()[0] if r.returncode == 0 and out else None

    def rule_present(self):
        return os.path.exists(self.path(IGNORE_RULE))

    def device_nodes(self):
        """Paths of device files that belong to the NVIDIA GPU."""
        nodes = set()
        if self.gpu:
            for d in glob.glob(os.path.join(self.gpu, "drm", "*")):
                nodes.add("/dev/dri/" + os.path.basename(d))
        return nodes

    def users(self):
        """Processes with the NVIDIA GPU open: {pid: name}."""
        nodes = self.device_nodes()
        found = {}
        me = str(os.getpid())
        for fd_dir in glob.glob(self.path("proc/[0-9]*/fd")):
            pid = fd_dir.split(os.sep)[-2]
            if pid == me:
                continue
            try:
                fds = os.listdir(fd_dir)
            except OSError:
                continue
            for fd in fds:
                try:
                    target = os.readlink(os.path.join(fd_dir, fd))
                except OSError:
                    continue
                if target.startswith("/dev/nvidia") or target in nodes:
                    name = self._read(os.path.join(os.path.dirname(fd_dir), "comm"), "?")
                    found[int(pid)] = name
                    break
        return found

    def describe(self, pid):
        """A name to show the user: the program, plus the script for Python."""
        name = self._read(self.path(f"proc/{pid}/comm"), "?")
        if name.startswith("python"):
            try:
                with open(self.path(f"proc/{pid}/cmdline"), "rb") as f:
                    args = [a.decode(errors="replace") for a in f.read().split(b"\0") if a]
            except OSError:
                args = []
            rest = iter(args[1:])
            for arg in rest:
                if arg == "-c":
                    break
                if arg == "-m":
                    module = next(rest, "")
                    return f"{name} ({module})" if module else name
                if arg in ("-W", "-X", "--check-hash-based-pycs"):
                    next(rest, None)        # option with a value
                elif not arg.startswith("-"):
                    return f"{name} ({os.path.basename(arg)})"
        return name

    # ---- changing --------------------------------------------------------

    def _modprobe_config(self):
        """Folder with the system's NVIDIA options plus ours (later lines win)."""
        lines = []
        for d in SYSTEM_MODPROBE_DIRS:
            for conf in sorted(glob.glob(os.path.join(self.path(d), "*.conf"))):
                for line in self._read(conf).splitlines():
                    words = line.split()
                    if len(words) < 3 or words[0] != "options" or words[1].replace("-", "_") not in LOAD_ORDER:
                        continue
                    params = [w for w in words[2:]
                              if not any(w.strip('"').startswith(d) for d in DROPPED_OPTIONS)]
                    if params:
                        lines.append(" ".join(words[:2] + params))
        folder = self.path(MODPROBE_DIR)
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "gpu-switch.conf"), "w") as f:
            f.write("# Generated by gpu-switch each time it switches the GPU on.\n")
            f.write("\n".join(lines + list(OVERRIDES)) + "\n")
        return folder

    def load(self):
        """Load the driver; raises RuntimeError with modprobe's message."""
        folder = self._modprobe_config()
        for module in LOAD_ORDER:
            r = self._run(["modprobe", "-C", folder, module],
                          capture_output=True, text=True, timeout=60)
            if r.returncode != 0:
                raise RuntimeError(f"couldn't load {module}: {(r.stderr or r.stdout).strip()}")
        self._run(["udevadm", "settle", "--timeout=10"], capture_output=True)

    def unload(self):
        """Unload the driver. Raises Stuck if the kernel doesn't return."""
        self._run(["systemctl", "stop", *HELPER_SERVICES], capture_output=True)
        for module in UNLOAD_ORDER:
            if module not in self.modules():
                continue
            try:
                r = self._run(["rmmod", module], capture_output=True, text=True,
                              timeout=RMMOD_TIMEOUT)
            except subprocess.TimeoutExpired:
                raise Stuck(f"{module} didn't unload within {RMMOD_TIMEOUT} s") from None
            if r.returncode != 0:
                raise RuntimeError(f"couldn't unload {module}: {(r.stderr or r.stdout).strip()}")

    def wait_power_off(self, timeout=POWER_OFF_TIMEOUT):
        """True once the kernel has cut the GPU's power."""
        for _ in range(timeout * 2):
            if self.power_state() == "D3cold":
                return True
            self._sleep(0.5)
        return self.power_state() == "D3cold"

    def set_rule(self, present):
        """Add or remove the "GNOME, leave this GPU alone" udev rule."""
        path = self.path(IGNORE_RULE)
        if present == os.path.exists(path):
            return
        if present:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                f.write(RULE_TEXT)
        else:
            os.unlink(path)
        self._run(["udevadm", "control", "--reload"], capture_output=True)

    def announce_display(self):
        """Re-send the GPU's display device to the desktop so it can pick it up."""
        for card in glob.glob(os.path.join(self.gpu or "", "drm", "card*")):
            self._run(["udevadm", "trigger", "--action=change", card], capture_output=True)
