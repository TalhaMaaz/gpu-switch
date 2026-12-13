import json
import os
import socket
import subprocess
import tempfile
import unittest
from types import SimpleNamespace

from fakes import FakeMachine
from gpuswitch import cli, gpu
from gpuswitch.daemon import Switcher, serve
from gpuswitch.gpu import Machine, Stuck

GPU = "sys/bus/pci/devices/0000:01:00.0"


def write(root, rel, text):
    path = os.path.join(root, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)


class Runner:
    """Records commands instead of running them."""

    def __init__(self, fail=None, hang=None, stdout=""):
        self.cmds = []
        self.fail, self.hang, self.stdout = fail, hang, stdout

    def __call__(self, cmd, **kw):
        self.cmds.append(cmd)
        if self.hang and self.hang in cmd:
            raise subprocess.TimeoutExpired(cmd, kw.get("timeout"))
        rc = 1 if self.fail and self.fail in cmd else 0
        return SimpleNamespace(returncode=rc, stdout=self.stdout, stderr="FATAL: boom" if rc else "")


class MachineTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        write(self.root, "sys/bus/pci/devices/0000:01:00.1/vendor", "0x10de\n")   # HDMI audio
        write(self.root, "sys/bus/pci/devices/0000:01:00.1/class", "0x040300\n")
        write(self.root, f"{GPU}/vendor", "0x10de\n")
        write(self.root, f"{GPU}/class", "0x030200\n")
        write(self.root, f"{GPU}/power_state", "D3cold\n")
        write(self.root, "sys/bus/pci/devices/0000:05:00.0/vendor", "0x1002\n")   # AMD iGPU
        write(self.root, "sys/bus/pci/devices/0000:05:00.0/class", "0x030000\n")
        write(self.root, "proc/modules", "nvidia_wmi_ec_backlight 12288 0 - Live 0x0\n")

    def tearDown(self):
        self.tmp.cleanup()

    def machine(self, **kw):
        return Machine(root=self.root, run=Runner(**kw), sleep=lambda s: None)

    def test_finds_the_display_controller(self):
        m = self.machine()
        self.assertEqual(m.address(), "0000:01:00.0")
        self.assertEqual(m.power_state(), "D3cold")

    def test_unrelated_nvidia_named_modules_ignored(self):
        m = self.machine()
        self.assertEqual(m.modules(), {})
        write(self.root, "proc/modules",
              "nvidia_wmi_ec_backlight 12288 0 - Live 0x0\n"
              "nvidia_drm 1 0 - Unloading 0x0\nnvidia 2 3 nvidia_drm, Live 0x0\n")
        self.assertEqual(m.modules(), {"nvidia_drm": "Unloading", "nvidia": "Live"})

    def test_users_found_through_open_files(self):
        m = self.machine()
        os.makedirs(os.path.join(self.root, GPU, "drm", "card0"))
        os.makedirs(os.path.join(self.root, GPU, "drm", "renderD128"))
        procs = {"100": ("python3", "/dev/nvidia0"), "200": ("gnome-shell", "/dev/dri/card0"),
                 "300": ("firefox", "/dev/dri/renderD129"), "400": ("steam", "/dev/nvidiactl")}
        for pid, (name, target) in procs.items():
            write(self.root, f"proc/{pid}/comm", name + "\n")
            os.makedirs(os.path.join(self.root, f"proc/{pid}/fd"))
            os.symlink("/dev/null", os.path.join(self.root, f"proc/{pid}/fd/0"))
            os.symlink(target, os.path.join(self.root, f"proc/{pid}/fd/7"))
        self.assertEqual(m.users(), {100: "python3", 200: "gnome-shell", 400: "steam"})

    def test_load_bypasses_blacklist_and_keeps_system_options(self):
        write(self.root, "lib/modprobe.d/blacklist-nvidia.conf",
              "blacklist nvidia\nalias nvidia off\nalias nvidia-drm off\n")
        write(self.root, "lib/modprobe.d/nvidia-graphics-drivers.conf",
              "options nvidia \"NVreg_DynamicPowerManagement=0x02\"\n"
              "options nvidia NVreg_DynamicPowerManagement=0x02 NVreg_EnableGpuFirmware=1\n"
              "options nvidia NVreg_PreserveVideoMemoryAllocations=1\n"
              "options nvidia-drm modeset=1\noptions snd_hda_intel power_save=1\n")
        m = self.machine()
        m.load()
        folder = os.path.join(self.root, gpu.MODPROBE_DIR)
        modprobes = [c for c in m._run.cmds if c[0] == "modprobe"]
        self.assertEqual([c[-1] for c in modprobes], list(gpu.LOAD_ORDER))
        self.assertTrue(all(c[1:3] == ["-C", folder] for c in modprobes))
        with open(os.path.join(folder, "gpu-switch.conf")) as f:
            conf = f.read()
        self.assertNotIn("alias", conf)
        self.assertNotIn("blacklist", conf)
        self.assertNotIn("snd_hda_intel", conf)
        self.assertIn("PreserveVideoMemoryAllocations=1", conf)
        lines = conf.splitlines()
        self.assertEqual([l for l in lines if "DynamicPowerManagement" in l],
                         ["options nvidia NVreg_DynamicPowerManagement=0x00"],
                         "the system's runtime power-off setting must never reach the driver")

    def test_describe_python_programs(self):
        m = self.machine()
        for pid, comm, argv in (("10", "python3", ["python3", "-u", "train.py", "--epochs", "5"]),
                                ("11", "python3", ["python3", "-m", "ipykernel_launcher", "-f", "k.json"]),
                                ("12", "steam", ["steam"]), ("13", "python3", ["python3"]),
                                ("14", "python", ["python", "-W", "ignore", "notebooks/e1_report.py"]),
                                ("15", "python3", ["python3", "-c", "import torch"])):
            write(self.root, f"proc/{pid}/comm", comm + "\n")
            with open(os.path.join(self.root, f"proc/{pid}/cmdline"), "wb") as f:
                f.write(b"\0".join(a.encode() for a in argv) + b"\0")
        self.assertEqual(m.describe(10), "python3 (train.py)")
        self.assertEqual(m.describe(11), "python3 (ipykernel_launcher)")
        self.assertEqual(m.describe(12), "steam")
        self.assertEqual(m.describe(13), "python3")
        self.assertEqual(m.describe(14), "python (e1_report.py)")
        self.assertEqual(m.describe(15), "python3")
        self.assertEqual(m.describe(99), "?")

    def test_load_failure_reported(self):
        m = self.machine(fail="nvidia_uvm")
        with self.assertRaises(RuntimeError) as cm:
            m.load()
        self.assertIn("nvidia_uvm", str(cm.exception))

    def test_unload_order_and_helpers_stopped_first(self):
        write(self.root, "proc/modules", "".join(f"{n} 1 0 - Live 0x0\n" for n in gpu.LOAD_ORDER))
        m = self.machine()
        m.unload()
        cmds = m._run.cmds
        self.assertEqual(cmds[0][:2], ["systemctl", "stop"])
        self.assertEqual([c[1] for c in cmds[1:]], list(gpu.UNLOAD_ORDER))

    def test_unload_timeout_means_stuck(self):
        write(self.root, "proc/modules", "nvidia_drm 1 0 - Live 0x0\nnvidia 1 0 - Live 0x0\n")
        m = self.machine(hang="nvidia_drm")
        with self.assertRaises(Stuck):
            m.unload()

    def test_rule_written_and_removed(self):
        m = self.machine()
        m.set_rule(True)
        m.set_rule(True)
        self.assertTrue(m.rule_present())
        with open(os.path.join(self.root, gpu.IGNORE_RULE)) as f:
            self.assertIn('TAG+="mutter-device-ignore"', f.read())
        m.set_rule(False)
        self.assertFalse(m.rule_present())
        reloads = [c for c in m._run.cmds if c[:2] == ["udevadm", "control"]]
        self.assertEqual(len(reloads), 2, "udev reloaded only on a change")

    def test_driver_version(self):
        self.assertEqual(self.machine(stdout="595.112.07\n").driver_version(), "595.112.07")
        self.assertIsNone(self.machine(fail="modinfo").driver_version())


class SocketTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "s.sock")
        self.machine = FakeMachine()
        self.server = serve(Switcher(self.machine), self.path)

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.tmp.cleanup()

    def raw(self, data):
        with socket.socket(socket.AF_UNIX) as s:
            s.connect(self.path)
            s.sendall(data)
            return json.loads(s.makefile().readline())

    def test_commands(self):
        r = cli.request({"cmd": "on"}, self.path)
        self.assertTrue(r["ok"])
        self.assertEqual(r["status"]["state"], "on")
        self.machine.holders = {1: "python3"}
        r = cli.request({"cmd": "off"}, self.path)
        self.assertFalse(r["ok"])
        self.assertIn("python3", r["error"])
        self.assertEqual(r["status"]["state"], "on")
        self.machine.holders = {}
        self.assertEqual(cli.request({"cmd": "off"}, self.path)["status"]["state"], "off")

    def test_bad_requests_answered_and_server_survives(self):
        self.assertEqual(self.raw(b"not json\n")["error"], "invalid JSON")
        self.assertIn("JSON object", self.raw(b"[1]\n")["error"])
        self.assertIn("unknown command", self.raw(b'{"cmd": "rm -rf"}\n')["error"])
        self.assertTrue(self.raw(b"\n")["ok"])
        self.assertTrue(cli.request({"cmd": "status"}, self.path)["ok"])

    def test_cli_output(self):
        os.environ["GPU_SWITCH_SOCKET"] = self.path
        try:
            import contextlib
            import io
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(cli.main(["on", "--hdmi"]), 0)
            self.assertIn("on, with HDMI", out.getvalue())
            self.machine.holders = {3: "steam"}
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(cli.main(["off"]), 1)
            self.assertIn("steam", out.getvalue())
        finally:
            del os.environ["GPU_SWITCH_SOCKET"]


if __name__ == "__main__":
    unittest.main()
