"""gpu-switchd: the root service that switches the NVIDIA GPU on and off.

Off   no driver loaded; the kernel cuts the GPU's power (D3cold), which saves
      several watts on battery.
On    driver loaded, GPU awake. By default GNOME is told to ignore the GPU, so
      it can be switched off again without logging out; programs use it for
      CUDA, Vulkan and PRIME offload. "On with HDMI" lets GNOME use it too,
      which the HDMI port needs on laptops where it's wired to the NVIDIA GPU;
      switching off from there needs a log-out, because GNOME holds the GPU.

Clients talk to it over a Unix socket, one JSON object per line:
    {"cmd": "status", "users": true}   {"cmd": "on", "hdmi": false}   {"cmd": "off"}
"""

import argparse
import grp
import json
import logging
import os
import signal
import socketserver
import sys
import threading
import time

from . import SOCKET_PATH, __version__
from .gpu import DESKTOP_PROCESSES, HELPER_PROCESSES, Machine, Stuck

log = logging.getLogger("gpu-switchd")

PENDING_CHECK_SECS = 2
# A program that's just closing (a game shutting down, a monitoring tool that
# looks at the GPU for a moment) gets this long before switching off is refused.
GRACE_SECS = 2.0
GRACE_STEP = 0.25


class SwitchError(Exception):
    """Shown to the user as is."""


class Switcher:
    def __init__(self, machine, sleep=time.sleep):
        self.m = machine
        self._sleep = sleep
        self.lock = threading.Lock()     # one switch at a time
        self.busy = None                 # "on" or "off" while switching
        self.pending_off = False         # waiting for a log-out to finish switching off
        self.stuck = None                # message once the driver stopped responding
        self.message = ""                # last thing worth telling the user
        self._driver = None

    # ---- state -----------------------------------------------------------

    def driver(self):
        if self._driver is None:
            self._driver = self.m.driver_version()
        return self._driver

    def state(self):
        if self.m.gpu is None:
            return "absent"
        modules = self.m.modules()
        if self.stuck or any(s == "Unloading" for s in modules.values()):
            return "stuck"
        if self.busy:
            return "switching-" + self.busy
        if "nvidia" not in modules:
            return "off"
        return "pending-off" if self.pending_off else "on"

    def status(self, users=False):
        state = self.state()
        on = state in ("on", "pending-off", "switching-off", "stuck")
        data = {
            "version": __version__,
            "state": state,
            "hdmi": on and not self.m.rule_present(),
            "power": self.m.power_state(),
            "gpu": self.m.address(),
            "driver": self.driver(),
            "message": self.stuck or self.message,
        }
        if users and on:
            data["users"] = sorted({self.m.describe(pid) for pid in self._users()})
        return data

    def _users(self):
        return {pid: name for pid, name in self.m.users().items() if name not in HELPER_PROCESSES}

    # ---- switching -------------------------------------------------------

    def _check(self):
        if self.m.gpu is None:
            raise SwitchError("No NVIDIA GPU found.")
        if self.state() == "stuck":
            raise SwitchError("The GPU stopped responding. Restart the computer to recover it.")

    def on(self, hdmi=False):
        if not self.lock.acquire(blocking=False):
            raise SwitchError("Already switching, try again in a moment.")
        try:
            self._check()
            if "nvidia" in self.m.modules():
                return self._change_mode(hdmi)
            if not self.driver():
                self._driver = None  # maybe installed since; look again next time
                raise SwitchError("The NVIDIA driver isn't installed for this kernel.")
            self.busy = "on"
            self.m.set_rule(not hdmi)
            try:
                self.m.load()
            except Exception as e:
                log.error("switching on failed: %s", e)
                self._unload_quietly()
                raise SwitchError(f"Couldn't switch the GPU on: {e}") from None
            self.message = ("On with HDMI. If the HDMI screen stays dark, log out and back in."
                            if hdmi else "")
            log.info("GPU on%s (power %s)", " with HDMI" if hdmi else "", self.m.power_state())
        finally:
            self.busy = None
            self.lock.release()

    def _change_mode(self, hdmi):
        """GPU already on: cancel a pending switch-off, or add or drop HDMI."""
        currently_hdmi = not self.m.rule_present()
        if self.pending_off:
            self.pending_off = False
            if hdmi:
                self.m.set_rule(False)
                self.message = ""
                log.info("pending switch-off cancelled")
            else:
                self.message = "Staying on. HDMI stops after you log out."
            return
        if hdmi == currently_hdmi:
            return
        self.m.set_rule(not hdmi)
        if hdmi:
            self.m.announce_display()
            self.message = "HDMI enabled. If the HDMI screen stays dark, log out and back in."
        else:
            self.message = "HDMI stops after you log out; the GPU stays on." if self._desktop_users() else ""
        log.info("HDMI %s", "enabled" if hdmi else "disabled")

    def _desktop_users(self):
        return {p: n for p, n in self._users().items() if n in DESKTOP_PROCESSES}

    def off(self):
        if not self.lock.acquire(blocking=False):
            raise SwitchError("Already switching, try again in a moment.")
        try:
            self._check()
            if "nvidia" not in self.m.modules():
                self.m.set_rule(False)
                self.pending_off = False
                return
            users = self._users()
            others = self._others(users)
            waited = 0.0
            while others and waited < GRACE_SECS:
                self._sleep(GRACE_STEP)
                waited += GRACE_STEP
                users = self._users()
                others = self._others(users)
            if others:
                names = sorted({self.m.describe(pid) for pid in others})
                raise SwitchError("Close these programs first, they're using the GPU: "
                                  + ", ".join(names))
            if users:
                # The desktop is driving a screen through the GPU (HDMI): it lets
                # go only when the session ends.
                self.m.set_rule(True)
                self.pending_off = True
                self.message = "Log out and back in to finish switching off."
                log.info("switch-off waits for the desktop to release the GPU")
                return
            self._unload()
        finally:
            self.lock.release()

    @staticmethod
    def _others(users):
        return [pid for pid, name in users.items() if name not in DESKTOP_PROCESSES]

    def _unload(self):
        self.busy = "off"
        try:
            self.m.unload()
        except Stuck as e:
            self.stuck = "The GPU stopped responding. Restart the computer to recover it."
            log.error("unload stuck: %s", e)
            raise SwitchError(self.stuck) from None
        except RuntimeError as e:
            # Something opened the GPU between the check and the unload. The
            # kernel refused, so nothing is harmed; put back what was removed
            # so the GPU isn't left half switched off.
            log.error("switching off failed: %s", e)
            try:
                self.m.load()
            except Exception as again:
                log.error("restoring the driver failed: %s", again)
            raise SwitchError("A program started using the GPU while it was switching off, "
                              "so it stays on. Close it and try again.") from None
        finally:
            self.busy = None
        self.pending_off = False
        self.m.set_rule(False)
        cut = self.m.wait_power_off()
        self.message = "" if cut else "Driver unloaded, but the GPU's power wasn't cut."
        log.info("GPU off (power %s)", self.m.power_state())

    def _unload_quietly(self):
        try:
            self.m.unload()
        except Exception as e:  # already reporting the first error
            log.error("cleanup after failed switch-on: %s", e)
        self.m.set_rule(False)

    def tick(self):
        """Finish a pending switch-off once the desktop has let go of the GPU."""
        if not self.pending_off or not self.lock.acquire(blocking=False):
            return
        try:
            if self.pending_off and "nvidia" in self.m.modules() and not self._users():
                log.info("desktop released the GPU; finishing switch-off")
                try:
                    self._unload()
                except SwitchError:
                    pass
            elif "nvidia" not in self.m.modules():
                self.pending_off = False
        finally:
            self.lock.release()


# ---- socket ---------------------------------------------------------------

class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        sw = self.server.switcher
        try:
            req = json.loads(self.rfile.readline(1 << 16).strip() or b"{}")
            if not isinstance(req, dict):
                raise SwitchError("request must be a JSON object")
            cmd = req.get("cmd", "status")
            if cmd == "on":
                sw.on(hdmi=bool(req.get("hdmi")))
            elif cmd == "off":
                sw.off()
            elif cmd != "status":
                raise SwitchError(f"unknown command: {cmd!r}")
            reply = {"ok": True, "status": sw.status(users=bool(req.get("users")))}
        except SwitchError as e:
            reply = {"ok": False, "error": str(e), "status": sw.status()}
        except (ValueError, UnicodeDecodeError):
            reply = {"ok": False, "error": "invalid JSON"}
        except Exception:
            log.exception("request failed")
            reply = {"ok": False, "error": "internal error, see: journalctl -u gpu-switch"}
        try:
            self.wfile.write(json.dumps(reply).encode() + b"\n")
        except OSError:
            pass


class Server(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True


def serve(switcher, path):
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass
    server = Server(path, Handler)
    server.switcher = switcher
    for name in ("sudo", "wheel", "admin"):
        try:
            gid = grp.getgrnam(name).gr_gid
        except KeyError:
            continue
        try:
            os.chown(path, 0, gid)
        except PermissionError:  # not root: development (tools/fake_daemon.py)
            break
        os.chmod(path, 0o660)
        break
    else:
        log.warning("no admin group found; socket is root-only")
        os.chmod(path, 0o600)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def run(switcher, path):
    server = serve(switcher, path)
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    while not stop.wait(PENDING_CHECK_SECS):
        switcher.tick()
    server.shutdown()
    try:
        os.unlink(path)
    except OSError:
        pass
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(prog="gpu-switchd", description=__doc__.split("\n\n")[0])
    p.add_argument("--version", action="version", version=__version__)
    p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s", stream=sys.stdout)
    if os.geteuid() != 0:
        print("gpu-switchd must run as root (it's started by systemd: gpu-switch.service)")
        return 1
    sw = Switcher(Machine())
    log.info("gpu-switchd %s started: GPU %s, driver %s, state %s",
             __version__, sw.m.address() or "not found", sw.driver() or "not installed", sw.state())
    return run(sw, SOCKET_PATH)


if __name__ == "__main__":
    sys.exit(main())
