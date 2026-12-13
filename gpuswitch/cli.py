"""gpu-switch: switch the NVIDIA GPU on and off from a terminal."""

import argparse
import json
import os
import socket
import sys

from . import SOCKET_PATH, __version__

STATES = {
    "off": "off (power cut)",
    "on": "on",
    "switching-on": "switching on…",
    "switching-off": "switching off…",
    "pending-off": "switching off after you log out",
    "stuck": "not responding (restart the computer)",
    "absent": "no NVIDIA GPU found",
}


def request(req, path=None, timeout=90):
    path = path or os.environ.get("GPU_SWITCH_SOCKET", SOCKET_PATH)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(timeout)
        s.connect(path)
        s.sendall(json.dumps(req).encode() + b"\n")
        buf = b""
        while not buf.endswith(b"\n"):
            chunk = s.recv(65536)
            if not chunk:
                break
            buf += chunk
    return json.loads(buf)


def show(status):
    state = STATES.get(status["state"], status["state"])
    if status["state"] == "on" and status.get("hdmi"):
        state = "on, with HDMI"
    print(f"GPU      {state}")
    print(f"power    {status.get('power') or '?'}")
    print(f"driver   {status.get('driver') or 'not installed for this kernel'}")
    if status.get("users"):
        print(f"in use   {', '.join(status['users'])}")
    if status.get("message"):
        print(status["message"])


def main(argv=None):
    p = argparse.ArgumentParser(prog="gpu-switch", description="Switch the NVIDIA GPU on and off.")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd")
    sub.add_parser("status", help="show whether the GPU is on and what uses it")
    on = sub.add_parser("on", help="switch the GPU on")
    on.add_argument("--hdmi", action="store_true",
                    help="also let the desktop use it for the HDMI port (switching off then needs a log-out)")
    sub.add_parser("off", help="switch the GPU off and cut its power")
    args = p.parse_args(argv)
    cmd = args.cmd or "status"

    req = {"cmd": cmd, "users": True}
    if cmd == "on":
        req["hdmi"] = args.hdmi
    try:
        reply = request(req)
    except FileNotFoundError:
        print("The GPU Switch service isn't running. Start it with: sudo systemctl start gpu-switch")
        return 1
    except PermissionError:
        print("Permission denied: your account needs to be in the sudo group.")
        return 1
    except (OSError, ValueError) as e:
        print(f"Couldn't reach the GPU Switch service: {e}")
        return 1
    if not reply.get("ok"):
        print(reply.get("error", "failed"))
        if reply.get("status"):
            print()
            show(reply["status"])
        return 1
    show(reply["status"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
