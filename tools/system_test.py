"""The tests that need root or you at the laptop: suspend, the charger, a
service restart. Run from your own account:

    sudo python3 tools/system_test.py

About 4 minutes. The laptop suspends twice, for about 40 s each, and wakes by
itself (RTC alarm). Midway it asks you to unplug and replug the charger.
Leaves the GPU off. Run tools/real_test.py first; this assumes that passed.
"""

import glob
import os
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import real_test as rt  # noqa: E402

USER = os.environ.get("SUDO_USER")
def _supply(kind):
    for d in sorted(glob.glob("/sys/class/power_supply/*")):
        try:
            with open(f"{d}/type") as f:
                if f.read().strip() == kind:
                    return d
        except OSError:
            pass
    return ""


AC = _supply("Mains") + "/online"
BAT = _supply("Battery")

# Keeps 1 GB of "model weights" on the GPU, checks they survive, and keeps
# computing. Commands on stdin: "check" -> prints OK/BAD, "quit".
HOLD_MEMORY = rt.CUDA_PRELUDE + r'''
SIZE = 1 << 30
buf = ctypes.c_uint64(); ok(cuda.cuMemAlloc_v2(ctypes.byref(buf), ctypes.c_size_t(SIZE)), "alloc")
ok(cuda.cuMemsetD32_v2(buf, 0x5EED1234, ctypes.c_size_t(SIZE // 4)), "fill")
ok(cuda.cuCtxSynchronize(), "sync")
print("READY", flush=True)
host = (ctypes.c_uint32 * 4096)()
for line in sys.stdin:
    if line.strip() == "quit":
        break
    good = True
    for off in (0, SIZE // 2, SIZE - 4096 * 4):
        r = cuda.cuMemcpyDtoH_v2(host, ctypes.c_uint64(buf.value + off), ctypes.c_size_t(4096 * 4))
        good &= r == 0 and all(v == 0x5EED1234 for v in host)
    scratch = ctypes.c_uint64()
    good &= cuda.cuMemAlloc_v2(ctypes.byref(scratch), ctypes.c_size_t(64 << 20)) == 0
    good &= cuda.cuMemsetD8_v2(scratch, 1, ctypes.c_size_t(64 << 20)) == 0
    good &= cuda.cuCtxSynchronize() == 0
    cuda.cuMemFree_v2(scratch)
    print("OK" if good else "BAD", flush=True)
'''


def as_user(args, **kw):
    return subprocess.Popen(["sudo", "-u", USER, "--preserve-env=PATH", *args], **kw)


def hold_memory():
    p = as_user([sys.executable, "-c", HOLD_MEMORY], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True)
    return p, p.stdout.readline().strip()


def ask(p):
    p.stdin.write("check\n"); p.stdin.flush()
    return p.stdout.readline().strip()


def suspend(secs=40):
    with open("/sys/class/rtc/rtc0/wakealarm", "w") as f:
        f.write("0")
    with open("/sys/class/rtc/rtc0/wakealarm", "w") as f:
        f.write(f"+{secs}")
    print(f"     suspending for {secs} s (it wakes by itself)...", flush=True)
    before = time.time()
    subprocess.run(["systemctl", "suspend"])
    # systemctl returns at once; wait for the resume
    while time.time() - before < secs + 120:
        time.sleep(2)
        out = subprocess.run(["journalctl", "--since", f"@{int(before)}", "-o", "cat", "--no-pager",
                              "-u", "systemd-suspend.service"], capture_output=True, text=True).stdout
        if "Finished" in out or "Deactivated successfully" in out:
            break
    time.sleep(5)
    slept = subprocess.run(["journalctl", "--since", f"@{int(before)}", "-k", "-o", "cat", "--no-pager"],
                           capture_output=True, text=True).stdout
    return "PM: suspend exit" in slept or "suspend exit" in slept


def battery_watts(secs=15):
    vals = []
    for _ in range(secs):
        with open(f"{BAT}/current_now") as f:
            cur = int(f.read())
        with open(f"{BAT}/voltage_now") as f:
            volt = int(f.read())
        vals.append(abs(cur) * volt / 1e12)
        time.sleep(1)
    return sum(vals) / len(vals)


def t_restart():
    print("\n== Service restarted while the GPU is on")
    rt.request({"cmd": "on"})
    p, line = hold_memory()
    rt.check("1 GB of data on the GPU", line == "READY", line)
    subprocess.run(["systemctl", "restart", "gpu-switch"])
    time.sleep(2)
    st = rt.request({"cmd": "status", "users": True})["status"]
    rt.check("service comes back knowing the GPU is on and in use", st["state"] == "on" and st.get("users"),
             f"{st['state']}, users {st.get('users')}")
    rt.check("program unaffected by the restart", ask(p) == "OK")
    p.stdin.write("quit\n"); p.stdin.flush(); p.wait(10)
    rt.check("switch-off after restart", rt.ensure_off() and rt.wait_power("D3cold"))


def t_suspend_on():
    print("\n== Suspend and resume with the GPU on and training data on it")
    rt.request({"cmd": "on"})
    p, line = hold_memory()
    rt.check("1 GB of data on the GPU", line == "READY", line)
    rt.check("laptop suspended and woke up", suspend())
    rt.check("GPU still on after resume", rt.request({"cmd": "status"})["status"]["state"] == "on"
             and rt.power() == "D0", rt.power())
    rt.check("data on the GPU intact and CUDA still works", ask(p) == "OK")
    p.stdin.write("quit\n"); p.stdin.flush(); p.wait(10)
    rt.check("switch-off after resume", rt.ensure_off() and rt.wait_power("D3cold"))


def t_suspend_off():
    print("\n== Suspend and resume with the GPU off")
    rt.ensure_off()
    rt.check("laptop suspended and woke up", suspend())
    rt.check("GPU still powered off", rt.wait_power("D3cold", 10), rt.power())
    t = time.time()
    r = rt.request({"cmd": "on"})
    rt.check("switch-on after resume", r["ok"] and rt.power() == "D0", f"{time.time() - t:.1f} s")
    rt.check("and off again", rt.ensure_off() and rt.wait_power("D3cold"))


def t_charger():
    print("\n== Charger unplugged and replugged while training")
    if not os.path.exists(AC):
        print("     no AC adapter info; skipped"); return
    if open(AC).read().strip() != "1":
        input("     Plug the charger in, then press Enter ")
    rt.request({"cmd": "on"})
    burn = as_user([sys.executable, "-c", rt.BURN, "90"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    rates = []
    threading.Thread(target=lambda: [rates.append(float(l.split()[2])) for l in burn.stdout
                                     if l.startswith("RATE")], daemon=True).start()
    time.sleep(10)
    input("     UNPLUG the charger now, then press Enter ")
    time.sleep(15)
    on_battery = open(AC).read().strip() == "0"
    input("     PLUG it back in, then press Enter ")
    time.sleep(10)
    burn.wait()
    rt.check("charger unplug noticed", on_battery)
    rt.check("training survived unplug and replug", burn.returncode == 0 and len(rates) > 60,
             f"exit {burn.returncode}, {len(rates)} s of results, slowest {min(rates or [0]):.1f}/s, "
             f"fastest {max(rates or [0]):.1f}/s (slower on battery is normal)")
    rt.check("GPU still on and healthy", rt.request({"cmd": "status"})["status"]["state"] == "on")
    print("     Unplug once more to measure battery draw (or just press Enter to skip)")
    input("     ")
    if open(AC).read().strip() == "0":
        on = battery_watts()
        rt.request({"cmd": "off"}); rt.wait_power("D3cold")
        time.sleep(5)
        off = battery_watts()
        print(f"     battery draw, GPU on and idle: {on:.1f} W; GPU off: {off:.1f} W")
        input("     Plug the charger back in, then press Enter ")
    rt.check("switch-off", rt.ensure_off() and rt.wait_power("D3cold"))


def main():
    if os.geteuid() != 0 or not USER or USER == "root":
        print("Run from your own account with sudo: sudo python3 tools/system_test.py"); return 1
    since = time.strftime("%Y-%m-%d %H:%M:%S")
    st = rt.request({"cmd": "status"})["status"]
    print(f"gpu-switch {st['version']}, GPU {st['state']}")
    if st["state"] != "off":
        print("Switch the GPU off first."); return 1
    try:
        for t in (t_restart, t_suspend_off, t_suspend_on, t_charger):
            t()
    except KeyboardInterrupt:
        print("\n(stopped)")
    finally:
        rt.ensure_off()
    errors = rt.kernel_errors(since)
    rt.check("no NVIDIA errors in the kernel log", not errors, "; ".join(errors[:3]))
    rt.check("GPU powered off at the end", rt.power() == "D3cold")
    failed = [n for n, ok in rt.results if not ok]
    print(f"\n{len(rt.results) - len(failed)}/{len(rt.results)} passed"
          + (": failed " + ", ".join(failed) if failed else ""))
    with open("/tmp/gpu-switch-system-test.log", "w") as f:
        f.write("\n".join(f"{'PASS' if ok else 'FAIL'} {n}" for n, ok in rt.results) + "\n")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
