"""Test GPU Switch on the real GPU, as a normal user (no sudo needed).

    python3 tools/real_test.py            # everything, about 5 minutes
    python3 tools/real_test.py cycles     # just one group

Uses the installed service through its socket. Every scenario ends with the
GPU switched off. Watches the kernel log for NVIDIA errors (Xid, GSP timeouts)
throughout, and fails if any appear.
"""

import ctypes
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from gpuswitch.gpu import Machine  # noqa: E402

SOCKET = os.environ.get("GPU_SWITCH_SOCKET", "/run/gpu-switch.sock")
GPU = Machine(run=lambda *a, **k: None).gpu
HIDDEN = {"VK_LOADER_DRIVERS_DISABLE": "*nvidia*"}           # what apps get at login
DISCRETE = {"VK_LOADER_DRIVERS_DISABLE": "*nvidia*",           # "Launch using Discrete
            "VK_LOADER_DRIVERS_SELECT": "*nvidia*",            #  Graphics Card"
            "__NV_PRIME_RENDER_OFFLOAD": "1", "__GLX_VENDOR_LIBRARY_NAME": "nvidia"}

results = []


def request(req, timeout=120):
    with socket.socket(socket.AF_UNIX) as s:
        s.settimeout(timeout)
        s.connect(SOCKET)
        s.sendall(json.dumps(req).encode() + b"\n")
        return json.loads(s.makefile().readline())


def power():
    with open(f"{GPU}/power_state") as f:
        return f.read().strip()


def check(name, ok, detail=""):
    results.append((name, ok))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{'  (' + detail + ')' if detail else ''}", flush=True)
    return ok


def kernel_errors(since):
    out = subprocess.run(["journalctl", "-k", "--since", since, "--no-pager", "-o", "cat"],
                         capture_output=True, text=True).stdout
    bad = ("Xid", "GFW_BOOT", "GSP Timeout", "marked for reset", "BUG:", "Oops", "general protection")
    return [line for line in out.splitlines() if any(b in line for b in bad)]


def ensure_off():
    for _ in range(30):
        r = request({"cmd": "off"})
        if r["status"]["state"] == "off":
            return True
        time.sleep(1)
    return False


def wait_power(state, secs=15):
    for _ in range(secs * 4):
        if power() == state:
            return True
        time.sleep(0.25)
    return False


def spawn(code, env=None, *args):
    """Start a helper Python process; it prints READY when it holds what it should."""
    p = subprocess.Popen([sys.executable, "-c", code, *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, env={**os.environ, **(env or {})})
    line = p.stdout.readline().strip()
    return p, line


# ---- helper programs --------------------------------------------------------

CUDA_PRELUDE = r'''
import ctypes, sys, time
cuda = ctypes.CDLL("libcuda.so.1")
def ok(r, what):
    if r != 0:
        print(f"ERR {what} {r}", flush=True); sys.exit(1)
ok(cuda.cuInit(0), "cuInit")
dev = ctypes.c_int(); ok(cuda.cuDeviceGet(ctypes.byref(dev), 0), "cuDeviceGet")
ctx = ctypes.c_void_p(); ok(cuda.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev), "cuCtxCreate")
'''

# A training-like load: every SM busy with fused multiply-adds, plus memory
# traffic. Prints completed kernel launches per second.
BURN = CUDA_PRELUDE + r'''
PTX = b"""
.version 7.4
.target sm_86
.address_size 64
.visible .entry burn(.param .u64 out, .param .u32 iters)
{
  .reg .f32 %f<10>; .reg .u32 %r<8>; .reg .u64 %rd<5>; .reg .pred %p;
  ld.param.u64 %rd1, [out];
  ld.param.u32 %r1, [iters];
  mov.u32 %r2, %tid.x; mov.u32 %r3, %ctaid.x; mov.u32 %r4, %ntid.x;
  mad.lo.u32 %r5, %r3, %r4, %r2;
  cvt.rn.f32.u32 %f1, %r5;
  mov.f32 %f2, 0f3F800001; mov.f32 %f3, 0f3F7FFFFE;
  mov.f32 %f4, %f1; mov.f32 %f5, %f2; mov.f32 %f6, %f3; mov.f32 %f7, %f1; mov.f32 %f8, %f2;
  mov.u32 %r6, 0;
LOOP:
  fma.rn.f32 %f4, %f4, %f2, %f3;
  fma.rn.f32 %f5, %f5, %f3, %f2;
  fma.rn.f32 %f6, %f6, %f2, %f3;
  fma.rn.f32 %f7, %f7, %f3, %f2;
  fma.rn.f32 %f8, %f8, %f2, %f3;
  add.u32 %r6, %r6, 1;
  setp.lt.u32 %p, %r6, %r1;
  @%p bra LOOP;
  add.f32 %f4, %f4, %f5; add.f32 %f4, %f4, %f6; add.f32 %f4, %f4, %f7; add.f32 %f4, %f4, %f8;
  cvta.to.global.u64 %rd2, %rd1;
  mul.wide.u32 %rd3, %r5, 4;
  add.u64 %rd4, %rd2, %rd3;
  st.global.f32 [%rd4], %f4;
  ret;
}
\0"""
mod = ctypes.c_void_p(); ok(cuda.cuModuleLoadData(ctypes.byref(mod), PTX), "cuModuleLoadData")
fn = ctypes.c_void_p(); ok(cuda.cuModuleGetFunction(ctypes.byref(fn), mod, b"burn"), "cuModuleGetFunction")
blocks, threads = 240, 256
out = ctypes.c_uint64(); ok(cuda.cuMemAlloc_v2(ctypes.byref(out), ctypes.c_size_t(blocks * threads * 4)), "alloc")
big = ctypes.c_uint64(); ok(cuda.cuMemAlloc_v2(ctypes.byref(big), ctypes.c_size_t(2 << 30)), "alloc 2 GB")
iters = ctypes.c_uint32(200000)
params = (ctypes.c_void_p * 2)(ctypes.cast(ctypes.byref(out), ctypes.c_void_p), ctypes.cast(ctypes.byref(iters), ctypes.c_void_p))
duration = float(sys.argv[1])
print("READY", flush=True)
end = time.time() + duration
while time.time() < end:
    t = time.time(); n = 0
    while time.time() - t < 1.0:
        ok(cuda.cuLaunchKernel(fn, blocks, 1, 1, threads, 1, 1, 0, None, params, None), "launch")
        ok(cuda.cuMemsetD8_v2(big, n & 255, ctypes.c_size_t(2 << 30)), "memset")
        ok(cuda.cuCtxSynchronize(), "sync")
        n += 1
    print(f"RATE {time.time():.1f} {n / (time.time() - t):.2f}", flush=True)
print("DONE", flush=True)
'''

# A notebook kernel that touched CUDA and is now idle.
IDLE_CUDA = CUDA_PRELUDE + r'''
print("READY", flush=True)
sys.stdin.readline()
'''

VULKAN = r'''
import ctypes, os, sys
vk = ctypes.CDLL("libvulkan.so.1")
class AppInfo(ctypes.Structure):
    _fields_ = [("sType", ctypes.c_int), ("pNext", ctypes.c_void_p), ("pApplicationName", ctypes.c_char_p),
                ("applicationVersion", ctypes.c_uint32), ("pEngineName", ctypes.c_char_p),
                ("engineVersion", ctypes.c_uint32), ("apiVersion", ctypes.c_uint32)]
class CreateInfo(ctypes.Structure):
    _fields_ = [("sType", ctypes.c_int), ("pNext", ctypes.c_void_p), ("flags", ctypes.c_uint32),
                ("pApplicationInfo", ctypes.POINTER(AppInfo)), ("enabledLayerCount", ctypes.c_uint32),
                ("ppEnabledLayerNames", ctypes.c_void_p), ("enabledExtensionCount", ctypes.c_uint32),
                ("ppEnabledExtensionNames", ctypes.c_void_p)]
app = AppInfo(0, None, b"t", 1, None, 0, (1 << 22) | (1 << 12))
inst = ctypes.c_void_p()
vk.vkCreateInstance(ctypes.byref(CreateInfo(1, None, 0, ctypes.pointer(app), 0, None, 0, None)), None, ctypes.byref(inst))
n = ctypes.c_uint32(); vk.vkEnumeratePhysicalDevices(inst, ctypes.byref(n), None)
devs = (ctypes.c_void_p * n.value)(); vk.vkEnumeratePhysicalDevices(inst, ctypes.byref(n), devs)
names = []
for d in devs:
    props = ctypes.create_string_buffer(4096); vk.vkGetPhysicalDeviceProperties(ctypes.c_void_p(d), props)
    names.append(props.raw[20:276].split(b"\0")[0].decode())
print("READY " + " | ".join(names), flush=True)
sys.stdin.readline()
'''

GTK_APP = r'''
import gi, sys
gi.require_version("Gtk", "4.0")
from gi.repository import Gtk, GLib
app = Gtk.Application(application_id=f"local.gpuswitch.test{sys.argv[1]}", flags=0)
def act(a):
    w = Gtk.Window(application=a); w.realize()
    print("READY " + type(w.get_renderer()).__name__, flush=True)
    a.hold()
    GLib.io_add_watch(GLib.IOChannel.unix_new(0), GLib.PRIORITY_DEFAULT, GLib.IOCondition.IN | GLib.IOCondition.HUP, lambda *x: a.quit())
app.connect("activate", act); app.run([sys.argv[0]])
'''

NVML_BLIPS = r'''
import ctypes, sys, time
lib = ctypes.CDLL("libnvidia-ml.so.1")
print("READY", flush=True)
end = time.time() + float(sys.argv[1])
while time.time() < end:
    if lib.nvmlInit_v2() == 0:
        lib.nvmlShutdown()
    time.sleep(float(sys.argv[2]))
'''


def stop(p):
    try:
        p.stdin and p.stdin.close()
    except OSError:
        pass
    p.terminate()
    try:
        p.wait(10)
    except subprocess.TimeoutExpired:
        p.kill()


# ---- scenarios --------------------------------------------------------------

def t_cycles(n=10):
    print("\n== Repeated switching:", n, "on/off cycles")
    on_t, off_t, fails = [], [], []
    for i in range(n):
        t = time.time(); r = request({"cmd": "on"}); on_t.append(time.time() - t)
        if not (r["ok"] and r["status"]["state"] == "on" and power() == "D0"):
            fails.append(f"on #{i}: {r}")
        t = time.time(); r = request({"cmd": "off"}); off_t.append(time.time() - t)
        if not (r["ok"] and r["status"]["state"] == "off" and wait_power("D3cold", 5)):
            fails.append(f"off #{i}: {r} power {power()}")
    check(f"{n} cycles, power cut every time", not fails, "; ".join(fails[:2]) or
          f"on {min(on_t):.1f}-{max(on_t):.1f} s, off {min(off_t):.1f}-{max(off_t):.1f} s")


def t_training(secs=150):
    print(f"\n== Training-like load for {secs} s, poking the switch meanwhile")
    request({"cmd": "on"})
    p = subprocess.Popen([sys.executable, "-c", BURN, str(secs)], stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)
    first = p.stdout.readline().strip()
    if not check("load started", first == "READY", first):
        stop(p); ensure_off(); return
    rates, events = [], []
    reader = threading.Thread(target=lambda: [rates.append(tuple(map(float, l.split()[1:])))
                                              for l in p.stdout if l.startswith("RATE")])
    reader.start()
    time.sleep(20)
    temps = []
    for i in range(3):
        t = time.time(); r = request({"cmd": "off"}); events.append(t)
        check(f"switch-off refused while training (try {i + 1})",
              not r["ok"] and "python3" in r.get("error", "") and r["status"]["state"] == "on",
              r.get("error", ""))
        time.sleep(10)
    t = time.time()
    for _ in range(200):
        request({"cmd": "status", "users": True})
    events.append(t)
    check("200 status checks with process scan during training", True, f"{time.time() - t:.1f} s")
    r = request({"cmd": "on"}); events.append(time.time())
    check("switch-on while already on changes nothing", r["ok"] and r["status"]["state"] == "on")
    for _ in range(6):
        q = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,temperature.gpu,power.draw,clocks.sm",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
        fan = subprocess.run(["g15-fan", "status"], capture_output=True, text=True).stdout
        temps.append(q + " | " + " ".join(l.strip() for l in fan.splitlines() if l.startswith(("temps", "fans"))))
        time.sleep(10)
    p.wait()
    reader.join()
    ok = p.returncode == 0
    check("training finished without errors", ok, f"exit {p.returncode}")
    if rates:
        base = sorted(r for _, r in rates)[len(rates) // 2]
        near = [r for ts, r in rates if any(0 <= ts - e <= 2.5 for e in events)]
        worst = min(near) if near else base
        check("throughput unaffected by the switch (within 10 %)", worst >= 0.9 * base,
              f"median {base:.2f} launches/s, worst around switch requests {worst:.2f}")
    for line in temps:
        print("     util %, GPU °C, W, MHz |", line)
    t = time.time(); r = request({"cmd": "off"})
    check("switch-off once training ended", r["ok"] and r["status"]["state"] == "off" and wait_power("D3cold"),
          f"{time.time() - t:.1f} s")


def t_notebook():
    print("\n== Idle CUDA context (a notebook kernel that used the GPU)")
    request({"cmd": "on"})
    p, line = spawn(IDLE_CUDA)
    check("notebook-style process holds the GPU", line == "READY", line)
    r = request({"cmd": "off"})
    check("switch-off refused and names it", not r["ok"] and "python3" in r.get("error", ""), r.get("error", ""))
    r = request({"cmd": "status", "users": True})
    check("menu lists it as a user", "python3" in r["status"].get("users", []), str(r["status"].get("users")))
    p.kill(); p.wait()
    time.sleep(0.5)
    r = request({"cmd": "off"})
    check("switch-off after the kernel is stopped", r["ok"] and wait_power("D3cold"))


def t_apps():
    print("\n== Ordinary apps opened while the GPU is on")
    request({"cmd": "on"})
    procs = []
    for name, code, env, args in (("GTK 4 app", GTK_APP, HIDDEN, ["1"]),
                                  ("Vulkan program (browser-style)", VULKAN, HIDDEN, [])):
        p = subprocess.Popen([sys.executable, "-c", code, *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL, text=True, env={**os.environ, **env})
        line = p.stdout.readline().strip()
        procs.append(p)
        check(f"{name} running: {line}", line.startswith("READY") and "NVIDIA" not in line)
    r = request({"cmd": "off"})
    check("switch-off works with those apps still open", r["ok"] and r["status"]["state"] == "off" and wait_power("D3cold"),
          r.get("error", ""))
    for p in procs:
        stop(p)
    print("   (apps opened before the Vulkan setting applies would hold it:)")
    request({"cmd": "on"})
    p = subprocess.Popen([sys.executable, "-c", GTK_APP, "2"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, text=True, env={k: v for k, v in os.environ.items()
                                                                    if not k.startswith("VK_LOADER")})
    p.stdout.readline()
    r = request({"cmd": "off"})
    check("without the setting, switch-off is refused safely", not r["ok"] and r["status"]["state"] == "on",
          r.get("error", ""))
    stop(p)
    time.sleep(0.5)
    check("and works once that app is closed", ensure_off())


def t_game():
    print("\n== Game launched on the NVIDIA GPU")
    r = request({"cmd": "status"})
    p = subprocess.Popen([sys.executable, "-c", VULKAN], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, text=True, env={**os.environ, **DISCRETE})
    line = p.stdout.readline().strip()
    check("with the GPU off, a game falls back without crashing", line.startswith("READY") and "NVIDIA" not in line, line)
    stop(p)
    request({"cmd": "on"})
    p = subprocess.Popen([sys.executable, "-c", VULKAN], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, text=True, env={**os.environ, **DISCRETE})
    line = p.stdout.readline().strip()
    check("with the GPU on, the game gets the RTX 3060", "NVIDIA" in line, line)
    r = request({"cmd": "off"})
    check("switch-off refused while the game runs", not r["ok"] and r["status"]["state"] == "on", r.get("error", ""))
    # Game exits right after the click, like a Proton game shutting down.
    threading.Timer(0.5, stop, [p]).start()
    time.sleep(0.1)
    r = request({"cmd": "off"})
    check("switch-off while the game is still closing", r["status"]["state"] in ("off", "on"),
          "switched off" if r["ok"] else "refused: " + r.get("error", ""))
    time.sleep(1)
    check("GPU off after the game closed", ensure_off() and wait_power("D3cold"))


def t_monitor_blips():
    print("\n== Monitoring tools that check the GPU briefly (like the fan app)")
    request({"cmd": "on"})
    p = subprocess.Popen([sys.executable, "-c", NVML_BLIPS, "20", "0.05"], stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, text=True)
    p.stdout.readline()
    tries, refused = 0, 0
    while True:
        tries += 1
        r = request({"cmd": "off"})
        if r["ok"] and r["status"]["state"] == "off":
            break
        refused += 1
        if tries >= 10:
            break
        time.sleep(0.3)
    check("switch-off gets through 20 checks/s (much more than the fan app's 1 per 2 s)",
          r["ok"] and r["status"]["state"] == "off", f"{refused} refusals in {tries} tries")
    p.kill(); p.wait()
    ensure_off()


def t_concurrency():
    print("\n== Several requests at once")
    ensure_off()
    replies = []
    threads = [threading.Thread(target=lambda: replies.append(request({"cmd": "on"}))) for _ in range(5)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    oks = sum(r["ok"] for r in replies)
    busy = sum("Already switching" in r.get("error", "") for r in replies)
    final = request({"cmd": "status"})["status"]
    check("5 simultaneous switch-ons: GPU ends up on, others told to wait",
          final["state"] == "on" and oks + busy == 5 and oks >= 1, f"{oks} ok, {busy} 'already switching'")
    replies.clear()
    threads = [threading.Thread(target=lambda c=c: replies.append(request({"cmd": c})))
               for c in ("off", "on", "off", "status", "on", "off")]
    for t in threads:
        t.start(); time.sleep(0.05)
    [t.join() for t in threads]
    st = request({"cmd": "status"})["status"]
    check("mixed on/off/status burst leaves a consistent state", st["state"] in ("on", "off") and
          (st["state"] == "on") == (power() == "D0"), f"state {st['state']}, power {power()}")
    check("ends off", ensure_off() and wait_power("D3cold"))


def t_cuda_while_off():
    print("\n== Programs started while the GPU is off")
    ensure_off()
    p = subprocess.run([sys.executable, "-c", CUDA_PRELUDE + "print('READY')"], capture_output=True, text=True)
    check("CUDA reports 'no device' instead of crashing", "ERR cuInit" in p.stdout, p.stdout.strip())
    check("the GPU is powered off again within 5 s (CUDA wakes it briefly to look)", wait_power("D3cold", 5))


GROUPS = {"cycles": t_cycles, "training": t_training, "notebook": t_notebook, "apps": t_apps,
          "game": t_game, "monitor": t_monitor_blips, "concurrency": t_concurrency, "off": t_cuda_while_off}


def main():
    names = sys.argv[1:] or list(GROUPS)
    since = time.strftime("%Y-%m-%d %H:%M:%S")
    st = request({"cmd": "status", "users": True})["status"]
    print(f"gpu-switch {st['version']}, driver {st['driver']}, GPU {st['state']}")
    if st["state"] != "off":
        print("Switch the GPU off first (and close what uses it)."); return 1
    try:
        for n in names:
            GROUPS[n]()
    finally:
        ensure_off()
    errors = kernel_errors(since)
    check("no NVIDIA errors in the kernel log", not errors, "; ".join(errors[:3]))
    check("GPU powered off at the end", power() == "D3cold")
    failed = [n for n, ok in results if not ok]
    print(f"\n{len(results) - len(failed)}/{len(results)} passed" + (": failed " + ", ".join(failed) if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
