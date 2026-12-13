#!/bin/bash
# Test switching the NVIDIA GPU on and off without logging out or rebooting.
#
#   sudo tools/hardware_test.sh
#
# Everything it changes is temporary (driver loaded for a moment, a udev rule
# in /run that disappears on reboot). On exit, even after an error or Ctrl+C,
# it unloads the driver and removes the rule. Log: /tmp/g15-gpu-test.log
set -uo pipefail

LOG=/tmp/g15-gpu-test.log
GPU=/sys/bus/pci/devices/0000:01:00.0
RULE=/run/udev/rules.d/61-g15-gpu-test.rules
CONF=$(mktemp -d)
USER_NAME=${SUDO_USER:-}
MODULES_UNLOAD=(nvidia_drm nvidia_modeset nvidia_uvm nvidia)

[ "$(id -u)" -eq 0 ] || { echo "Run with sudo: sudo $0"; exit 1; }
[ -n "$USER_NAME" ] && [ "$USER_NAME" != root ] || { echo "Run it with sudo from your own account (not as root)."; exit 1; }
exec > >(tee "$LOG") 2>&1

say() { printf '\n== %s\n' "$*"; }
state() { echo "   GPU power state: $(cat $GPU/power_state)  (runtime: $(cat $GPU/power/runtime_status))"; }
# Only the driver itself: nvidia_wmi_ec_backlight (screen brightness) is unrelated and always loaded.
loaded() { lsmod | awk '$1 ~ /^nvidia(_uvm|_modeset|_drm)?$/ {print $1}' | tr '\n' ' '; }
is_loaded() { [[ " $(loaded) " == *" $1 "* ]]; }

cleanup() {
    say "Cleanup"
    systemctl stop nvidia-persistenced nvidia-powerd 2>/dev/null
    for m in "${MODULES_UNLOAD[@]}"; do
        is_loaded "$m" && rmmod "$m" 2>/dev/null
    done
    rm -f "$RULE" && udevadm control --reload
    rm -rf "$CONF"
    if [ -n "$(loaded)" ]; then
        echo "   Still loaded: $(loaded). Something is holding the GPU; log out or reboot to clear it."
    else
        echo "   Driver unloaded, temporary rule removed."
    fi
    sleep 3; state
    echo; echo "Log saved to $LOG"
}
trap cleanup EXIT

# Our own modprobe config: prime-select's "alias nvidia off" lives in the normal
# config folders, which -C replaces. The driver's own runtime power-off is turned
# off: on this laptop waking from it crashed the GPU (GFW_BOOT failure, Xid 119/154).
# Power is cut by unloading the driver instead. No fbdev console on the NVIDIA GPU
# (that would pin the driver).
cat > "$CONF/nvidia.conf" <<'EOF'
options nvidia NVreg_DynamicPowerManagement=0x00
options nvidia_drm modeset=1 fbdev=0
EOF
load() { modprobe -C "$CONF" "$@"; }

unload_all() {
    systemctl stop nvidia-persistenced nvidia-powerd 2>/dev/null
    for m in "${MODULES_UNLOAD[@]}"; do
        if is_loaded "$m" && ! rmmod "$m"; then
            echo "   FAIL: could not unload $m. Holding it:"
            fuser -v /dev/nvidia* /dev/dri/* 2>&1 | sed 's/^/     /'
            return 1
        fi
    done
    if [ -n "$(loaded)" ]; then
        echo "   FAIL: still loaded: $(loaded)"; return 1
    fi
    echo "   PASS: driver unloaded"
}

wait_d3cold() {
    local i
    for i in $(seq 1 20); do
        [ "$(cat $GPU/power_state)" = D3cold ] && { echo "   PASS: GPU powered off (D3cold) after ${i} s"; return 0; }
        sleep 1
    done
    echo "   FAIL: GPU did not power off within 20 s"; state; return 1
}

cuda_check() {
    sudo -u "$USER_NAME" python3 - <<'EOF'
import ctypes, time
t = time.time()
cuda = ctypes.CDLL("libcuda.so.1")
def ok(r, what):
    if r != 0:
        raise SystemExit(f"   FAIL: {what} returned CUDA error {r}")
ok(cuda.cuInit(0), "cuInit")
n = ctypes.c_int(); ok(cuda.cuDeviceGetCount(ctypes.byref(n)), "cuDeviceGetCount")
dev = ctypes.c_int(); ok(cuda.cuDeviceGet(ctypes.byref(dev), 0), "cuDeviceGet")
name = ctypes.create_string_buffer(100); cuda.cuDeviceGetName(name, 100, dev)
ctx = ctypes.c_void_p(); ok(cuda.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev), "cuCtxCreate")
ptr = ctypes.c_uint64(); size = 512 << 20
ok(cuda.cuMemAlloc_v2(ctypes.byref(ptr), ctypes.c_size_t(size)), "cuMemAlloc 512 MB")
ok(cuda.cuMemsetD8_v2(ptr, 0xAB, ctypes.c_size_t(size)), "cuMemsetD8")
ok(cuda.cuCtxSynchronize(), "cuCtxSynchronize")
cuda.cuMemFree_v2(ptr); cuda.cuCtxDestroy_v2(ctx)
print(f"   PASS: CUDA works as {__import__('getpass').getuser()}: {n.value} GPU, {name.value.decode()}, "
      f"512 MB allocated and written ({time.time() - t:.1f} s)")
EOF
}

vulkan_check() {
    sudo -u "$USER_NAME" python3 - <<'EOF'
import ctypes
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
app = AppInfo(0, None, b"g15-gpu-test", 1, None, 0, (1 << 22) | (1 << 12))
ci = CreateInfo(1, None, 0, ctypes.pointer(app), 0, None, 0, None)
inst = ctypes.c_void_p()
r = vk.vkCreateInstance(ctypes.byref(ci), None, ctypes.byref(inst))
if r != 0:
    raise SystemExit(f"   FAIL: vkCreateInstance returned {r}")
count = ctypes.c_uint32()
vk.vkEnumeratePhysicalDevices(inst, ctypes.byref(count), None)
devs = (ctypes.c_void_p * count.value)()
vk.vkEnumeratePhysicalDevices(inst, ctypes.byref(count), devs)
found = False
for d in devs:
    props = ctypes.create_string_buffer(4096)
    vk.vkGetPhysicalDeviceProperties(ctypes.c_void_p(d), props)
    vendor = int.from_bytes(props.raw[8:12], "little")
    name = props.raw[20:276].split(b"\0")[0].decode()
    print(f"   Vulkan device: {name} (vendor {vendor:#06x})")
    found |= vendor == 0x10DE
vk.vkDestroyInstance(inst, None)
print("   PASS: games can see the NVIDIA GPU through Vulkan" if found else "   FAIL: NVIDIA GPU not visible to Vulkan")
EOF
}

battery_watts() {  # average battery draw over $1 seconds
    local total=0 n=0 cur volt
    for _ in $(seq 1 "$1"); do
        cur=$(cat /sys/class/power_supply/BAT1/current_now); volt=$(cat /sys/class/power_supply/BAT1/voltage_now)
        total=$((total + cur / 1000 * (volt / 1000) / 1000)); n=$((n + 1)); sleep 1
    done
    echo "scale=1; $total / $n / 1000" | bc
}

# ---------------------------------------------------------------------------
say "Before"
uname -r; modinfo -k "$(uname -r)" -F version nvidia 2>/dev/null | sed 's/^/   driver module: /' \
    || { echo "   FAIL: no NVIDIA module for this kernel. Install it first (see the instructions)."; exit 1; }
echo "   loaded now: $(loaded)"; state
[ -z "$(loaded)" ] || { echo "   The driver is already loaded; unload it or reboot first."; exit 1; }
START=$(date '+%Y-%m-%d %H:%M:%S')

say "1. Switch on for compute (training): load nvidia + nvidia_uvm"
t0=$(date +%s.%N)
load nvidia && load nvidia_uvm || { echo "   FAIL: modprobe failed"; exit 1; }
printf '   loaded in %.1f s: %s\n' "$(echo "$(date +%s.%N) - $t0" | bc)" "$(loaded)"
state
cuda_check

say "2. Driver loaded and idle for 15 s: GPU should simply stay on"
sleep 15
state
say "3. Switch off: unload the driver"
unload_all && wait_d3cold

say "4. Switch on for gaming: compute + display driver, with GNOME told to ignore the GPU"
cat > "$RULE" <<'EOF'
SUBSYSTEM=="drm", KERNEL=="card[0-9]*", ATTRS{vendor}=="0x10de", TAG+="mutter-device-ignore"
EOF
udevadm control --reload
load nvidia && load nvidia_uvm && load nvidia_modeset && load nvidia_drm || { echo "   FAIL: modprobe failed"; exit 1; }
sleep 3
echo "   loaded: $(loaded)"; state
for card in /dev/dri/card*; do
    if udevadm info -q path -n "$card" | grep -q "0000:01:00.0"; then
        udevadm info -n "$card" | grep -q "mutter-device-ignore" && echo "   $card tagged for GNOME to ignore"
        holders=$(fuser "$card" 2>/dev/null)
        [ -n "$holders" ] && echo "   WARNING: $card is open by: $(ps -o comm= -p "$(echo $holders | tr ' ' ',')" | tr '\n' ' ')" \
                          || echo "   PASS: GNOME left $card alone"
    fi
done
vulkan_check
cuda_check

say "5. Switch off again: unload everything"
unload_all && wait_d3cold

say "6. Battery check (optional, needs an idle laptop)"
load1=$(cut -d' ' -f1 /proc/loadavg)
if [ -n "$(loaded)" ]; then
    echo "   skipped: the driver is still loaded"
elif [ "$(echo "$load1 > 1.5" | bc)" = 1 ]; then
    echo "   skipped: the CPU is busy (load $load1), so the reading wouldn't mean anything. Run it again when idle."
else
    if [ "$(cat /sys/class/power_supply/ACAD/online)" = 1 ]; then
        read -r -t 120 -p "   Unplug the charger and press Enter within 2 minutes to measure (or just Enter to skip): " _ || true
    fi
    if [ "$(cat /sys/class/power_supply/ACAD/online)" = 0 ]; then
        echo "   Measuring 20 s with the GPU off... (keep the laptop idle)"
        echo "   battery draw, GPU off: $(battery_watts 20) W   (earlier baseline: 14.4 W)"
        echo "   You can plug the charger back in."
    else
        echo "   skipped (on AC)"
    fi
fi

say "GPU errors logged during the test"
errs=$(journalctl -k --since "$START" --no-pager -o cat | grep -E "Xid|GFW_BOOT|GSP Timeout|marked for reset")
[ -n "$errs" ] && echo "$errs" | head -10 | sed 's/^/   /' || echo "   none"
