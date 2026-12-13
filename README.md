# GPU Switch

Turn your laptop's NVIDIA GPU **on and off from GNOME Quick Settings**, the
menu with Wi-Fi and Bluetooth, **without restarting or logging out**.

Keep the GPU fully powered off for long battery life. Switch it on when you
need CUDA for training models, or for a game. Switch it off again when you're
done, and its power is cut.

![The NVIDIA GPU toggle in Quick Settings](docs/quick-settings.png)

## Why

On Ubuntu, `prime-select intel` (power-saving mode) keeps the NVIDIA driver
from loading, and the kernel can then cut the GPU's power. That's great for
battery life, but using the GPU again normally means `prime-select on-demand`
and a restart. Tools like EnvyControl and System76 Power also need a restart.

GPU Switch loads the driver when you ask and unloads it again. The kernel then
cuts the power, as it does at boot.

## What it does

| Toggle | What happens |
|---|---|
| **Off** | Driver unloaded, GPU power cut (D3cold). Same as at boot. |
| **On** | Driver loaded in about a second. CUDA, Vulkan and OpenGL (PRIME offload) can use the GPU. GNOME is told to leave it alone, so it can be switched off again instantly. |
| **On with HDMI** | Same, and GNOME may also use it for screens. Needed on laptops where the HDMI port is wired to the NVIDIA GPU. **Switching off then needs a log-out**, because GNOME holds the GPU while it drives a screen. GPU Switch finishes switching off by itself after you log out. |

- **The GPU starts off at every boot.** Nothing is switched on unless you ask.
- **It won't cut off a running program.** If a training run or a game still
  uses the GPU, switching off is refused and the programs are named. Close
  them and try again.
- **A top-bar icon** shows while the GPU is on, as a reminder that it draws power.
- **Unplugging the charger doesn't switch it off.** You can keep using the GPU
  on battery.

## Measured on a Dell G15 5515 (Ryzen 7 5800H, RTX 3060 Laptop GPU)

| | |
|---|---|
| Switch on (driver load) | 0.6 s |
| Switch off (driver unloaded, power cut) | 2 s |
| CUDA: 512 MB allocated and written right after switching on | passed |
| Vulkan sees the RTX 3060 while on | passed |
| GNOME left the GPU alone (no log-out needed to switch off) | passed |
| Idle battery draw with the GPU off | 7.9 W |

## Requirements

- GNOME Shell 50 (Ubuntu 26.04). Older versions may work but aren't tested.
- An NVIDIA driver **module for your running kernel**. Check with
  `modinfo -F version nvidia`. On Ubuntu, install the
  `linux-modules-nvidia-<version>-open-generic-hwe-<release>` package that
  matches your driver, so future kernels get it too.
- For the GPU to start off at boot: `sudo prime-select intel` and one restart.
  GPU Switch works without it, but then GNOME takes the GPU at boot.
- Your account in the `sudo` group (the service only accepts commands from it).

## Install

```bash
git clone https://github.com/TalhaMaaz/gpu-switch.git
cd gpu-switch
sudo ./install.sh
```

Then **log out and back in once**: GNOME loads new extensions at login. The
**NVIDIA GPU** toggle appears in Quick Settings.

To remove it: `sudo ./uninstall.sh` (switches the GPU off first).

## Use

- **Click the toggle** to switch the GPU on or off.
- **Click the arrow** for the menu: Off, On, On with HDMI, and which programs
  are using the GPU.

From a terminal:

```bash
gpu-switch status      # on or off, power state, programs using it
gpu-switch on          # for CUDA and games
gpu-switch on --hdmi   # also for HDMI screens (switching off needs a log-out)
gpu-switch off
```

### Running a game or app on the NVIDIA GPU

CUDA programs (PyTorch, TensorFlow…) find it on their own once it's on. Most
Vulkan games pick it too. For OpenGL programs, and to be sure, start them with:

```bash
__NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia program
```

In Steam, set the game's launch options to
`__NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia %command%`.

## How it works

- **gpu-switchd** (root, systemd service `gpu-switch`) does the switching and
  listens on `/run/gpu-switch.sock` for your account.
  - **On:** writes a udev rule in `/run` tagging the NVIDIA screen device
    `mutter-device-ignore`, then loads `nvidia`, `nvidia_uvm`,
    `nvidia_modeset` and `nvidia_drm` with its own modprobe config. That
    config bypasses prime-select's `alias nvidia off` and keeps your other
    NVIDIA options.
  - **Off:** checks which processes have the GPU open, stops
    nvidia-persistenced, unloads the driver and waits for the kernel to cut the
    power. With HDMI on, it adds the ignore rule, then finishes once GNOME has
    released the GPU after your log-out.
- **The Quick Settings extension** only talks to that service.
- A udev rule sets `power/control=auto` on the NVIDIA GPU, so the kernel can
  cut its power while no driver is loaded.

### Why the driver's own power saving is turned off

The NVIDIA driver can power the GPU down by itself while it's loaded
(`NVreg_DynamicPowerManagement`). That would make a button unnecessary. On the
G15 5515 the GPU failed to wake from it after the charger was unplugged
(`GFW_BOOT` timeout, Xid 119 and 154), and only a restart recovered it. So
while switched on the GPU stays awake, and power is cut by unloading the
driver. That path proved reliable.

## Limits

- If the GPU ever crashes while on, switching off is impossible until you
  restart. The toggle then says "Not responding".
- Switching off from **On with HDMI** needs a log-out. That's GNOME, not GPU
  Switch: it can't let go of a GPU that drives a screen.
- Not yet tested: suspend while the GPU is on, and other laptop models. Reports
  are welcome.

## Development

```bash
PYTHONPATH=.:tests python3 -m unittest discover -s tests
python3 tools/fake_daemon.py /tmp/gpu-switch-test.sock   # simulated GPU, no root
GPU_SWITCH_SOCKET=/tmp/gpu-switch-test.sock python3 -m gpuswitch.cli status
```

The extension reads the socket path from `GPU_SWITCH_SOCKET` too, so it can be
tried against the fake service in a nested GNOME Shell.

Not affiliated with NVIDIA, Dell or GNOME. GPL-3.0-or-later.
