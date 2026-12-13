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
  uses the GPU, switching off is refused and the programs are named, for
  example `python3 (train.py)` or `python3 (ipykernel_launcher)`. A program
  that's just closing gets two seconds. The running program is never touched.
- **Apps you open while it's on don't hold it.** GPU Switch hides the NVIDIA
  GPU from Vulkan unless a program asks for it (see below), so opening Files or
  a browser doesn't stop you from switching off.
- **A top-bar icon** shows while the GPU is on, as a reminder that it draws power
  (about 12 W idle on the test laptop).
- **Unplugging the charger doesn't switch it off.** You can keep using the GPU
  on battery.

## Measured on a Dell G15 5515 (Ryzen 7 5800H, RTX 3060 Laptop GPU)

| | |
|---|---|
| Switch on | 0.6 s driver load, 2.6 s with `gpu-switch on` |
| Switch off (driver unloaded, power cut) | 0.8–2 s |
| GPU on but idle | P8, about 11.7 W (nvidia-smi) |
| 10 on/off cycles in a row | power cut every time, no driver errors |
| 2.5 min full load (100 %, 115 W, 79 °C) while trying to switch off | refused every time, training speed unchanged |
| Idle notebook kernel that used CUDA | refused and named; switches off once it's stopped |
| GTK apps and Vulkan programs opened while on | don't hold the GPU |
| Game launched on the NVIDIA GPU | gets the RTX 3060; switch-off refused until it quits |
| 5 simultaneous switch-on requests | GPU switched on once, others told to wait |
| Suspend and resume with 1 GB of data on the GPU | data intact, CUDA kept working |
| Suspend and resume with the GPU off | stays off; switches on normally after |
| Charger unplugged and replugged during full load | load kept running, no errors |
| Service restarted while a program used the GPU | program unaffected; state picked up |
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

- **CUDA** programs (PyTorch, TensorFlow…) find the GPU on their own once it's on.
- **Apps and games from the app grid:** right-click, then **Launch using
  Discrete Graphics Card**. GNOME offers it while the GPU is on.
- **Steam:** set a game's launch options to

  ```
  VK_LOADER_DRIVERS_SELECT=*nvidia* __NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia %command%
  ```

- **From a terminal:** put the same variables before the command.

Why the extra variable: GPU Switch installs `/etc/environment.d/60-gpu-switch-vulkan.conf`
with `VK_LOADER_DRIVERS_DISABLE=*nvidia*`. Every GTK 4 app draws with Vulkan, and
Vulkan loads all GPU drivers, so without it each app opened while the GPU is on
keeps the GPU open until you close the app. With it, apps use the integrated GPU
and leave the NVIDIA one alone. `VK_LOADER_DRIVERS_SELECT=*nvidia*` overrides it,
and that's what "Launch using Discrete Graphics Card" sets.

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
- `/etc/environment.d/60-gpu-switch-vulkan.conf` hides the NVIDIA GPU from
  Vulkan unless a program asks for it (see above). It applies from the next login.

### Your workflow

1. Switch on, then train or play.
2. Stop the training script (in Jupyter or VS Code, **restart or shut down the
   kernel**: an idle kernel that used CUDA keeps the GPU), or quit the game.
3. Switch off.

In Steam, use per-game launch options rather than starting Steam itself on
the NVIDIA GPU, or Steam holds it for as long as it's open.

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
- A program that merely looks for CUDA while the GPU is off wakes it for about
  a second. Harmless, but a tool that does it every few seconds would cost
  battery. (G15 Fan Control doesn't: it only asks while the GPU is on.)
- Meant for laptops that keep the NVIDIA GPU off at boot (`prime-select intel`).
  If your desktop runs on the NVIDIA GPU, remove the Vulkan file above.
- On battery the firmware limits the GPU's power: in the test, the same load
  ran up to 7 times slower than on the charger. It keeps working, just slower.
- Tested only on a Dell G15 5515 so far. Reports from other laptops are welcome.

## Testing on your laptop

```bash
python3 tools/real_test.py              # on/off cycles, full load, apps, games, races (no sudo, ~5 min)
sudo python3 tools/system_test.py       # suspend/resume, charger unplug, service restart (~4 min)
```

Both leave the GPU off and fail if the kernel logs any NVIDIA error.

## Development

```bash
PYTHONPATH=.:tests python3 -m unittest discover -s tests
python3 tools/fake_daemon.py /tmp/gpu-switch-test.sock   # simulated GPU, no root
GPU_SWITCH_SOCKET=/tmp/gpu-switch-test.sock python3 -m gpuswitch.cli status
```

The extension reads the socket path from `GPU_SWITCH_SOCKET` too, so it can be
tried against the fake service in a nested GNOME Shell.

Not affiliated with NVIDIA, Dell or GNOME. GPL-3.0-or-later.
