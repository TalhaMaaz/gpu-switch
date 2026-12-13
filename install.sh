#!/bin/bash
# Install GPU Switch. Run with sudo from the project folder: sudo ./install.sh
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
[ "$(id -u)" -eq 0 ] || { echo "Run with sudo: sudo ./install.sh"; exit 1; }

UUID=gpu-switch@talhamaaz.github.io
USER_NAME=${SUDO_USER:-}

if ! grep -qs '^0x10de$' /sys/bus/pci/devices/*/vendor; then
  echo "No NVIDIA GPU found; nothing to switch."; exit 1
fi
if ! modinfo -F version nvidia >/dev/null 2>&1; then
  echo "warning: no NVIDIA driver module for kernel $(uname -r)."
  echo "         Install it first, e.g.: sudo ubuntu-drivers install  (or the linux-modules-nvidia-* package)"
fi

systemctl stop gpu-switch.service 2>/dev/null || true

install -d /opt/gpu-switch
rm -rf /opt/gpu-switch/gpuswitch
cp -r gpuswitch /opt/gpu-switch/
find /opt/gpu-switch -name '__pycache__' -prune -exec rm -rf {} +
chmod -R u=rwX,go=rX /opt/gpu-switch
chown -R root:root /opt/gpu-switch
install -m 755 data/gpu-switchd data/gpu-switch /usr/local/bin/
install -m 644 data/gpu-switch.service /etc/systemd/system/

# Let the kernel cut the GPU's power while it's switched off.
install -m 644 data/80-gpu-switch-runtime-pm.rules /etc/udev/rules.d/
udevadm control --reload
udevadm trigger --subsystem-match=pci --attr-match=vendor=0x10de --action=add || true

# Keep ordinary apps from holding the GPU through Vulkan (see the file). Read by
# systemd at login, so it applies to the desktop session from the next login on.
install -Dm 644 data/60-gpu-switch-vulkan.conf /etc/environment.d/60-gpu-switch-vulkan.conf

# Quick Settings toggle, for every user. GNOME loads new extensions at login.
rm -rf "/usr/share/gnome-shell/extensions/$UUID"
install -d "/usr/share/gnome-shell/extensions/$UUID/icons"
install -m 644 extension/metadata.json extension/extension.js extension/stylesheet.css \
  "/usr/share/gnome-shell/extensions/$UUID/"
install -m 644 extension/icons/gpu-switch-symbolic.svg "/usr/share/gnome-shell/extensions/$UUID/icons/"

enabled=no
if [ -n "$USER_NAME" ] && [ "$USER_NAME" != root ]; then
  uid=$(id -u "$USER_NAME")
  if [ -S "/run/user/$uid/bus" ]; then
    as_user() { sudo -u "$USER_NAME" env DBUS_SESSION_BUS_ADDRESS="unix:path=/run/user/$uid/bus" "$@"; }
    # systemd's user manager can outlive a log-out; make it re-read
    # /etc/environment.d now so the next login gets the Vulkan setting.
    sudo -u "$USER_NAME" env XDG_RUNTIME_DIR="/run/user/$uid" systemctl --user daemon-reload 2>/dev/null || true
    current=$(as_user gsettings get org.gnome.shell enabled-extensions 2>/dev/null || echo "@as []")
    if [[ "$current" == *"'$UUID'"* ]]; then
      enabled=yes
    else
      new=$(python3 -c 'import ast,sys; v=sys.argv[1].removeprefix("@as ").strip(); l=ast.literal_eval(v) if v else []; l.append(sys.argv[2]); print(repr(l))' "$current" "$UUID")
      as_user gsettings set org.gnome.shell enabled-extensions "$new" && enabled=yes
    fi
  fi
fi

systemctl daemon-reload
systemctl enable --now gpu-switch.service
sleep 1
systemctl --no-pager --lines=3 status gpu-switch.service || true
echo

if command -v prime-select >/dev/null && [ "$(prime-select query 2>/dev/null)" != intel ]; then
  echo "Note: prime-select is set to '$(prime-select query)', so the driver loads at boot and"
  echo "      GNOME takes the GPU. For the GPU to start off at boot: sudo prime-select intel, then reboot."
  echo
fi
echo "Installed. Command line: gpu-switch status | on | on --hdmi | off"
if [ "$enabled" = yes ]; then
  echo "Log out and back in once: the 'NVIDIA GPU' toggle then appears in Quick Settings,"
  echo "and apps opened while the GPU is on no longer keep it from switching off."
else
  echo "Log out and back in, then run: gnome-extensions enable $UUID"
fi
