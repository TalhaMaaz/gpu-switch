#!/bin/bash
# Remove GPU Switch. Run with sudo: sudo ./uninstall.sh
set -uo pipefail
[ "$(id -u)" -eq 0 ] || { echo "Run with sudo: sudo ./uninstall.sh"; exit 1; }
UUID=gpu-switch@talhamaaz.github.io
USER_NAME=${SUDO_USER:-}

# Leave the GPU off, as it is at boot.
if systemctl is-active -q gpu-switch.service; then
  /usr/local/bin/gpu-switch off || echo "The GPU stays on until you restart."
fi
systemctl disable --now gpu-switch.service 2>/dev/null
rm -f /etc/systemd/system/gpu-switch.service /usr/local/bin/gpu-switchd /usr/local/bin/gpu-switch
rm -rf /opt/gpu-switch "/usr/share/gnome-shell/extensions/$UUID" /run/gpu-switch
rm -f /etc/environment.d/60-gpu-switch-vulkan.conf
rm -f /etc/udev/rules.d/80-gpu-switch-runtime-pm.rules /run/udev/rules.d/61-gpu-switch.rules
udevadm control --reload
systemctl daemon-reload

if [ -n "$USER_NAME" ] && [ "$USER_NAME" != root ] && [ -S "/run/user/$(id -u "$USER_NAME")/bus" ]; then
  sudo -u "$USER_NAME" env DBUS_SESSION_BUS_ADDRESS="unix:path=/run/user/$(id -u "$USER_NAME")/bus" \
    gnome-extensions disable "$UUID" 2>/dev/null || true
fi
echo "Removed. The toggle disappears from Quick Settings at your next login."
