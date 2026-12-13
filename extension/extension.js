// GPU Switch: a Quick Settings toggle that turns the NVIDIA GPU on and off.
// The switching itself is done by the gpu-switch service (root), which this
// talks to over /run/gpu-switch.sock.

import Gio from 'gi://Gio';
import GLib from 'gi://GLib';
import GObject from 'gi://GObject';

import * as Main from 'resource:///org/gnome/shell/ui/main.js';
import * as PopupMenu from 'resource:///org/gnome/shell/ui/popupMenu.js';
import {QuickMenuToggle, SystemIndicator} from 'resource:///org/gnome/shell/ui/quickSettings.js';
import {Extension} from 'resource:///org/gnome/shell/extensions/extension.js';

Gio._promisify(Gio.SocketClient.prototype, 'connect_async');
Gio._promisify(Gio.OutputStream.prototype, 'write_bytes_async');
Gio._promisify(Gio.DataInputStream.prototype, 'read_line_async');

const SOCKET = GLib.getenv('GPU_SWITCH_SOCKET') || '/run/gpu-switch.sock';
const POLL_SECS = 5;
const TITLE = 'NVIDIA GPU';

const SUBTITLES = {
    'off': 'Off',
    'on': 'On',
    'switching-on': 'Switching on…',
    'switching-off': 'Switching off…',
    'pending-off': 'Log out to finish',
    'stuck': 'Not responding',
};

async function request(req, cancellable) {
    const client = new Gio.SocketClient({timeout: 90});
    const conn = await client.connect_async(Gio.UnixSocketAddress.new(SOCKET), cancellable);
    try {
        const data = new TextEncoder().encode(`${JSON.stringify(req)}\n`);
        await conn.get_output_stream().write_bytes_async(new GLib.Bytes(data),
            GLib.PRIORITY_DEFAULT, cancellable);
        const input = new Gio.DataInputStream({base_stream: conn.get_input_stream()});
        const [line] = await input.read_line_async(GLib.PRIORITY_DEFAULT, cancellable);
        if (!line)
            throw new Error('no reply from the gpu-switch service');
        return JSON.parse(new TextDecoder().decode(line));
    } finally {
        conn.close(null);
    }
}

function infoItem() {
    const item = new PopupMenu.PopupMenuItem('', {reactive: false, can_focus: false});
    item.label.clutter_text.set({line_wrap: true, ellipsize: 0});
    item.label.add_style_class_name('gpu-switch-note');
    item.label.opacity = 190;
    item.visible = false;
    return item;
}

const GpuToggle = GObject.registerClass(
class GpuToggle extends QuickMenuToggle {
    _init(icon, onStatus) {
        super._init({
            title: TITLE,
            subtitle: '',
            gicon: icon,
            menuButtonAccessibleName: 'Open GPU menu',
        });
        this._icon = icon;
        this._onStatus = onStatus;
        this._status = null;
        this._busy = false;
        this._cancellable = new Gio.Cancellable();
        // GNOME may dispose of the toggle without calling destroy() below (at
        // log-out), so stop replies from touching it either way.
        this.connect('destroy', () => {
            this._destroyed = true;
            this._cancellable.cancel();
        });

        this.menu.setHeader(icon, TITLE);

        this._choices = new Map();
        for (const [key, label] of [['off', 'Off'], ['on', 'On'], ['hdmi', 'On with HDMI']]) {
            const item = new PopupMenu.PopupMenuItem(label);
            item.connect('activate', () => this._switch(key));
            this._choices.set(key, item);
            this.menu.addMenuItem(item);
        }
        this.menu.addMenuItem(new PopupMenu.PopupSeparatorMenuItem());
        this._usersItem = infoItem();
        this._noteItem = infoItem();
        this._hintItem = infoItem();
        this._hintItem.label.text = 'With HDMI, switching off needs a log-out.';
        this._hintItem.visible = true;
        for (const item of [this._usersItem, this._noteItem, this._hintItem])
            this.menu.addMenuItem(item);

        this.connect('clicked', () => this._switch(this.checked ? 'off' : 'on'));
        this.menu.connect('open-state-changed', (menu, open) => {
            if (open)
                this.refresh(true);
        });
        this.refresh(false);
    }

    async refresh(users) {
        if (this._busy && !users)
            return;
        try {
            const reply = await request({cmd: 'status', users}, this._cancellable);
            if (!this._busy || users)
                this._show(reply.status);
        } catch (e) {
            if (!e.matches?.(Gio.IOErrorEnum, Gio.IOErrorEnum.CANCELLED))
                this._show(null);
        }
    }

    async _switch(choice) {
        if (this._busy)
            return;
        if (!this._status) {
            Main.notify(TITLE, 'The gpu-switch service isn\'t running. Start it with: sudo systemctl start gpu-switch');
            return;
        }
        if (this._status.state === 'stuck') {
            Main.notify(TITLE, this._status.message);
            return;
        }
        const req = choice === 'off' ? {cmd: 'off'} : {cmd: 'on', hdmi: choice === 'hdmi'};
        this._busy = true;
        this._show({...this._status, state: choice === 'off' ? 'switching-off' : 'switching-on'});
        try {
            const reply = await request(req, this._cancellable);
            this._busy = false;
            this._show(reply.status);
            if (this._destroyed)
                return;
            if (!reply.ok)
                Main.notify(TITLE, reply.error);
            else if (reply.status?.message)
                Main.notify(TITLE, reply.status.message);
        } catch (e) {
            this._busy = false;
            if (e.matches?.(Gio.IOErrorEnum, Gio.IOErrorEnum.CANCELLED))
                return;
            Main.notify(TITLE, `Couldn't reach the gpu-switch service: ${e.message}`);
            this.refresh(false);
        }
    }

    _show(status) {
        if (this._destroyed)
            return;
        this._status = status;
        this._onStatus(status);
        if (!status) {
            this.set({checked: false, subtitle: 'Service not running'});
            this.menu.setHeader(this._icon, TITLE, 'The gpu-switch service isn\'t running');
            for (const item of this._choices.values())
                item.setSensitive(false);
            this._usersItem.visible = this._noteItem.visible = false;
            return;
        }
        const {state, hdmi} = status;
        this.visible = state !== 'absent';
        const on = !['off', 'switching-off'].includes(state);
        let subtitle = SUBTITLES[state] ?? state;
        if (state === 'on' && hdmi)
            subtitle = 'On · HDMI';
        this.set({checked: on, subtitle});

        const power = status.power === 'D3cold' ? 'Power cut' : `Power state ${status.power || '?'}`;
        this.menu.setHeader(this._icon, TITLE, state === 'off' ? power : subtitle);

        const current = state === 'off' ? 'off' : hdmi ? 'hdmi' : 'on';
        const settled = ['off', 'on', 'pending-off'].includes(state);
        for (const [key, item] of this._choices) {
            item.setOrnament(settled && key === current && state !== 'pending-off'
                ? PopupMenu.Ornament.CHECK : PopupMenu.Ornament.NONE);
            item.setSensitive(state !== 'stuck' && !state.startsWith('switching'));
        }

        if (status.users !== undefined) {
            const users = status.users.filter(n => !['gnome-shell', 'Xwayland'].includes(n));
            this._usersItem.label.text = users.length ? `In use by: ${users.join(', ')}` : 'Not in use';
            this._usersItem.visible = on;
        } else if (!on) {
            this._usersItem.visible = false;
        }
        this._noteItem.label.text = status.message || '';
        this._noteItem.visible = !!status.message;
    }

});

const GpuIndicator = GObject.registerClass(
class GpuIndicator extends SystemIndicator {
    _init(icon) {
        super._init();
        // Top-bar icon while the GPU is on, as a reminder that it uses power.
        this._indicator = this._addIndicator();
        this._indicator.gicon = icon;
        this._indicator.visible = false;

        this._toggle = new GpuToggle(icon, status => {
            this._indicator.visible = !!status && !['off', 'absent'].includes(status.state);
        });
        this.quickSettingsItems.push(this._toggle);

        this._pollId = GLib.timeout_add_seconds(GLib.PRIORITY_DEFAULT, POLL_SECS, () => {
            this._toggle.refresh(false);
            return GLib.SOURCE_CONTINUE;
        });
    }

    destroy() {
        if (this._pollId)
            GLib.source_remove(this._pollId);
        this._pollId = 0;
        this.quickSettingsItems.forEach(item => item.destroy());
        super.destroy();
    }
});

export default class GpuSwitchExtension extends Extension {
    enable() {
        const icon = Gio.icon_new_for_string(`${this.path}/icons/gpu-switch-symbolic.svg`);
        this._indicator = new GpuIndicator(icon);
        Main.panel.statusArea.quickSettings.addExternalIndicator(this._indicator);
    }

    disable() {
        this._indicator?.destroy();
        this._indicator = null;
    }
}
