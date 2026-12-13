import unittest

from fakes import FakeMachine
from gpuswitch.daemon import SwitchError, Switcher


def make(**kw):
    m = FakeMachine(**kw)
    return m, Switcher(m, sleep=lambda s: None)


class SwitchOnOff(unittest.TestCase):
    def test_on_without_hdmi_hides_gpu_from_desktop(self):
        m, sw = make()
        sw.on()
        self.assertEqual(sw.state(), "on")
        self.assertTrue(m.rule, "GNOME must be told to ignore the GPU before the driver loads")
        self.assertLess(m.calls.index("rule on"), m.calls.index("load"))
        self.assertFalse(sw.status()["hdmi"])
        self.assertEqual(sw.status()["power"], "D0")

    def test_on_with_hdmi_lets_desktop_use_it(self):
        m, sw = make()
        sw.on(hdmi=True)
        self.assertFalse(m.rule)
        self.assertTrue(sw.status()["hdmi"])
        self.assertIn("log out", sw.status()["message"])

    def test_off_unloads_and_cuts_power(self):
        m, sw = make()
        sw.on()
        sw.off()
        self.assertEqual(sw.state(), "off")
        self.assertEqual(m.power, "D3cold")
        self.assertFalse(m.rule, "the ignore rule is removed once the GPU is off")
        self.assertEqual(sw.status()["message"], "")

    def test_on_and_off_are_idempotent(self):
        m, sw = make()
        sw.off()
        self.assertNotIn("unload", m.calls)
        sw.on()
        sw.on()
        self.assertEqual(m.calls.count("load"), 1)

    def test_power_not_cut_is_reported(self):
        m, sw = make()
        sw.on()
        m.power_cut_on_unload = False
        sw.off()
        self.assertEqual(sw.state(), "off")
        self.assertIn("power wasn't cut", sw.status()["message"])


class ProgramsUsingTheGpu(unittest.TestCase):
    def test_refuses_and_names_programs(self):
        m, sw = make()
        sw.on()
        m.holders = {100: "python3", 101: "steam", 102: "python3"}
        with self.assertRaises(SwitchError) as cm:
            sw.off()
        self.assertIn("python3, steam", str(cm.exception))
        self.assertEqual(sw.state(), "on")
        self.assertNotIn("unload", m.calls)

    def test_program_closing_gets_a_moment(self):
        m, sw = make()
        sw.on()
        m.holders = {100: "wine64-preloader"}
        m.holders_leave_after = 3          # gone after ~0.75 s
        sw.off()
        self.assertEqual(sw.state(), "off")

    def test_program_that_stays_is_refused_after_grace(self):
        m, sw = make()
        sw.on()
        m.holders = {100: "python3"}
        slept = []
        sw._sleep = slept.append
        with self.assertRaises(SwitchError):
            sw.off()
        self.assertAlmostEqual(sum(slept), 2.0)

    def test_race_during_unload_restores_driver(self):
        m, sw = make()
        sw.on()
        m.fail_unload = "rmmod: ERROR: Module nvidia_uvm is in use"
        with self.assertRaises(SwitchError) as cm:
            sw.off()
        self.assertIn("stays on", str(cm.exception))
        self.assertEqual(m.calls.count("load"), 2, "driver put back")
        self.assertEqual(set(m.loaded), {"nvidia", "nvidia_uvm", "nvidia_modeset", "nvidia_drm"})
        self.assertEqual(sw.state(), "on")
        self.assertTrue(m.rule, "GNOME keeps ignoring the GPU")

    def test_service_restart_while_on(self):
        m, sw = make()
        sw.on()
        fresh = Switcher(m, sleep=lambda s: None)
        self.assertEqual(fresh.state(), "on")
        self.assertFalse(fresh.status()["hdmi"])
        fresh.off()
        self.assertEqual(fresh.state(), "off")

    def test_nvidia_helpers_dont_count(self):
        m, sw = make()
        sw.on()
        m.holders = {5: "nvidia-persistenced", 6: "nvidia-powerd"}
        sw.off()
        self.assertEqual(sw.state(), "off")

    def test_users_listed_only_when_asked_and_on(self):
        m, sw = make()
        self.assertNotIn("users", sw.status(users=True))
        sw.on()
        m.holders = {7: "blender", 8: "nvidia-persistenced"}
        self.assertNotIn("users", sw.status())
        self.assertEqual(sw.status(users=True)["users"], ["blender"])


class Hdmi(unittest.TestCase):
    def test_off_waits_for_logout_then_finishes(self):
        m, sw = make()
        sw.on(hdmi=True)
        m.holders = {50: "gnome-shell"}
        sw.off()
        self.assertEqual(sw.state(), "pending-off")
        self.assertTrue(m.rule, "next login must ignore the GPU")
        self.assertIn("Log out", sw.status()["message"])
        sw.tick()
        self.assertEqual(sw.state(), "pending-off")
        m.holders = {}          # logged out: the new session ignores the GPU
        sw.tick()
        self.assertEqual(sw.state(), "off")
        self.assertEqual(m.power, "D3cold")

    def test_pending_waits_for_programs_too(self):
        m, sw = make()
        sw.on(hdmi=True)
        m.holders = {50: "gnome-shell"}
        sw.off()
        m.holders = {60: "python3"}
        sw.tick()
        self.assertEqual(sw.state(), "pending-off")

    def test_other_programs_block_before_desktop(self):
        m, sw = make()
        sw.on(hdmi=True)
        m.holders = {50: "gnome-shell", 51: "steam"}
        with self.assertRaises(SwitchError) as cm:
            sw.off()
        self.assertIn("steam", str(cm.exception))
        self.assertNotIn("gnome-shell", str(cm.exception))
        self.assertEqual(sw.state(), "on")

    def test_choosing_hdmi_cancels_pending_off(self):
        m, sw = make()
        sw.on(hdmi=True)
        m.holders = {50: "gnome-shell"}
        sw.off()
        sw.on(hdmi=True)
        self.assertEqual(sw.state(), "on")
        self.assertFalse(m.rule)
        sw.tick()
        self.assertEqual(sw.state(), "on")

    def test_choosing_on_during_pending_keeps_gpu_without_hdmi(self):
        m, sw = make()
        sw.on(hdmi=True)
        m.holders = {50: "gnome-shell"}
        sw.off()
        sw.on()
        self.assertEqual(sw.state(), "on")
        self.assertTrue(m.rule)
        m.holders = {}
        sw.tick()
        self.assertEqual(sw.state(), "on", "a cancelled switch-off must not finish later")

    def test_add_hdmi_while_on(self):
        m, sw = make()
        sw.on()
        sw.on(hdmi=True)
        self.assertFalse(m.rule)
        self.assertIn("announce", m.calls)
        self.assertEqual(m.calls.count("load"), 1)

    def test_drop_hdmi_while_on(self):
        m, sw = make()
        sw.on(hdmi=True)
        m.holders = {50: "gnome-shell"}
        sw.on()
        self.assertTrue(m.rule)
        self.assertIn("log out", sw.status()["message"])
        self.assertEqual(sw.state(), "on")


class Failures(unittest.TestCase):
    def test_stuck_driver_needs_restart(self):
        m, sw = make()
        sw.on()
        m.stuck = True
        with self.assertRaises(SwitchError) as cm:
            sw.off()
        self.assertIn("Restart", str(cm.exception))
        self.assertEqual(sw.state(), "stuck")
        for action in (sw.on, sw.off):
            with self.assertRaises(SwitchError):
                action()
        self.assertEqual(m.calls.count("unload"), 1, "no more attempts on a stuck driver")

    def test_module_stuck_unloading_is_detected(self):
        m, sw = make()
        m.loaded = {"nvidia": "Live", "nvidia_drm": "Unloading"}
        self.assertEqual(sw.state(), "stuck")

    def test_failed_load_cleans_up(self):
        m, sw = make()
        m.fail_load = "couldn't load nvidia_uvm: boom"
        with self.assertRaises(SwitchError) as cm:
            sw.on()
        self.assertIn("boom", str(cm.exception))
        self.assertEqual(m.calls[-1], "rule off")
        self.assertIn("unload", m.calls)
        self.assertEqual(sw.state(), "off")

    def test_missing_driver(self):
        m, sw = make(driver=None)
        with self.assertRaises(SwitchError) as cm:
            sw.on()
        self.assertIn("isn't installed", str(cm.exception))
        self.assertNotIn("load", m.calls)
        m.driver = "595.112.07"     # installed afterwards: no restart of the service needed
        sw.on()
        self.assertEqual(sw.state(), "on")

    def test_driver_version_is_cached(self):
        m, sw = make()
        for _ in range(5):
            sw.status()
        self.assertEqual(m.calls.count("modinfo"), 1)

    def test_no_gpu(self):
        m, sw = make(gpu=False)
        self.assertEqual(sw.state(), "absent")
        with self.assertRaises(SwitchError):
            sw.on()

    def test_one_switch_at_a_time(self):
        m, sw = make()
        sw.lock.acquire()
        try:
            with self.assertRaises(SwitchError) as cm:
                sw.on()
            self.assertIn("Already switching", str(cm.exception))
            sw.tick()       # must not block either
        finally:
            sw.lock.release()


if __name__ == "__main__":
    unittest.main()
