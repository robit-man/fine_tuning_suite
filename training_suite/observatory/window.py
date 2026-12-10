"""The observatory's application window: a native GTK window around the daemon's page (browser fallback)."""

from __future__ import annotations

import os
import subprocess

from training_suite.observatory import paths


def main() -> None:
    (paths.state_dir() / "window.pid").write_text(str(os.getpid()))
    try:
        import gi

        gi.require_version("Gtk", "3.0")
        gi.require_version("WebKit2", "4.1")
        from gi.repository import GLib, Gtk, WebKit2
    except (ImportError, ValueError):
        subprocess.Popen(["xdg-open", paths.base_url()])
        return
    window = Gtk.Window(title="Fine-tuning observatory")
    display = window.get_display()
    monitor = display.get_primary_monitor() or display.get_monitor(0)
    area = monitor.get_workarea()
    window.set_default_size(min(1560, area.width), min(1180, area.height))
    window.set_wmclass("fine-tuning-observatory", "Fine-tuning observatory")
    view = WebKit2.WebView()
    view.get_settings().set_enable_developer_extras(True)
    view.load_uri(paths.base_url())

    def retry(*_):  # the daemon may still be starting; keep trying instead of showing an error page
        GLib.timeout_add_seconds(2, lambda: view.load_uri(paths.base_url()) and False)
        return True

    view.connect("load-failed", retry)
    window.add(view)
    window.connect("destroy", Gtk.main_quit)
    window.show_all()
    Gtk.main()
