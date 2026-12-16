"""Single-key helpers shared by the main window and its popups."""

from __future__ import annotations

import tkinter as tk

TEXT_CLASSES = {
    "Entry",
    "TEntry",
    "Text",
    "Combobox",
    "TCombobox",
    "Spinbox",
    "TSpinbox",
    "Listbox",
}


def text_widget(widget):
    """Return True when the widget or an ancestor is a text-entry control."""
    while widget is not None:
        try:
            name = widget.winfo_class()
        except (AttributeError, tk.TclError):
            return False
        if name in TEXT_CLASSES:
            return True
        try:
            widget = widget.master
        except AttributeError:
            return False
    return False


def _blocked_state(widget):
    """Modifier bits that must not turn Q into a close shortcut."""
    system = widget.tk.call("tk", "windowingsystem")
    if system == "aqua":
        return 0x4 | 0x8 | 0x10  # Control, Option, Command
    if system == "win32":
        return 0x4 | 0x20000  # Control, Alt
    return 0x4 | 0x8 | 0x20 | 0x40 | 0x80  # Control, Alt and Mod3–Mod5


def close_on_q(dialog):
    """Close one popup on a bare Q, but never while its text controls are edited."""
    blocked = _blocked_state(dialog)

    def handler(event):
        if (event.keysym or "").lower() != "q" or event.state & blocked:
            return None
        if text_widget(event.widget):
            return None
        try:
            focused = dialog.focus_get()
        except (KeyError, tk.TclError):
            focused = None
        if text_widget(focused):
            return None
        dialog.destroy()
        return "break"

    dialog.bind("<KeyPress>", handler, add="+")
    return handler
