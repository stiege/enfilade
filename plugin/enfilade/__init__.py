"""QGIS plugin entry point for Enfilade.

The compiled engine (`vga_core`) is shipped inside `lib/<platform>/`; the one
for this computer is put on sys.path here, so nothing needs a pip install.
"""
import os
import platform
import sys


def platform_name():
    """This computer's folder under lib/, e.g. linux-x86_64, darwin-arm64, windows-amd64."""
    return f"{platform.system()}-{platform.machine()}".lower()


def _add_bundled_lib():
    here = os.path.dirname(os.path.abspath(__file__))
    lib = os.path.join(here, "lib", platform_name())
    if os.path.isdir(lib) and lib not in sys.path:
        sys.path.insert(0, lib)


def classFactory(iface):  # noqa: N802 (QGIS API name)
    _add_bundled_lib()
    from .plugin import EnfiladePlugin

    return EnfiladePlugin(iface)
