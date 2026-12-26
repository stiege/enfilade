"""
Package the QGIS plugin as an installable zip with the compiled engine bundled.

  uv run scripts/package_plugin.py                    # the engine from this venv, i.e. after `just build`
  uv run scripts/package_plugin.py --engine linux-x86_64=a/vga_core.abi3.so \
      --engine darwin-arm64=b/vga_core.abi3.so --engine windows-amd64=c/vga_core.pyd

Each engine goes in lib/<platform>/vga_core/, and the plugin loads the one for
the computer it's on, so one zip can serve several platforms. Writes
dist/enfilade-<version>.zip, or enfilade-<version>-<platform>.zip for just one.

Install in QGIS: Plugins → Manage and Install Plugins → Install from ZIP.
"""
import argparse
import re
import shutil
import sys
import sysconfig
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PLUGIN_SRC = ROOT / "plugin" / "enfilade"
sys.path.insert(0, str(PLUGIN_SRC.parent))

from enfilade import platform_name  # noqa: E402


def built_engine():
    """The compiled module that `just build` installed in this venv."""
    package = Path(sysconfig.get_paths()["purelib"]) / "vga_core"
    hits = [*package.glob("vga_core*.so"), *package.glob("vga_core*.pyd")]
    if len(hits) != 1:
        sys.exit(f"Expected one vga_core module in {package}, found {len(hits)}; run `just build` first")
    return hits[0]


def parse_engine(text):
    name, _, path = text.partition("=")
    if not re.fullmatch(r"(linux|darwin|windows)-\w+", name) or not Path(path).is_file():
        raise argparse.ArgumentTypeError(f"expected PLATFORM=FILE, e.g. linux-x86_64=vga_core.abi3.so; got {text!r}")
    return name, Path(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", type=parse_engine, action="append", metavar="PLATFORM=FILE",
                    help="Compiled engine to bundle; repeat for more platforms (default: this venv's)")
    ap.add_argument("--out", type=Path, default=ROOT / "dist")
    args = ap.parse_args()
    engines = dict(args.engine or [(platform_name(), built_engine())])
    version = re.search(r"^version=(.+)$", (PLUGIN_SRC / "metadata.txt").read_text(encoding="utf-8"), re.M).group(1)

    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / "enfilade"
        shutil.copytree(PLUGIN_SRC, stage, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        for name in ("LICENSE", "NOTICE.md"):
            shutil.copy2(ROOT / name, stage / name)
        for name, module in engines.items():
            package = stage / "lib" / name / "vga_core"
            package.mkdir(parents=True)
            shutil.copy2(module, package / module.name)
            (package / "__init__.py").write_text("from .vga_core import *  # noqa: F401,F403\n", encoding="utf-8")
        args.out.mkdir(parents=True, exist_ok=True)
        only = f"-{next(iter(engines))}" if len(engines) == 1 else ""
        zip_base = args.out / f"enfilade-{version}{only}"
        path = Path(shutil.make_archive(str(zip_base), "zip", tmp, "enfilade"))
    print(f"Wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
