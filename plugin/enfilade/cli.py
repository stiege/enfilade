"""Command-line entry point for the Enfilade plugin, run with QGIS's Python.

Use the `enfilade` launcher next to this file (it finds QGIS's Python and sets
PYTHONHOME on macOS):

  sh enfilade estimate --boundary area.gpkg --obstacles buildings.gpkg --spacing 5 --radius 150
  sh enfilade run --boundary area.gpkg --obstacles buildings.gpkg --out vga.gpkg
  sh enfilade usage                 # print USAGE.md

These run the same Processing tools as the QGIS dialogs (enfilade:estimate and
enfilade:vga).
"""
import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BACKENDS = ["exact", "cpu", "wgpu", "cuda"]  # same order as algorithm.BACKENDS


def _qgis_paths():
    if sys.platform == "darwin":
        # Set by the `enfilade` launcher (its Python is a re-signed copy outside the
        # app). On macOS QGIS's prefix is the .app itself.
        app = Path(os.environ.get("QGIS_APP", "/Applications/QGIS.app"))
        return app, app / "Contents/Resources/qgis/python/plugins"
    if sys.platform == "win32":
        # Set by python-qgis.bat, which is QGIS's Python on Windows
        prefix = Path(os.environ["QGIS_PREFIX_PATH"])
        return prefix, prefix / "python/plugins"
    prefix = Path(os.environ.get("QGIS_PREFIX_PATH", "/usr"))
    return prefix, prefix / "share/qgis/python/plugins"


_qgis = None  # (QgsApplication, provider): must outlive the run, or QGIS shuts down under us


def start_qgis():
    global _qgis
    if _qgis is not None:
        return _qgis
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from qgis.core import QgsApplication

    prefix, plugins = _qgis_paths()
    QgsApplication.setPrefixPath(str(prefix), True)
    app = QgsApplication([], False)
    app.initQgis()
    sys.path.append(str(plugins))
    from processing.core.Processing import Processing

    Processing.initialize()
    from . import _add_bundled_lib

    _add_bundled_lib()
    from .provider import EnfiladeProvider

    provider = EnfiladeProvider()
    QgsApplication.processingRegistry().addProvider(provider)
    _qgis = (app, provider)
    return _qgis


def load_layer(path, role):
    """`file.gpkg` or `file.gpkg|layername=buildings` (QGIS data source syntax)."""
    from qgis.core import QgsVectorLayer

    layer = QgsVectorLayer(path, role, "ogr")
    if not layer.isValid():
        raise SystemExit(f"Cannot open {role} layer: {path}")
    return layer


def _run_tool(name, args, log, **extra):
    """Run a tool with the shared arguments; returns its results, or None after an error."""
    start_qgis()
    import processing
    from qgis.core import QgsProcessingException, QgsProcessingFeedback

    class PrintFeedback(QgsProcessingFeedback):
        def pushInfo(self, info):  # noqa: N802
            print(info, file=log, flush=True)

        def setProgressText(self, text):  # noqa: N802
            print(text, file=log, flush=True)

        def pushWarning(self, warning):  # noqa: N802
            print(f"WARNING: {warning}", file=log, flush=True)

        def reportError(self, error, fatalError=False):  # noqa: N802, N803
            print(f"ERROR: {error}", file=sys.stderr, flush=True)

    params = {
        "BOUNDARY": load_layer(args.boundary, "boundary"),
        "OBSTACLES": load_layer(args.obstacles, "obstacles"),
        "EXTRA_OBSTACLES": load_layer(args.extra, "extra") if args.extra else None,
        "SPACING": args.spacing,
        "RADIUS": args.radius,
        "MAX_DEPTH": args.depth,
        "METHOD": BACKENDS.index(args.backend),
        "PRECISION": args.precision,
        **extra,
    }
    try:
        return processing.run(name, params, feedback=PrintFeedback())
    except QgsProcessingException as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return None


def estimate(args):
    result = _run_tool("enfilade:estimate", args, log=sys.stderr if args.json else sys.stdout)
    if result is None:
        return 2
    if args.json:
        print(json.dumps(json.loads(result["DETAILS"]), indent=2))
    return 0 if result["FITS"] else 1


def run(args):
    result = _run_tool("enfilade:vga", args, log=sys.stdout,
                       DEPTHS=args.depths, STOP_AT_EDGE=args.stop_at_edge, CLUSTERING=args.clustering,
                       OUTPUT=str(Path(args.out).resolve()))
    if result is None:
        return 1
    print(json.dumps({"output": result["OUTPUT"], "cells": result["CELLS"], "edges": result["EDGES"],
                      "depth": result["DEPTH"]}))
    return 0


def _common(ap):
    ap.add_argument("--boundary", required=True, help="Study area polygon layer (file.gpkg or file.gpkg|layername=x)")
    ap.add_argument("--obstacles", required=True, help="Obstacle polygons: building footprints or walls")
    ap.add_argument("--extra", help="Optional additional obstacles: vegetation or furniture")
    ap.add_argument("--spacing", type=float, default=5.0, help="Grid spacing in metres (default 5)")
    ap.add_argument("--radius", type=float, default=150.0, help="Maximum sight distance in metres, 0 = no limit (default 150)")
    ap.add_argument("--depth", type=int, default=3, help="Maximum visual steps, 0 = no limit (default 3)")
    ap.add_argument("--precision", type=int, default=10, help="Estimate precision p, 4–16 (default 10)")
    ap.add_argument("--backend", choices=BACKENDS, default="wgpu", help="exact | cpu | wgpu (default) | cuda")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="enfilade", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    est = sub.add_parser("estimate", help="Grid size, memory, graph size and run time, without running")
    _common(est)
    est.add_argument("--json", action="store_true", help="Machine-readable output")
    r = sub.add_parser("run", help="Run VGA and write a GeoPackage")
    _common(r)
    r.add_argument("--out", required=True, help="Output GeoPackage path")
    r.add_argument("--depths", help="Also save results at these steps, e.g. 2,3,5")
    r.add_argument("--stop-at-edge", action="store_true",
                   help="Stop an estimate once extra steps add little")
    r.add_argument("--clustering", action="store_true", help="Also compute the clustering coefficient (slow)")
    sub.add_parser("usage", help="Print USAGE.md")
    args = ap.parse_args(argv)

    if args.cmd == "usage":
        print((HERE / "USAGE.md").read_text(encoding="utf-8"))
        return 0
    return estimate(args) if args.cmd == "estimate" else run(args)


if __name__ == "__main__":
    sys.exit(main())
