"""
Run the packaged plugin on a synthetic office floor, without opening QGIS.

  python3 scripts/demo.py      # needs qgis.core; `just demo` picks the right Python

Unpacks the newest dist/enfilade-*.zip (from `just package`) under demo/, draws
a 30 x 18 m office (walls with doorways, desks, columns), runs `enfilade:vga` on
it at 0.25 m with the exact backend, and renders Integration [HH] to
demo/office.png. Your QGIS profile isn't touched.
"""
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEMO = ROOT / "demo"
CRS = "EPSG:32630"  # UTM 30N; the origin is an arbitrary spot in London
ORIGIN = (699000.0, 5710000.0)
SPACING = 0.25

WIDTH, HEIGHT, WALL, DOOR = 30.0, 18.0, 0.2, 1.0


def unpack_plugin():
    zips = sorted((ROOT / "dist").glob("enfilade-*.zip"), key=lambda p: p.stat().st_mtime)
    if not zips:
        sys.exit("No dist/enfilade-*.zip found: run `just build package` first")
    plugins = DEMO / "plugins"
    shutil.rmtree(plugins, ignore_errors=True)
    with zipfile.ZipFile(zips[-1]) as z:
        z.extractall(plugins)
    sys.path.insert(0, str(plugins))
    print(f"Using {zips[-1].name}")


def gaps(start, end, centres):
    """The solid stretches of a wall from start to end with a doorway at each centre."""
    edges = [start]
    for c in centres:
        edges += [c - DOOR / 2, c + DOOR / 2]
    edges.append(end)
    return zip(edges[::2], edges[1::2])


def office_walls():
    """Walls as (x0, y0, x1, y1) rectangles: three rooms, a corridor, four rooms."""
    walls = []
    for y, doors in ((8.0, (5, 15, 25)), (10.0, (4, 12, 20, 27))):
        walls += [(a, y - WALL / 2, b, y + WALL / 2) for a, b in gaps(0, WIDTH, doors)]
    for x, y0, y1, doors in ((10, 0, 8, ()), (20, 0, 8, (4,)), (8, 10, HEIGHT, ()),
                             (16, 10, HEIGHT, ()), (24, 10, HEIGHT, ())):
        walls += [(x - WALL / 2, a, x + WALL / 2, b) for a, b in gaps(y0, y1, doors)]
    return walls


def office_furniture():
    """Desks, a meeting table and corridor columns, as (x0, y0, x1, y1) rectangles."""
    desks = [(24.8 + i * 1.8, 11.0 + j * 3.5) for i in range(3) for j in range(2)]
    furniture = [(x, y, x + 1.4, y + 0.7) for x, y in desks]
    furniture.append((12.5, 2.5, 17.5, 4.5))  # meeting table
    furniture += [(x - 0.25, 8.75, x + 0.25, 9.25) for x in (7.5, 22.5)]  # corridor columns
    return furniture


def write_layer(name, rects):
    from qgis.core import (
        QgsCoordinateReferenceSystem, QgsCoordinateTransformContext, QgsFeature, QgsFields,
        QgsGeometry, QgsRectangle, QgsVectorFileWriter, QgsWkbTypes,
    )

    path = DEMO / f"{name}.gpkg"
    opts = QgsVectorFileWriter.SaveVectorOptions()
    opts.driverName = "GPKG"
    opts.layerName = name
    writer = QgsVectorFileWriter.create(
        str(path), QgsFields(), QgsWkbTypes.Polygon, QgsCoordinateReferenceSystem(CRS),
        QgsCoordinateTransformContext(), opts,
    )
    ox, oy = ORIGIN
    for x0, y0, x1, y1 in rects:
        f = QgsFeature()
        f.setGeometry(QgsGeometry.fromRect(QgsRectangle(ox + x0, oy + y0, ox + x1, oy + y1)))
        writer.addFeature(f)
    del writer  # closes the file
    return path


def style_cells(layer):
    """The plugin's own default style, as QGIS applies it to a loaded result."""
    import numpy as np
    from enfilade import style

    values = np.array([f[style.FIELD] for f in layer.getFeatures()])
    style.apply_all(layer, style.views({style.FIELD: values}, depth=0), SPACING)


def style_solid(layer, colour):
    from qgis.core import QgsFillSymbol, QgsSingleSymbolRenderer

    layer.setRenderer(QgsSingleSymbolRenderer(QgsFillSymbol.createSimple({"color": colour, "outline_style": "no"})))


def render(layers, path, width=1500):
    """Draw layers (topmost first) to a PNG."""
    from qgis.core import QgsMapRendererParallelJob, QgsMapSettings, QgsRectangle
    from qgis.PyQt.QtCore import QSize
    from qgis.PyQt.QtGui import QColor

    ox, oy = ORIGIN
    settings = QgsMapSettings()
    settings.setLayers(layers)
    settings.setDestinationCrs(layers[0].crs())
    settings.setExtent(QgsRectangle(ox - 0.3, oy - 0.3, ox + WIDTH + 0.3, oy + HEIGHT + 0.3))
    settings.setOutputSize(QSize(width, round(width * (HEIGHT + 0.6) / (WIDTH + 0.6))))
    settings.setBackgroundColor(QColor("white"))
    job = QgsMapRendererParallelJob(settings)
    job.start()
    job.waitForFinished()
    if not job.renderedImage().save(str(path)):
        sys.exit(f"Could not write {path}")


def main():
    DEMO.mkdir(exist_ok=True)
    unpack_plugin()
    from enfilade import cli

    cli.start_qgis()
    boundary = write_layer("boundary", [(0, 0, WIDTH, HEIGHT)])
    walls = write_layer("walls", office_walls())
    furniture = write_layer("furniture", office_furniture())
    result = DEMO / "office.gpkg"
    code = cli.main([
        "run", "--boundary", str(boundary), "--obstacles", str(walls), "--extra", str(furniture),
        "--spacing", str(SPACING), "--radius", "0", "--depth", "0", "--backend", "exact", "--out", str(result),
    ])
    if code != 0:
        sys.exit(code)

    cells = cli.load_layer(str(result), "result")
    walls, furniture = cli.load_layer(str(walls), "walls"), cli.load_layer(str(furniture), "furniture")
    style_cells(cells)
    style_solid(walls, "#333333")
    style_solid(furniture, "#a0783c")
    render([walls, furniture, cells], DEMO / "office.png")
    print(f"Rendered {DEMO / 'office.png'}")


if __name__ == "__main__":
    main()
