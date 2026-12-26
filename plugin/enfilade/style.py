"""Default look for a results layer: square cells coloured by Integration [HH], with one
named layer style for each step that was saved."""
from collections import namedtuple

import numpy as np
from qgis.core import (
    QgsClassificationRange,
    QgsGraduatedSymbolRenderer,
    QgsMapUnitScale,
    QgsMarkerSymbol,
    QgsProcessingLayerPostProcessorInterface,
    QgsRendererRange,
    QgsStyle,
    QgsUnitTypes,
)

from .pipeline import depth_column, saved_depths

FIELD = "Visual Integration [HH]"
CLASSES = 12
PERCENTILES = (2, 98)  # a few enclosed pockets have extreme values and would flatten the ramp

View = namedtuple("View", "name field bounds")  # one layer style


def class_bounds(values):
    """Equal steps between the 2nd and 98th percentile, with the end classes open to the
    extremes. None if no cell has a defined value (integration is -1 where undefined)."""
    defined = values[values > 0]
    if len(defined) == 0:
        return None
    bounds = np.linspace(*np.percentile(defined, PERCENTILES), CLASSES + 1)
    bounds[0], bounds[-1] = defined.min(), defined.max()
    return bounds


def views(arrays, depth, edge_step=None):
    """The styles for a result: the main one first, then each saved step."""
    def name(d):
        if d == 0:
            return "No limit on steps"
        return f"{d} steps (more adds little)" if d == edge_step else f"{d} steps"

    fields = [(name(depth), FIELD)]
    fields += [(name(d), depth_column(FIELD, d)) for d in saved_depths(arrays) if d != depth]
    candidates = [View(n, field, class_bounds(arrays[field])) for n, field in fields]
    return [v for v in candidates if v.bounds is not None]


def cell_symbol(spacing):
    symbol = QgsMarkerSymbol.createSimple({"name": "square", "outline_style": "no"})
    symbol.setSize(spacing * 1.15)  # slight overlap hides hairlines between cells
    symbol.setSizeUnit(QgsUnitTypes.RenderMapUnits)
    scale = QgsMapUnitScale()
    scale.minSizeMMEnabled = True
    scale.minSizeMM = 0.5  # about 2 pixels: zoomed out to a city, smaller cells leave a grid of gaps
    symbol.setSizeMapUnitScale(scale)
    return symbol


def apply(layer, view, spacing):
    """Style `layer` with a graduated Viridis renderer for one view."""
    renderer = QgsGraduatedSymbolRenderer(view.field)
    bounds = view.bounds
    labels = [f"{lo:.2f} – {hi:.2f}" for lo, hi in zip(bounds[:-1], bounds[1:])]
    labels[0], labels[-1] = f"under {bounds[1]:.2f}", f"over {bounds[-2]:.2f}"
    for label, lo, hi in zip(labels, bounds[:-1], bounds[1:]):
        renderer.addClassRange(QgsRendererRange(QgsClassificationRange(label, lo, hi), cell_symbol(spacing)))
    renderer.updateColorRamp(QgsStyle.defaultStyle().colorRamp("Viridis"))
    layer.setRenderer(renderer)
    layer.triggerRepaint()


def apply_all(layer, all_views, spacing):
    """Style `layer` with the first view, and add the others as named styles to switch to."""
    manager = layer.styleManager()
    if len(all_views) > 1:
        manager.renameStyle(manager.currentStyle(), all_views[0].name)
    apply(layer, all_views[0], spacing)
    for view in all_views[1:]:
        manager.addStyleFromLayer(view.name)
        manager.setCurrentStyle(view.name)
        apply(layer, view, spacing)
    if len(all_views) > 1:
        manager.setCurrentStyle(all_views[0].name)


class ResultStyler(QgsProcessingLayerPostProcessorInterface):
    """Styles the results layer once Processing has loaded it into the project."""

    _alive = []  # QGIS holds only a bare pointer, and the algorithm is gone before it's used

    def __init__(self, all_views, spacing):
        super().__init__()
        self.views = all_views
        self.spacing = spacing

    @classmethod
    def create(cls, all_views, spacing):
        styler = cls(all_views, spacing)
        cls._alive.append(styler)
        return styler

    def postProcessLayer(self, layer, context, feedback):  # noqa: N802
        apply_all(layer, self.views, self.spacing)
