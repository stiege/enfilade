"""Tests of the packaged plugin inside QGIS. Run with QGIS's Python: `just test-plugin`.

Needs a folder holding the unpacked plugin, given as ENFILADE_PLUGINS or, by
default, demo/plugins (which `just demo` fills). Uses unittest because QGIS's
Python often has no pytest.
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, os.environ.get("ENFILADE_PLUGINS", str(ROOT / "demo" / "plugins")))

from enfilade import cli  # noqa: E402

cli.start_qgis()

import numpy as np  # noqa: E402
import processing  # noqa: E402
from qgis.core import (  # noqa: E402
    Qgis,
    QgsApplication,
    QgsFeature,
    QgsGeometry,
    QgsGraduatedSymbolRenderer,
    QgsProcessingContext,
    QgsProcessingException,
    QgsProcessingFeatureSourceDefinition,
    QgsProcessingFeedback,
    QgsProcessingParameterDefinition,
    QgsProject,
    QgsRectangle,
    QgsVectorLayer,
)

OFFICE = ROOT / "examples" / "office"
EXACT, CPU, GPU, CUDA = range(4)


class Feedback(QgsProcessingFeedback):
    def __init__(self):
        super().__init__(False)
        self.warnings = []
        self.steps = []
        self.progressChanged.connect(self.steps.append)

    def pushWarning(self, warning):  # noqa: N802
        self.warnings.append(warning)


def rectangles(*rects, crs="EPSG:32630"):
    layer = QgsVectorLayer(f"Polygon?crs={crs}", "rects", "memory")
    features = []
    for x0, y0, x1, y1 in rects:
        f = QgsFeature()
        f.setGeometry(QgsGeometry.fromRect(QgsRectangle(700000 + x0, 5710000 + y0, 700000 + x1, 5710000 + y1)))
        features.append(f)
    layer.dataProvider().addFeatures(features)
    return layer


def analyse(feedback=None, tool="enfilade:vga", **changes):
    params = {
        "BOUNDARY": rectangles((0, 0, 40, 20)), "OBSTACLES": rectangles((19, -1, 21, 8), (19, 12, 21, 21)),
        "SPACING": 1, "RADIUS": 0, "MAX_DEPTH": 0, "METHOD": EXACT, **changes,
    }
    if tool == "enfilade:vga":
        params.setdefault("OUTPUT", "TEMPORARY_OUTPUT")
    return processing.run(tool, params, feedback=feedback or Feedback())


class Dialog(unittest.TestCase):
    def setUp(self):
        self.vga = QgsApplication.processingRegistry().algorithmById("enfilade:vga")

    def test_defaults(self):
        defaults = {p.name(): p.defaultValue() for p in self.vga.parameterDefinitions()}
        self.assertEqual(
            {k: defaults[k] for k in ("SPACING", "RADIUS", "MAX_DEPTH", "METHOD", "PRECISION", "CLUSTERING")},
            {"SPACING": 5, "RADIUS": 150, "MAX_DEPTH": 3, "METHOD": GPU, "PRECISION": 10, "CLUSTERING": False})

    def test_every_setting_has_a_tooltip(self):
        for tool in ("enfilade:vga", "enfilade:estimate"):
            for p in QgsApplication.processingRegistry().algorithmById(tool).parameterDefinitions():
                self.assertTrue(p.help(), f"{tool} {p.name()}")

    def test_expert_settings_are_advanced(self):
        advanced = {p.name() for p in self.vga.parameterDefinitions()
                    if p.flags() & QgsProcessingParameterDefinition.FlagAdvanced}
        self.assertEqual(advanced, {"PRECISION", "CLUSTERING", "STOP_AT_EDGE"})

    def test_output_is_geopackage_only(self):
        self.assertEqual(self.vga.provider().supportedOutputVectorLayerExtensions(), ["gpkg"])


class Analysis(unittest.TestCase):
    def test_office_sample(self):
        result = analyse(BOUNDARY=str(OFFICE / "boundary.gpkg"), OBSTACLES=str(OFFICE / "walls.gpkg"),
                         EXTRA_OBSTACLES=str(OFFICE / "furniture.gpkg"), SPACING=0.25, MAX_DEPTH=2)
        self.assertEqual(result["CELLS"], 7771)
        layer = QgsVectorLayer(result["OUTPUT"], "r", "ogr")
        self.assertEqual(layer.featureCount(), 7771)
        self.assertEqual(layer.crs().authid(), "EPSG:32630")

    def test_estimates_agree_with_exact(self):
        def mean_depth(method):
            layer = QgsVectorLayer(analyse(METHOD=method, PRECISION=12)["OUTPUT"], "r", "ogr")
            return [f["Visual Mean Depth"] for f in layer.getFeatures()]
        exact = mean_depth(EXACT)
        for method in (CPU, GPU):
            if method == GPU and os.environ.get("ENFILADE_NO_GPU"):
                continue
            for a, b in zip(exact, mean_depth(method)):
                self.assertAlmostEqual(a, b, delta=0.05 * a)

    def test_selected_features_only(self):
        boundary = rectangles((0, 0, 20, 20), (100, 0, 140, 20))
        QgsProject.instance().addMapLayer(boundary)
        everything = analyse(BOUNDARY=boundary)["CELLS"]
        boundary.selectByIds([next(boundary.getFeatures()).id()])
        selected = analyse(BOUNDARY=QgsProcessingFeatureSourceDefinition(boundary.id(), True))["CELLS"]
        QgsProject.instance().removeMapLayer(boundary.id())
        self.assertLess(selected, everything / 2)

    def test_other_layers_are_reprojected(self):
        obstacles = rectangles((19, -1, 21, 21))
        moved = processing.run("native:reprojectlayer", {
            "INPUT": obstacles, "TARGET_CRS": "EPSG:4326", "OUTPUT": "TEMPORARY_OUTPUT"})["OUTPUT"]
        self.assertAlmostEqual(analyse(OBSTACLES=moved)["CELLS"], analyse(OBSTACLES=obstacles)["CELLS"], delta=25)

    def test_result_is_styled_when_loaded(self):
        context = QgsProcessingContext()
        context.setProject(QgsProject.instance())
        with tempfile.TemporaryDirectory() as tmp:
            out = str(Path(tmp) / "result.gpkg")
            alg = QgsApplication.processingRegistry().createAlgorithmById("enfilade:vga")
            context.addLayerToLoadOnCompletion(out, QgsProcessingContext.LayerDetails("r", QgsProject.instance(), "OUTPUT"))
            _, ok = alg.run({
                "BOUNDARY": rectangles((0, 0, 40, 20)), "OBSTACLES": rectangles((19, -1, 21, 8)),
                "SPACING": 1, "RADIUS": 0, "MAX_DEPTH": 0, "METHOD": EXACT, "OUTPUT": out}, context, Feedback())
            self.assertTrue(ok)
            layer = QgsVectorLayer(out, "r", "ogr")
            context.layerToLoadOnCompletionDetails(out).postProcessor().postProcessLayer(layer, context, Feedback())
            self.assertIsInstance(layer.renderer(), QgsGraduatedSymbolRenderer)
            self.assertEqual(len(layer.renderer().ranges()), 12)
            colours = {r.symbol().color().name() for r in layer.renderer().ranges()}
            self.assertEqual(len(colours), 12)
            del layer

    def test_progress_reaches_the_end(self):
        feedback = Feedback()
        analyse(feedback)
        self.assertEqual(feedback.steps, sorted(feedback.steps))
        self.assertEqual(feedback.steps[-1], 100)

    def test_estimate(self):
        result = analyse(tool="enfilade:estimate", METHOD=GPU)
        self.assertEqual(result["CELLS"], analyse()["CELLS"])
        self.assertTrue(result["FITS"])
        self.assertIn("graph_gb", json.loads(result["DETAILS"]))


HH = "Visual Integration [HH]"


def columns(result, *names):
    """The named columns of a result, as lists in cell order; all column names if none are given."""
    layer = QgsVectorLayer(result["OUTPUT"], "r", "ogr")
    if not names:
        return layer.fields().names()
    return [[f[name] for f in layer.getFeatures()] for name in names]


class FakePrompt:
    """Stands in for the message bar: presses Stop at a given step."""

    def __init__(self, stop_at):
        self.stop_at = stop_at
        self.offered = []
        self.over = False
        self.step_done = self.run_over = self

    def emit(self, monitor):
        if self.offered and self.offered[-1] == monitor.step:
            self.over = True  # a second signal for the same step is run_over
            return
        self.offered.append(monitor.step)
        monitor.stop_requested = monitor.step >= self.stop_at


class Depths(unittest.TestCase):
    """On a long strip with a short sight distance, so there are many steps to take."""

    @staticmethod
    def strip(feedback=None, **changes):
        return analyse(feedback, **{
            "BOUNDARY": rectangles((0, 0, 300, 20)), "OBSTACLES": rectangles((50, 5, 60, 25)),
            "SPACING": 2, "RADIUS": 12, "METHOD": CPU, **changes})

    def test_saved_steps_equal_separate_runs(self):
        for method in (EXACT, CPU) if os.environ.get("ENFILADE_NO_GPU") else (EXACT, CPU, GPU):
            together = self.strip(METHOD=method, MAX_DEPTH=5, DEPTHS="2, 4")
            for depth in (2, 4):
                alone = self.strip(METHOD=method, MAX_DEPTH=depth)
                for name in (HH, "Visual Node Count", "Visual Entropy"):
                    self.assertEqual(columns(together, f"{name} [d={depth}]"), columns(alone, name), (method, name))

    def test_a_step_past_the_end_has_the_final_values(self):
        for method in (EXACT, CPU):
            result = analyse(METHOD=method, DEPTHS="50")
            saved, final = columns(result, "Visual Node Count [d=50]", "Visual Node Count")
            for a, b in zip(saved, final):
                self.assertAlmostEqual(a, b, delta=0.05 * b)

    def test_no_extra_columns_unless_asked(self):
        self.assertFalse([c for c in columns(self.strip(MAX_DEPTH=5)) if "[d=" in c])

    def test_bad_steps_are_explained(self):
        for text, message in (("2; 3", "whole numbers"), ("1, 3", "start at 2"), ("3, 9", "maximum is set to 5")):
            with self.assertRaisesRegex(QgsProcessingException, message):
                self.strip(MAX_DEPTH=5, DEPTHS=text)

    def test_warns_above_five_steps(self):
        def warned(**settings):
            feedback = Feedback()
            self.strip(feedback, **settings)
            return any("past about 5" in w for w in feedback.warnings)
        self.assertFalse(warned(MAX_DEPTH=5))
        self.assertTrue(warned(MAX_DEPTH=6))
        self.assertTrue(warned(MAX_DEPTH=0))
        self.assertTrue(warned(MAX_DEPTH=6, METHOD=EXACT))
        self.assertFalse(warned(MAX_DEPTH=0, RADIUS=0, METHOD=EXACT), "a whole building is fine")

    def test_edge_of_the_study_area(self):
        stopped = self.strip(MAX_DEPTH=0, STOP_AT_EDGE=True)
        step = stopped["DEPTH"]
        self.assertGreater(step, 3)
        feedback = Feedback()
        carried_on = self.strip(feedback, MAX_DEPTH=0)
        self.assertEqual(carried_on["DEPTH"], 0)
        self.assertTrue(any(f"from step {step}," in w for w in feedback.warnings), feedback.warnings)
        self.assertEqual(columns(carried_on, f"{HH} [d={step}]"), columns(stopped, HH))

    def test_methods_agree_when_there_is_no_limit(self):
        for method in (CPU,) if os.environ.get("ENFILADE_NO_GPU") else (CPU, GPU):
            exact, estimate = (columns(self.strip(MAX_DEPTH=0, METHOD=m, PRECISION=12), "Visual Mean Depth")[0]
                               for m in (EXACT, method))
            for a, b in zip(exact, estimate):
                self.assertAlmostEqual(a, b, delta=0.05 * a)

    def test_stopping_by_hand(self):
        from enfilade.steps import StepMonitor
        StepMonitor.prompt = FakePrompt(stop_at=7)
        try:
            result = self.strip(MAX_DEPTH=0, DEPTHS="3, 90")
            self.assertEqual(StepMonitor.prompt.offered, [5, 6, 7])
            self.assertTrue(StepMonitor.prompt.over)
        finally:
            StepMonitor.prompt = None
        self.assertEqual(result["DEPTH"], 7)
        self.assertEqual(columns(result, HH), columns(self.strip(MAX_DEPTH=7), HH))
        self.assertIn(f"{HH} [d=3]", columns(result))
        self.assertNotIn(f"{HH} [d=90]", columns(result))

    def test_cancelling_an_estimate(self):
        class CancelAtStepFour(Feedback):
            def setProgressText(self, text):  # noqa: N802
                if text.startswith("Step 4:"):
                    self.cancel()
        self.assertNotIn("CELLS", self.strip(CancelAtStepFour(), MAX_DEPTH=0))

    def test_each_step_gets_a_style(self):
        from enfilade import pipeline, style
        result = self.strip(MAX_DEPTH=5, DEPTHS="2, 3")
        layer = QgsVectorLayer(result["OUTPUT"], "r", "ogr")
        names = [HH] + [pipeline.depth_column(m, d) for d in (2, 3) for m in pipeline.DEPTH_MEASURES]
        arrays = {n: np.array(columns(result, n)[0]) for n in names}
        style.apply_all(layer, style.views(arrays, depth=5), 2)
        manager = layer.styleManager()
        self.assertEqual(sorted(manager.styles()), ["2 steps", "3 steps", "5 steps"])
        self.assertEqual(manager.currentStyle(), "5 steps")
        for name, field in (("2 steps", f"{HH} [d=2]"), ("5 steps", HH)):
            manager.setCurrentStyle(name)
            self.assertEqual(layer.renderer().classAttribute(), field)


class Problems(unittest.TestCase):
    def assert_fails(self, message, **changes):
        with self.assertRaisesRegex(QgsProcessingException, message):
            analyse(**changes)

    def test_degrees(self):
        layer = QgsVectorLayer("Polygon?crs=EPSG:4326", "deg", "memory")
        f = QgsFeature()
        f.setGeometry(QgsGeometry.fromRect(QgsRectangle(0, 50, 1, 51)))
        layer.dataProvider().addFeatures([f])
        self.assert_fails("in degrees", BOUNDARY=layer)

    def test_feet(self):
        self.assert_fails("isn't in metres", BOUNDARY=rectangles((0, 0, 40, 20), crs="EPSG:2263"))

    def test_no_overlap_with_open_space(self):
        self.assert_fails("No grid cells", OBSTACLES=rectangles((-5, -5, 50, 50)))

    def test_coarse_grid_warns(self):
        feedback = Feedback()
        analyse(feedback, SPACING=5)
        self.assertTrue(any("smaller grid spacing" in w for w in feedback.warnings), feedback.warnings)

    def test_cuda_missing(self):
        import vga_core
        try:
            vga_core.HyperBall.check("cuda")
        except RuntimeError:
            self.assert_fails("CUDA method isn't available", METHOD=CUDA)
        else:
            self.skipTest("this engine has CUDA")


if __name__ == "__main__":
    print("QGIS", Qgis.QGIS_VERSION, "Python", sys.version.split()[0])
    outcome = unittest.main(exit=False, verbosity=1).result
    sys.stdout.flush()
    os._exit(0 if outcome.wasSuccessful() else 1)  # skip QGIS's fragile interpreter shutdown
