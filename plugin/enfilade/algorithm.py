"""The Processing tools: Visibility graph analysis, and Estimate size and run time."""
import json

from qgis.core import (
    QgsProcessing,
    QgsProcessingAlgorithm,
    QgsProcessingException,
    QgsProcessingOutputBoolean,
    QgsProcessingOutputNumber,
    QgsProcessingOutputString,
    QgsProcessingParameterBoolean,
    QgsProcessingParameterDefinition,
    QgsProcessingParameterDistance,
    QgsProcessingParameterEnum,
    QgsProcessingParameterFeatureSource,
    QgsProcessingParameterNumber,
    QgsProcessingParameterString,
    QgsProcessingParameterVectorDestination,
)

from . import estimate, pipeline, steps, style

# Order is part of the interface: METHOD is stored as an index into these
BACKENDS = ["exact", "cpu", "wgpu", "cuda"]
METHODS = [
    "Exact (best up to about 100,000 cells)",
    "Estimate on the CPU",
    "Estimate on the GPU",
    "Estimate on the GPU with NVIDIA CUDA (needs a CUDA build)",
]
GUIDE_URL = "https://github.com/stiege/enfilade/blob/main/docs/GUIDE.md"


def load_engine():
    try:
        import vga_core
    except ImportError as e:
        raise QgsProcessingException(
            f"Enfilade's engine could not be loaded ({e}). Install the plugin build made for this computer."
        ) from e
    return vga_core


class EnfiladeAlgorithm(QgsProcessingAlgorithm):
    """Inputs and settings shared by both tools."""

    BOUNDARY = "BOUNDARY"
    OBSTACLES = "OBSTACLES"
    EXTRA_OBSTACLES = "EXTRA_OBSTACLES"
    SPACING = "SPACING"
    RADIUS = "RADIUS"
    MAX_DEPTH = "MAX_DEPTH"
    METHOD = "METHOD"
    PRECISION = "PRECISION"

    def createInstance(self):  # noqa: N802
        return type(self)()

    def group(self):
        return "Space syntax"

    def groupId(self):  # noqa: N802
        return "spacesyntax"

    def helpUrl(self):  # noqa: N802
        return GUIDE_URL

    def icon(self):
        return self.provider().icon() if self.provider() else super().icon()

    def _add(self, parameter, tooltip, advanced=False):
        parameter.setHelp(tooltip)
        if advanced:
            parameter.setFlags(parameter.flags() | QgsProcessingParameterDefinition.FlagAdvanced)
        self.addParameter(parameter)

    def initAlgorithm(self, config=None):  # noqa: N802
        polygons = [QgsProcessing.TypeVectorPolygon]
        self._add(
            QgsProcessingParameterFeatureSource(self.BOUNDARY, "Study area", polygons),
            "Cells are placed inside these polygons: a district, or the floor of a building. "
            "Must be in a projected CRS in metres.")
        self._add(
            QgsProcessingParameterFeatureSource(self.OBSTACLES, "Obstacles", polygons),
            "Polygons that block sight and movement: building footprints, or walls indoors.")
        self._add(
            QgsProcessingParameterFeatureSource(
                self.EXTRA_OBSTACLES, "More obstacles", polygons, optional=True),
            "A second layer that also blocks sight and movement, such as trees or furniture.")
        self._add(
            QgsProcessingParameterDistance(
                self.SPACING, "Grid spacing", 5.0, self.BOUNDARY, minValue=0.01),
            "Distance between cells. Try 5 m for a city, 1 to 2 m for a neighbourhood and "
            "0.25 to 0.5 m indoors.")
        self._add(
            QgsProcessingParameterDistance(
                self.RADIUS, "Maximum sight distance (0 for no limit)", 150.0, self.BOUNDARY, minValue=0.0),
            "How far each cell can see. 150 m or more suits a city. Use 0 indoors.")
        self._add(
            QgsProcessingParameterNumber(
                self.MAX_DEPTH, "Maximum visual steps (0 for no limit)",
                QgsProcessingParameterNumber.Integer, 3, minValue=0),
            "How many turns away from each cell to look: 1 is what it sees directly. 3 to 5 suits part of a "
            "city; beyond that, results increasingly describe the edge of the study area. Use 0 for a whole "
            "building.")
        self._add_depth_parameters()
        self._add(
            QgsProcessingParameterEnum(self.METHOD, "Method", METHODS, defaultValue=BACKENDS.index("wgpu")),
            "Exact searches from every cell; use it for buildings and small areas, where estimated "
            "integration can be over 20% off. The estimates scale to millions of cells, with mean depth usually "
            "within 1% at the default precision. The GPU method has been run on NVIDIA and Apple graphics; "
            "others should work.")
        self._add(
            QgsProcessingParameterNumber(
                self.PRECISION, "Estimate precision", QgsProcessingParameterNumber.Integer, 10,
                minValue=4, maxValue=16),
            "Used by the estimate methods only. Each step up doubles the memory. 10 gives about 3% error "
            "on node counts; 12 gives about 1.6%.", advanced=True)

    def _add_depth_parameters(self):
        """Settings that belong next to the maximum number of steps."""

    def _settings(self, parameters, context, **extra):
        return pipeline.Settings(
            spacing=self.parameterAsDouble(parameters, self.SPACING, context),
            radius=self.parameterAsDouble(parameters, self.RADIUS, context),
            max_depth=self.parameterAsInt(parameters, self.MAX_DEPTH, context),
            precision=self.parameterAsInt(parameters, self.PRECISION, context),
            backend=BACKENDS[self.parameterAsEnum(parameters, self.METHOD, context)],
            **extra,
        )

    def _grid(self, engine, parameters, context, feedback):
        boundary = self.parameterAsSource(parameters, self.BOUNDARY, context)
        if boundary is None:
            raise QgsProcessingException(self.invalidSourceError(parameters, self.BOUNDARY))
        obstacles = self.parameterAsSource(parameters, self.OBSTACLES, context)
        if obstacles is None:
            raise QgsProcessingException(self.invalidSourceError(parameters, self.OBSTACLES))
        extra = self.parameterAsSource(parameters, self.EXTRA_OBSTACLES, context)
        spacing = self.parameterAsDouble(parameters, self.SPACING, context)
        return pipeline.build_grid(engine, (boundary, obstacles, extra), spacing, feedback)


class VisibilityGraphAnalysis(EnfiladeAlgorithm):
    DEPTHS = "DEPTHS"
    STOP_AT_EDGE = "STOP_AT_EDGE"
    CLUSTERING = "CLUSTERING"
    OUTPUT = "OUTPUT"

    def name(self):
        return "vga"

    def displayName(self):  # noqa: N802
        return "Visibility graph analysis"

    def tags(self):
        return ["vga", "space syntax", "visibility", "isovist", "integration", "connectivity", "depthmapx"]

    def shortHelpString(self):  # noqa: N802
        return (
            "Measures how visible and how central every place is, following depthmapX.\n\n"
            "Places a grid of cells inside the study area and outside the obstacles, finds which cells can "
            "see each other, and computes the space syntax measures for each one: connectivity, mean depth, "
            "integration, control and entropy.\n\n"
            "The result is a point layer, coloured by visual integration. Bright cells can reach the rest "
            "of the area in the fewest visual steps.\n\n"
            "For a building, use a small grid spacing, set both limits to 0 and choose the exact method. "
            "The defaults suit a city.\n\n"
            "To compare local and wider views, save several steps from one run. Each gets its own columns "
            "and its own style: right-click the layer and choose Styles to switch.\n\n"
            "For part of a city, keep to about 5 steps. Beyond that, results increasingly describe the edge "
            "of the study area. Help explains why.\n\n"
            "For a large area, run Estimate size and run time first."
        )

    def _add_depth_parameters(self):
        self._add(
            QgsProcessingParameterString(self.DEPTHS, "Also save results at these steps", optional=True),
            "For example 2, 3, 5. They come from the same run, so they take almost no extra time. Each step "
            "adds 8 columns, named like Visual Integration [HH] [d=3], and a layer style to switch to.")

    def initAlgorithm(self, config=None):  # noqa: N802
        super().initAlgorithm(config)
        self._add(
            QgsProcessingParameterBoolean(
                self.STOP_AT_EDGE, "Stop once extra steps add little", False),
            "For the estimate methods, with a high limit or none. Stops when a typical cell has reached most of "
            "what it can in the study area. Meant for batch runs; otherwise QGIS shows a button to stop.",
            advanced=True)
        self._add(
            QgsProcessingParameterBoolean(self.CLUSTERING, "Compute clustering coefficient", False),
            "How much a cell's neighbours also see each other. Slow when cells see many others.", advanced=True)
        self._add(
            QgsProcessingParameterVectorDestination(
                self.OUTPUT, "Visibility graph analysis", QgsProcessing.TypeVectorPoint),
            "A GeoPackage with one point for each cell.")
        self.addOutput(QgsProcessingOutputNumber("CELLS", "Number of cells"))
        self.addOutput(QgsProcessingOutputNumber("EDGES", "Number of sightlines"))

        self.addOutput(QgsProcessingOutputNumber("DEPTH", "Visual steps in the main result (0 for no limit)"))

    def _depths(self, parameters, context):
        return steps.parse_depths(
            self.parameterAsString(parameters, self.DEPTHS, context),
            self.parameterAsInt(parameters, self.MAX_DEPTH, context))

    def checkParameterValues(self, parameters, context):  # noqa: N802
        try:
            self._depths(parameters, context)
        except ValueError as e:
            return False, str(e)
        return super().checkParameterValues(parameters, context)

    def processAlgorithm(self, parameters, context, feedback):  # noqa: N802
        engine = load_engine()
        settings = self._settings(
            parameters, context,
            depths=tuple(self._depths(parameters, context)),
            stop_at_edge=self.parameterAsBool(parameters, self.STOP_AT_EDGE, context),
            clustering=self.parameterAsBool(parameters, self.CLUSTERING, context))
        output = self.parameterAsOutputLayer(parameters, self.OUTPUT, context)
        grid = self._grid(engine, parameters, context, feedback)
        if feedback.isCanceled():
            return {}
        stats = pipeline.run(engine, grid, settings, output, feedback)
        if stats is None:
            return {}
        views = style.views(stats["arrays"], stats["depth"], stats["edge_step"])
        if views and context.willLoadLayerOnCompletion(output):
            context.layerToLoadOnCompletionDetails(output).setPostProcessor(
                style.ResultStyler.create(views, settings.spacing))
        return {
            self.OUTPUT: output, "CELLS": stats["cells"], "EDGES": stats["edges"], "DEPTH": stats["depth"],
        }


class EstimateRun(EnfiladeAlgorithm):
    def name(self):
        return "estimate"

    def displayName(self):  # noqa: N802
        return "Estimate size and run time"

    def tags(self):
        return ["vga", "space syntax", "visibility", "memory", "time"]

    def shortHelpString(self):  # noqa: N802
        return (
            "Checks whether a visibility graph analysis will fit on this computer, without running it.\n\n"
            "Give it the settings you plan to use. It counts the cells exactly, predicts the memory, disk "
            "space and time, and writes them to the log.\n\n"
            "Times are for two computers they were measured on, as a guide."
        )

    def initAlgorithm(self, config=None):  # noqa: N802
        super().initAlgorithm(config)
        self.addOutput(QgsProcessingOutputNumber("CELLS", "Number of cells"))
        self.addOutput(QgsProcessingOutputBoolean("FITS", "Fits on this computer"))
        self.addOutput(QgsProcessingOutputString("DETAILS", "Full estimate (JSON)"))

    def processAlgorithm(self, parameters, context, feedback):  # noqa: N802
        engine = load_engine()
        settings = self._settings(parameters, context)
        result = estimate.estimate(self._grid(engine, parameters, context, feedback), settings)
        for line in estimate.report(result, settings.backend):
            feedback.pushInfo(line)
        for problem in result["problems"]:
            feedback.pushWarning(problem)
        feedback.pushInfo("This should fit." if result["fits"] else "This won't fit.")
        return {"CELLS": result["cells"], "FITS": result["fits"], "DETAILS": json.dumps(result)}
