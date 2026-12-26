import os

from qgis.core import QgsProcessingProvider
from qgis.PyQt.QtGui import QIcon

from .algorithm import EstimateRun, VisibilityGraphAnalysis


class EnfiladeProvider(QgsProcessingProvider):
    def loadAlgorithms(self):  # noqa: N802
        self.addAlgorithm(VisibilityGraphAnalysis())
        self.addAlgorithm(EstimateRun())

    def id(self):
        return "enfilade"

    def name(self):
        return "Enfilade"

    def longName(self):  # noqa: N802
        return "Enfilade: visibility graph analysis"

    def icon(self):
        return QIcon(os.path.join(os.path.dirname(__file__), "icon.png"))

    # The engine writes GeoPackages itself, so that's the only output format

    def supportedOutputVectorLayerExtensions(self):  # noqa: N802
        return ["gpkg"]

    def defaultVectorFileExtension(self, hasGeometry=True):  # noqa: N802, N803
        return "gpkg"

    def supportsNonFileBasedOutput(self):  # noqa: N802
        return False
