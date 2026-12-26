from qgis.core import QgsApplication

from .provider import EnfiladeProvider
from .steps import StepMonitor


class EnfiladePlugin:
    def __init__(self, iface):
        self.iface = iface
        self.provider = None

    def initProcessing(self):  # noqa: N802
        self.provider = EnfiladeProvider()
        QgsApplication.processingRegistry().addProvider(self.provider)

    def initGui(self):  # noqa: N802
        from .prompt import StopPrompt

        self.initProcessing()
        StepMonitor.prompt = StopPrompt(self.iface)

    def unload(self):
        if StepMonitor.prompt is not None:
            StepMonitor.prompt.deleteLater()
            StepMonitor.prompt = None
        if self.provider is not None:
            QgsApplication.processingRegistry().removeProvider(self.provider)
            self.provider = None
