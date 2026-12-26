"""A bar in the QGIS window that offers to stop a deep run early and keep its results."""
from qgis.core import Qgis
from qgis.PyQt.QtCore import QObject, QUrl, pyqtSignal
from qgis.PyQt.QtGui import QDesktopServices
from qgis.PyQt.QtWidgets import QPushButton

from .steps import RELIABLE_STEPS, WHY_URL


class StopPrompt(QObject):
    """Lives on the main thread; runs reach it through its signals, each carrying a StepMonitor."""

    step_done = pyqtSignal(object)
    run_over = pyqtSignal(object)

    def __init__(self, iface):
        super().__init__(iface.mainWindow())
        self.bar = iface.messageBar()
        self.monitor = None  # the run the bar is about
        self.item = None  # None once closed, by us or by the user
        self.stop_button = None
        self.step_done.connect(self._on_step)
        self.run_over.connect(self._on_run_over)

    def _on_step(self, monitor):
        if monitor.stop_requested:
            return
        if monitor is not self.monitor:
            self._close()
            self._open(monitor)
        if self.item is not None:
            self.item.setText(self._text(monitor))
            # Until extra steps add little, a stop keeps the step being worked on when it's pressed
            self.stop_button.setText("Stop now" if monitor.edge_step is None else f"Stop and keep step {monitor.edge_step}")

    def _on_run_over(self, monitor):
        if monitor is self.monitor:
            self._close()

    @staticmethod
    def _text(monitor):
        if monitor.edge_step is not None:
            return f"Step {monitor.step}. Extra steps now add little."
        return (f"Step {monitor.step}. Past about {RELIABLE_STEPS}, results increasingly describe the study area's "
                "outline.")

    def _open(self, monitor):
        self.monitor = monitor
        self.item = self.bar.createMessage("Enfilade", self._text(monitor))
        self.item.destroyed.connect(self._on_item_gone)
        self.stop_button = QPushButton("")
        self.stop_button.clicked.connect(lambda: self._stop(monitor))
        why_button = QPushButton("Why?")
        why_button.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(WHY_URL)))
        self.item.layout().addWidget(self.stop_button)
        self.item.layout().addWidget(why_button)
        self.bar.pushWidget(self.item, Qgis.Warning)

    def _stop(self, monitor):
        monitor.stop_requested = True
        self._close()

    def _on_item_gone(self):
        self.item = None

    def _close(self):
        if self.item is not None:
            item, self.item = self.item, None
            item.destroyed.disconnect(self._on_item_gone)
            self.bar.popWidget(item)
