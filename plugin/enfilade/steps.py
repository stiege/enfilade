"""How far a run looks: warnings about going too deep, and stopping it on the way.

The reasons behind the numbers and the rule are in docs/DEPTH.md.
"""
import re

RELIABLE_STEPS = 5  # beyond this, results increasingly describe the study area's edge
WHY_URL = "https://github.com/stiege/enfilade/blob/main/docs/DEPTH.md"


def parse_depths(text, max_depth):
    """The steps to save as a sorted list, from e.g. "2, 3, 5". Raises ValueError."""
    text = (text or "").strip()
    if not text:
        return []
    if not re.fullmatch(r"\d+(\s*,\s*\d+)*", text, re.ASCII):
        raise ValueError("Give the steps to save as whole numbers with commas, such as 2, 3, 5.")
    depths = sorted({int(d) for d in text.split(",")})
    if depths[0] < 2:
        raise ValueError("Steps to save start at 2. One step is what a cell sees directly: Connectivity.")
    if 0 < max_depth < depths[-1]:
        raise ValueError(f"Can't save step {depths[-1]}: the maximum is set to {max_depth} visual steps.")
    return depths


def depth_warning(settings):
    """A warning if the run is set to look further than is usually meaningful, else None."""
    whole_building = settings.backend == "exact" and settings.radius <= 0 and settings.max_depth <= 0
    if whole_building or 0 < settings.max_depth <= RELIABLE_STEPS:
        return None
    limit = f"{settings.max_depth} visual steps" if settings.max_depth > 0 else "No limit on visual steps"
    return (
        f"{limit}: past about {RELIABLE_STEPS}, results for part of a city increasingly describe the size and "
        f"outline of the study area instead of the place itself. Why: {WHY_URL}"
    )


class StepMonitor:
    """Follows an estimate step by step: reports progress, says when extra steps stop adding
    much (the engine's edge rule), and stops the run if asked. The engine calls it after every step, on the run's thread."""

    prompt = None  # the plugin's StopPrompt, when QGIS has a window

    def __init__(self, settings, feedback):
        self.settings = settings
        self.feedback = feedback
        self.step = 0
        self.edge_step = None
        self.stop_requested = False

    def __call__(self, step, reach, edge_step):
        self.step = step
        self.feedback.setProgressText(f"Step {step}: a typical cell has reached {reach:.0%} of the area")
        done = step / self.settings.max_depth if self.settings.max_depth > 0 else reach
        self.feedback.setProgress(40 + 50 * min(done, 1.0))
        if edge_step is not None and self.edge_step is None:
            self.edge_step = edge_step
            self.feedback.pushWarning(self._edge_warning())
        if self.prompt is not None and step >= RELIABLE_STEPS and step != self.settings.max_depth:
            self.prompt.step_done.emit(self)
        return self.stop_requested or self.feedback.isCanceled()

    def _edge_warning(self):
        outcome = (
            f"Stopping: the results are for step {self.edge_step}." if self.settings.stop_at_edge
            else f"Carrying on, and saving step {self.edge_step} as well."
        )
        return (
            f"Extra steps now add little: from step {self.edge_step}, a typical cell has already reached most of "
            f"what it can in this study area. {outcome}"
        )

    @property
    def stopped(self):
        return self.stop_requested or (self.settings.stop_at_edge and self.edge_step is not None)

    @property
    def keeps(self):
        """The step whose results a stop would keep."""
        return self.edge_step or self.step

    def finished(self):
        if self.prompt is not None:
            self.prompt.run_over.emit(self)
