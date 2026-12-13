import ast
import inspect
import textwrap

import torch
from lightning import LightningModule, Trainer


def orchestration_calls(method):
    """Return calls from an orchestration method and reject hidden logic."""
    source = textwrap.dedent(inspect.getsource(method))
    function = ast.parse(source).body[0]
    calls = []
    for statement in function.body:
        if not isinstance(statement, ast.Expr) or not isinstance(
            statement.value, ast.Call
        ):
            raise AssertionError("Orchestration methods may only contain calls.")
        called_method = statement.value.func
        if (
            not isinstance(called_method, ast.Attribute)
            or not isinstance(called_method.value, ast.Name)
            or called_method.value.id != "self"
        ):
            raise AssertionError("Orchestration calls must target private methods.")
        calls.append(called_method.attr)
    return tuple(calls)


def same_bound_method(left, right):
    return getattr(left, "__self__", None) is getattr(
        right, "__self__", None
    ) and getattr(left, "__func__", left) is getattr(right, "__func__", right)


class CaptureExperiment:
    def __init__(self):
        self.histograms = []
        self.images = []

    def add_histogram(self, tag, values, step):
        self.histograms.append((tag, values.detach().clone(), step))

    def add_image(self, tag, image, step, dataformats=None):
        self.images.append((tag, image.detach().clone(), step, dataformats))


class CaptureLogger:
    def __init__(self):
        self.experiment = CaptureExperiment()


class CaptureLightningModule(torch.nn.Module):
    def __init__(self, **modules):
        super().__init__()
        self.global_step = 0
        self.logger = CaptureLogger()
        self.logged = []
        for name, module in modules.items():
            self.add_module(name, module)

    def log(self, tag, value):
        if torch.is_tensor(value):
            value = value.detach().float().cpu()
        self.logged.append((tag, value))

    @property
    def logged_tags(self):
        return [tag for tag, _ in self.logged]

    def logged_value(self, tag):
        for logged_tag, value in reversed(self.logged):
            if logged_tag == tag:
                return value
        raise KeyError(tag)


class NoExperimentLightningModule(CaptureLightningModule):
    def __init__(self, **modules):
        super().__init__(**modules)
        self.logger = None


class TrainerStub:
    def __init__(self, global_step=0):
        self.global_step = global_step


class RecordingLightningModule(LightningModule):
    """Exercise installed monitor hooks without starting a training loop."""

    def __init__(self, **modules: torch.nn.Module) -> None:
        super().__init__()
        self.logged: list[tuple[str, torch.Tensor]] = []
        for name, module in modules.items():
            self.add_module(name, module)
        self.trainer = Trainer(
            accelerator="cpu",
            devices=1,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            max_epochs=0,
        )

    def log(self, name: str, value: object, *args: object, **kwargs: object) -> None:
        if not isinstance(value, (torch.Tensor, float, int)):
            raise TypeError(f"Expected a numerical monitor value for {name}")
        self.logged.append((name, torch.as_tensor(value).detach().clone()))

    @property
    def logged_tags(self) -> list[str]:
        return [name for name, _ in self.logged]

    @staticmethod
    def forward_hook_ids(module: torch.nn.Module) -> tuple[int, ...]:
        """Snapshot registered hook IDs without retaining bound callbacks."""
        return tuple(vars(module)["_forward_hooks"])
