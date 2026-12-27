from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING

import torch

from emperor.layers._monitoring.callbacks._hooks import LayerMonitorCallback
from emperor.layers._monitoring.diagnostics import (
    LayerSignal,
    _LayerActivationTrackingContext,
    _LayerDropoutTrackingContext,
    _LayerGateTrackingContext,
    _LayerNormTrackingContext,
    _LayerResidualTrackingContext,
)

if TYPE_CHECKING:
    from lightning import LightningModule
    from torch import Tensor
    from torch.nn import Module

    from emperor.layers._layer import Layer


class LayerControllerMonitorCallback(LayerMonitorCallback):
    def __init__(self, log_every_n_steps: int = 100) -> None:
        super().__init__(log_every_n_steps)
        self._hooked_gate_model_ids: set[int] = set()

    def _attach(self, pl_module: LightningModule) -> None:
        from emperor.layers._layer import Layer

        for module_name, layer in pl_module.named_modules():
            if not isinstance(layer, Layer):
                continue
            self.__attach_gate_hook(module_name, layer, pl_module)
            self.__attach_dropout_hook(module_name, layer, pl_module)
            self.__attach_layer_norm_hook(module_name, layer, pl_module)
            self.__wrap_activation(module_name, layer, pl_module)
            self.__attach_residual_hook(module_name, layer, pl_module)

    def __attach_gate_hook(
        self,
        module_name: str,
        layer: Layer,
        pl_module: LightningModule,
    ) -> None:
        postprocessing = layer.pipeline.postprocessing
        gate = getattr(postprocessing, "gate", None)
        gate_model = getattr(gate, "model", None)
        if gate_model is None or id(gate_model) in self._hooked_gate_model_ids:
            return
        self._hooked_gate_model_ids.add(id(gate_model))
        self._hooks.append(
            gate_model.register_forward_hook(
                partial(self.__log_gate_output, module_name, layer, pl_module)
            )
        )

        if gate is not None and getattr(gate, "uses_source", False):
            self._hooks.append(
                gate.register_forward_hook(
                    partial(self.__log_composition_norm, module_name, pl_module)
                )
            )

    def __log_composition_norm(
        self,
        module_name: str,
        pl_module: LightningModule,
        _gate: Module,
        inputs: tuple[object, ...],
        output: object,
    ) -> None:
        if not self._should_sample(pl_module) or not inputs:
            return
        current = inputs[0]
        if torch.is_tensor(current) and torch.is_tensor(output):
            ratio = LayerSignal(output.detach().float()).norm_ratio(
                current.detach().float()
            )
            pl_module.log(f"{module_name}/gate/output_to_value_norm", ratio)

    def __attach_dropout_hook(
        self,
        module_name: str,
        layer: Layer,
        pl_module: LightningModule,
    ) -> None:
        postprocessing = layer.pipeline.postprocessing
        dropout_module = getattr(postprocessing, "dropout", None)
        if dropout_module is not None:
            self._hooks.append(
                dropout_module.register_forward_hook(
                    partial(self.__log_dropout_output, module_name, pl_module)
                )
            )

    def __attach_layer_norm_hook(
        self,
        module_name: str,
        layer: Layer,
        pl_module: LightningModule,
    ) -> None:
        normalization = layer.pipeline.normalization
        layer_norm_module = getattr(normalization, "module", None)
        if layer_norm_module is not None:
            self._hooks.append(
                layer_norm_module.register_forward_hook(
                    partial(self.__log_layer_norm_output, module_name, pl_module)
                )
            )

    def __log_gate_output(
        self,
        module_name: str,
        layer: Layer,
        pl_module: LightningModule,
        _gate_model: Module,
        _inputs: tuple[object, ...],
        output: object,
    ) -> None:
        if not self._should_sample(pl_module):
            return
        raw_gate_values = self.hidden_tensor(output)
        if raw_gate_values is None:
            return
        detached_values = raw_gate_values.detach().float()
        effective_values = self.__effective_layer_gate_values(
            layer,
            detached_values,
        )
        gate = layer.pipeline.postprocessing.gate
        parallel = getattr(gate, "uses_source", False)
        context = _LayerGateTrackingContext(
            pl_module=pl_module,
            module_name=module_name,
            raw_values=detached_values,
            effective_values=effective_values,
            parallel=parallel,
        )
        self.__track_gate_diagnostics(context)
        if parallel and effective_values is not None:
            for name, value in (
                LayerSignal(effective_values).composition_metrics(gate).items()
            ):
                pl_module.log(f"{module_name}/gate/{name}", value)

    def __track_gate_diagnostics(
        self,
        context: _LayerGateTrackingContext,
    ) -> None:
        self.__track_raw_gate_mean(context)
        self.__track_raw_gate_variance(context)
        self.__track_raw_gate_positive_fraction(context)
        self.__track_raw_gate_saturation_fraction(context)
        self.__track_effective_gate_mean(context)
        self.__track_effective_gate_variance(context)
        self.__track_effective_gate_positive_fraction(context)
        self.__track_effective_gate_saturation_fraction(context)

    @staticmethod
    def __track_raw_gate_mean(context: _LayerGateTrackingContext) -> None:
        context.pl_module.log(
            f"{context.module_name}/gate/output_mean",
            context.raw_values.mean(),
        )

    @staticmethod
    def __track_raw_gate_variance(context: _LayerGateTrackingContext) -> None:
        context.pl_module.log(
            f"{context.module_name}/gate/output_var",
            context.raw_values.var(unbiased=False),
        )

    @staticmethod
    def __track_raw_gate_positive_fraction(
        context: _LayerGateTrackingContext,
    ) -> None:
        context.pl_module.log(
            f"{context.module_name}/gate/positive_fraction",
            (context.raw_values > 0).float().mean(),
        )

    @staticmethod
    def __track_raw_gate_saturation_fraction(
        context: _LayerGateTrackingContext,
    ) -> None:
        if context.parallel:
            return
        context.pl_module.log(
            f"{context.module_name}/gate/saturation_fraction",
            LayerSignal(context.raw_values).signed_saturation_fraction(),
        )

    @staticmethod
    def __effective_layer_gate_values(
        layer: Layer,
        raw_gate_values: Tensor,
    ) -> Tensor | None:
        postprocessing = layer.pipeline.postprocessing
        gate = getattr(postprocessing, "gate", None)
        if gate is None or not hasattr(gate, "effective_values"):
            return raw_gate_values
        return gate.effective_values(raw_gate_values)

    @staticmethod
    def __track_effective_gate_mean(context: _LayerGateTrackingContext) -> None:
        if context.effective_values is None:
            return
        context.pl_module.log(
            f"{context.module_name}/gate/effective_mean",
            context.effective_values.mean(),
        )

    @staticmethod
    def __track_effective_gate_variance(context: _LayerGateTrackingContext) -> None:
        if context.effective_values is None:
            return
        context.pl_module.log(
            f"{context.module_name}/gate/effective_var",
            context.effective_values.var(unbiased=False),
        )

    @staticmethod
    def __track_effective_gate_positive_fraction(
        context: _LayerGateTrackingContext,
    ) -> None:
        if context.effective_values is None:
            return
        context.pl_module.log(
            f"{context.module_name}/gate/effective_positive_fraction",
            (context.effective_values > 0).float().mean(),
        )

    @staticmethod
    def __track_effective_gate_saturation_fraction(
        context: _LayerGateTrackingContext,
    ) -> None:
        if context.parallel:
            return
        if context.effective_values is None:
            return
        context.pl_module.log(
            f"{context.module_name}/gate/effective_saturation_fraction",
            LayerSignal(context.effective_values).gate_saturation_fraction(),
        )

    def __log_dropout_output(
        self,
        module_name: str,
        pl_module: LightningModule,
        _dropout_module: Module,
        inputs: tuple[object, ...],
        output: object,
    ) -> None:
        observed_values = self.__capture_sampled_input_output(pl_module, inputs, output)
        if observed_values is None:
            return
        input_values, output_values = observed_values
        context = _LayerDropoutTrackingContext(
            pl_module=pl_module,
            module_name=module_name,
            input_values=input_values,
            output_values=output_values,
        )
        self.__track_dropout_diagnostics(context)

    def __capture_sampled_input_output(
        self,
        pl_module: LightningModule,
        inputs: tuple[object, ...],
        output: object,
    ) -> tuple[Tensor, Tensor] | None:
        if not self._should_sample(pl_module):
            return None
        if not inputs or not torch.is_tensor(inputs[0]) or not torch.is_tensor(output):
            return None
        return inputs[0].detach().float(), output.detach().float()

    def __track_dropout_diagnostics(
        self,
        context: _LayerDropoutTrackingContext,
    ) -> None:
        self.__track_dropout_zero_fraction(context)
        self.__track_dropped_nonzero_fraction(context)

    @staticmethod
    def __track_dropout_zero_fraction(
        context: _LayerDropoutTrackingContext,
    ) -> None:
        context.pl_module.log(
            f"{context.module_name}/dropout/zero_fraction",
            (context.output_values == 0.0).float().mean(),
        )

    @staticmethod
    def __track_dropped_nonzero_fraction(
        context: _LayerDropoutTrackingContext,
    ) -> None:
        fraction = context.dropped_nonzero_fraction()
        if fraction is None:
            return
        context.pl_module.log(
            f"{context.module_name}/dropout/dropped_nonzero_fraction",
            fraction,
        )

    def __log_layer_norm_output(
        self,
        module_name: str,
        pl_module: LightningModule,
        _layer_norm: Module,
        inputs: tuple[object, ...],
        output: object,
    ) -> None:
        observed_values = self.__capture_sampled_input_output(pl_module, inputs, output)
        if observed_values is None:
            return
        input_values, output_values = observed_values
        context = _LayerNormTrackingContext(
            pl_module=pl_module,
            module_name=module_name,
            input_values=input_values,
            output_values=output_values,
        )
        self.__track_layer_norm_diagnostics(context)

    def __track_layer_norm_diagnostics(
        self,
        context: _LayerNormTrackingContext,
    ) -> None:
        self.__track_layer_norm_output_mean(context)
        self.__track_layer_norm_output_variance(context)
        self.__track_layer_norm_relative_delta_norm(context)

    @staticmethod
    def __track_layer_norm_output_mean(context: _LayerNormTrackingContext) -> None:
        context.pl_module.log(
            f"{context.module_name}/layer_norm/output_mean",
            context.output_values.mean(),
        )

    @staticmethod
    def __track_layer_norm_output_variance(
        context: _LayerNormTrackingContext,
    ) -> None:
        context.pl_module.log(
            f"{context.module_name}/layer_norm/output_var",
            context.output_values.var(unbiased=False),
        )

    @staticmethod
    def __track_layer_norm_relative_delta_norm(
        context: _LayerNormTrackingContext,
    ) -> None:
        if context.input_values.shape != context.output_values.shape:
            return
        output_delta = context.output_values - context.input_values
        context.pl_module.log(
            f"{context.module_name}/layer_norm/relative_delta_norm",
            LayerSignal(output_delta).norm_ratio(context.input_values),
        )

    def __wrap_activation(
        self,
        module_name: str,
        layer: Layer,
        pl_module: LightningModule,
    ) -> None:
        from emperor.layers._options import ActivationOptions

        postprocessing = layer.pipeline.postprocessing
        activation = getattr(postprocessing, "activation_function", None)
        if activation in (None, ActivationOptions.DISABLED):
            return

        method_name = "_LayerPostprocessingDelegate__maybe_apply_activation"
        self._replace_method(
            postprocessing,
            method_name,
            self.__monitored_activation,
            module_name,
            pl_module,
        )

    def __monitored_activation(
        self,
        module_name: str,
        pl_module: LightningModule,
        original_activation: Callable[..., object],
        /,
        *args: object,
        **kwargs: object,
    ) -> object:
        output = original_activation(*args, **kwargs)
        if self._should_sample(pl_module) and torch.is_tensor(output):
            context = _LayerActivationTrackingContext(
                pl_module=pl_module,
                module_name=module_name,
                activation_values=output.detach().float(),
            )
            self.__track_activation_diagnostics(context)
        return output

    def __track_activation_diagnostics(
        self,
        context: _LayerActivationTrackingContext,
    ) -> None:
        self.__track_activation_zero_fraction(context)
        self.__track_activation_saturation_fraction(context)

    @staticmethod
    def __track_activation_zero_fraction(
        context: _LayerActivationTrackingContext,
    ) -> None:
        context.pl_module.log(
            f"{context.module_name}/activation/zero_fraction",
            (context.activation_values == 0.0).float().mean(),
        )

    @staticmethod
    def __track_activation_saturation_fraction(
        context: _LayerActivationTrackingContext,
    ) -> None:
        context.pl_module.log(
            f"{context.module_name}/activation/saturation_fraction",
            LayerSignal(context.activation_values).signed_saturation_fraction(),
        )

    def __attach_residual_hook(
        self,
        module_name: str,
        layer: Layer,
        pl_module: LightningModule,
    ) -> None:
        from emperor.layers._composition.residual.variants import (
            AdditiveResidual,
            WeightedBlendResidual,
            WeightedResidual,
        )

        residual = layer.pipeline.residual
        residual_connection = getattr(residual, "connection", None)
        if not isinstance(
            residual_connection,
            (AdditiveResidual, WeightedResidual, WeightedBlendResidual),
        ):
            return
        self._hooks.append(
            residual_connection.register_forward_hook(
                partial(self.__log_residual_output, module_name, pl_module),
                with_kwargs=True,
            )
        )

    def __log_residual_output(
        self,
        module_name: str,
        pl_module: LightningModule,
        _residual: Module,
        inputs: tuple[object, ...],
        kwargs: dict[str, object],
        output: object,
    ) -> None:
        input_values = inputs[0] if inputs else kwargs.get("current")
        previous_values = inputs[1] if len(inputs) > 1 else kwargs.get("previous")
        if not self._should_sample(pl_module):
            return
        if not (
            torch.is_tensor(output)
            and torch.is_tensor(input_values)
            and torch.is_tensor(previous_values)
            and output.shape == input_values.shape
        ):
            return
        context = _LayerResidualTrackingContext(
            pl_module=pl_module,
            module_name=module_name,
            output_values=output.detach().float(),
            input_values=input_values.detach().float(),
            previous_values=previous_values.detach().float(),
        )
        self.__track_residual_diagnostics(context)

    def __track_residual_diagnostics(
        self,
        context: _LayerResidualTrackingContext,
    ) -> None:
        self.__track_residual_contribution_ratio(context)
        self.__track_residual_input_ratio(context)

    @staticmethod
    def __track_residual_contribution_ratio(
        context: _LayerResidualTrackingContext,
    ) -> None:
        residual_contribution = context.output_values - context.input_values
        context.pl_module.log(
            f"{context.module_name}/residual/contribution_ratio",
            LayerSignal(residual_contribution).norm_ratio(context.output_values),
        )

    @staticmethod
    def __track_residual_input_ratio(
        context: _LayerResidualTrackingContext,
    ) -> None:
        context.pl_module.log(
            f"{context.module_name}/residual/input_ratio",
            LayerSignal(context.previous_values).norm_ratio(context.input_values),
        )

    def _cleanup(self) -> None:
        super()._cleanup()
        self._hooked_gate_model_ids.clear()
