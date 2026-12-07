import unittest
from dataclasses import replace

import torch
import torch.nn as nn

import emperor.augmentations.adaptive_parameters._options as options
from emperor.augmentations.adaptive_parameters import (
    AdaptiveParameterAugmentationConfig,
    AxisMaskConfig,
    BroadcastSumMaskConfig,
    DiagonalAxisMaskConfig,
    OuterProductMaskConfig,
    PerAxisScoreMaskConfig,
    TopSliceAxisMaskConfig,
    WeightInformedScoreAxisMaskConfig,
)
from emperor.augmentations.adaptive_parameters._masks.base import AxisMaskAbstract
from emperor.augmentations.adaptive_parameters._masks.options import (
    MaskDimensionOptions,
)
from emperor.augmentations.adaptive_parameters._masks.variants.broadcast_sum import (
    BroadcastSumMask,
)
from emperor.augmentations.adaptive_parameters._masks.variants.diagonal import (
    DiagonalAxisMask,
)
from emperor.augmentations.adaptive_parameters._masks.variants.outer_product import (
    OuterProductMask,
)
from emperor.augmentations.adaptive_parameters._masks.variants.per_axis import (
    PerAxisScoreMask,
)
from emperor.augmentations.adaptive_parameters._masks.variants.top_slice import (
    TopSliceAxisMask,
)
from emperor.augmentations.adaptive_parameters._masks.variants.weight_informed import (
    WeightInformedScoreAxisMask,
)
from emperor.layers import (
    ActivationOptions,
    LastLayerBiasOptions,
    Layer,
    LayerConfig,
    LayerNormPositionOptions,
    LayerStackConfig,
    LayerState,
)
from emperor.linears import LinearLayerConfig


class ConstantGenerator(nn.Module):
    def __init__(self, output: torch.Tensor):
        super().__init__()
        self.register_buffer("output", output)

    def forward(self, logits: torch.Tensor | LayerState) -> torch.Tensor | LayerState:
        if isinstance(logits, LayerState):
            input_tensor = logits.hidden
        else:
            input_tensor = logits

        batch_size = input_tensor.size(0)
        if self.output.size(0) != batch_size:
            raise ValueError(
                "ConstantGenerator expected batch size "
                f"{self.output.size(0)}, received {batch_size}."
            )
        if isinstance(logits, LayerState):
            logits.hidden = self.output
            return logits
        return self.output


class TestAxisMaskHandlers(unittest.TestCase):
    def mask_cases(self) -> list[tuple[type[AxisMaskConfig], type]]:
        return [
            (WeightInformedScoreAxisMaskConfig, WeightInformedScoreAxisMask),
            (PerAxisScoreMaskConfig, PerAxisScoreMask),
            (TopSliceAxisMaskConfig, TopSliceAxisMask),
            (OuterProductMaskConfig, OuterProductMask),
            (BroadcastSumMaskConfig, BroadcastSumMask),
            (DiagonalAxisMaskConfig, DiagonalAxisMask),
        ]

    def preset(
        self,
        input_dim: int = 4,
        hidden_dim: int = 8,
        output_dim: int = 3,
        bias_flag: bool = True,
        config_cls: type[AxisMaskConfig] | None = None,
        model_type: type[AxisMaskConfig] = WeightInformedScoreAxisMaskConfig,
        mask_dimension_option: MaskDimensionOptions = MaskDimensionOptions.ROW,
        mask_threshold: float = 0.5,
        mask_surrogate_scale: float = 5.0,
        mask_floor: float = 0.0,
        mask_transition_width: float | None = None,
    ) -> AxisMaskConfig:
        config_cls = config_cls or model_type
        common_kwargs = dict(
            input_dim=input_dim,
            output_dim=output_dim,
            mask_threshold=mask_threshold,
            mask_surrogate_scale=mask_surrogate_scale,
            mask_floor=mask_floor,
            model_config=LayerStackConfig(
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                output_dim=output_dim,
                num_layers=2,
                last_layer_bias_option=LastLayerBiasOptions.DEFAULT,
                apply_output_postprocessing_flag=True,
                layer_config=LayerConfig(
                    input_dim=input_dim,
                    output_dim=output_dim,
                    activation=ActivationOptions.RELU,
                    layer_norm_position=LayerNormPositionOptions.DISABLED,
                    residual_config=None,
                    dropout_probability=0.0,
                    gate_config=None,
                    halting_config=None,
                    layer_model_config=LinearLayerConfig(
                        input_dim=input_dim,
                        output_dim=output_dim,
                        bias_flag=bias_flag,
                    ),
                ),
            ),
        )
        if config_cls in {
            WeightInformedScoreAxisMaskConfig,
            PerAxisScoreMaskConfig,
        }:
            return config_cls(
                **common_kwargs,
                mask_dimension_option=mask_dimension_option,
            )
        if config_cls is TopSliceAxisMaskConfig:
            return config_cls(
                **common_kwargs,
                mask_dimension_option=mask_dimension_option,
                mask_transition_width=mask_transition_width,
            )
        if config_cls is DiagonalAxisMaskConfig:
            return config_cls(
                **common_kwargs,
                mask_transition_width=mask_transition_width,
            )
        return config_cls(**common_kwargs)

    def _axis_hybrid_mask(
        self,
        scores: torch.Tensor,
        threshold: float,
        scale: float,
        floor: float = 0.0,
    ) -> torch.Tensor:
        hard_mask = (scores >= threshold).float()
        soft_mask = (
            scores.clamp(0.0, 1.0)
            if scale == 0.0
            else torch.sigmoid(scale * (scores - threshold))
        )
        adjusted_hard_mask = (floor + (1.0 - floor) * hard_mask).clamp(
            min=floor, max=1.0
        )
        return adjusted_hard_mask * soft_mask

    def _apply_axis_mask(
        self,
        weight_params: torch.Tensor,
        axis_mask: torch.Tensor,
        mask_dimension_option: MaskDimensionOptions,
    ) -> torch.Tensor:
        broadcast_dim = (
            -2 if mask_dimension_option == MaskDimensionOptions.COLUMN else -1
        )
        return weight_params * axis_mask.unsqueeze(broadcast_dim)

    def _expected_global_output(
        self,
        weight_params: torch.Tensor,
        mask_logits: torch.Tensor,
        mask_dimension_option: MaskDimensionOptions,
        threshold: float,
        scale: float,
        floor: float = 0.0,
    ) -> torch.Tensor:
        source_axis_soft_mask = torch.sigmoid(mask_logits)
        source_broadcast_dim = (
            -1 if mask_dimension_option == MaskDimensionOptions.COLUMN else -2
        )
        score_dim = -2 if mask_dimension_option == MaskDimensionOptions.COLUMN else -1
        masked_weights = weight_params * source_axis_soft_mask.unsqueeze(
            source_broadcast_dim
        )
        axis_scores = masked_weights.abs().mean(dim=score_dim)
        axis_mask = self._axis_hybrid_mask(axis_scores, threshold, scale, floor)
        return self._apply_axis_mask(weight_params, axis_mask, mask_dimension_option)

    def _expected_per_axis_output(
        self,
        weight_params: torch.Tensor,
        mask_logits: torch.Tensor,
        mask_dimension_option: MaskDimensionOptions,
        threshold: float,
        scale: float,
        floor: float = 0.0,
    ) -> torch.Tensor:
        axis_scores = torch.sigmoid(mask_logits)
        axis_mask = self._axis_hybrid_mask(axis_scores, threshold, scale, floor)
        return self._apply_axis_mask(weight_params, axis_mask, mask_dimension_option)

    def _expected_top_slice_output(
        self,
        weight_params: torch.Tensor,
        mask_logits: torch.Tensor,
        mask_dimension_option: MaskDimensionOptions,
        threshold: float,
        scale: float,
        floor: float = 0.0,
        transition_width: float | None = None,
    ) -> torch.Tensor:
        axis_scores = torch.sigmoid(mask_logits)
        if transition_width is not None and transition_width > 1.0:
            binary_mask = (axis_scores >= threshold).float()
            boundary_pos = binary_mask.cumprod(dim=-1).sum(dim=-1, keepdim=True)
            positions = torch.arange(axis_scores.shape[-1], dtype=axis_scores.dtype)
            margins = boundary_pos - positions
            transition_scores = (
                (margins + transition_width / 2.0) / transition_width
            ).clamp(0.0, 1.0)
            hard_mask = (transition_scores >= threshold).float()
            soft_mask = (
                axis_scores.clamp(0.0, 1.0)
                if scale == 0.0
                else torch.sigmoid(scale * (axis_scores - threshold))
            )
        else:
            hard_mask = (axis_scores >= threshold).float().cumprod(dim=-1)
            soft_mask = (
                axis_scores.clamp(0.0, 1.0)
                if scale == 0.0
                else torch.sigmoid(scale * (axis_scores - threshold))
            )
        adjusted_hard_mask = (floor + (1.0 - floor) * hard_mask).clamp(
            min=floor, max=1.0
        )
        axis_mask = adjusted_hard_mask * soft_mask
        return self._apply_axis_mask(weight_params, axis_mask, mask_dimension_option)

    def _expected_diagonal_output(
        self,
        weight_params: torch.Tensor,
        mask_logits: torch.Tensor,
        threshold: float,
        scale: float,
        floor: float = 0.0,
        transition_width: float = 2.0,
    ) -> torch.Tensor:
        row_count = weight_params.shape[-2]
        col_count = weight_params.shape[-1]
        keep_fraction = torch.sigmoid(mask_logits)
        min_diagonal_shift = 1 - row_count
        diagonal_shift = (
            keep_fraction.squeeze(-1) * (row_count + col_count) - row_count
        ).clamp(min=float(min_diagonal_shift))
        row_indices = torch.arange(row_count, dtype=keep_fraction.dtype)
        col_indices = torch.arange(col_count, dtype=keep_fraction.dtype)
        boundary = (row_count - 1 - row_indices).unsqueeze(0).unsqueeze(
            -1
        ) + diagonal_shift[:, None, None]
        margins = boundary - col_indices.unsqueeze(0).unsqueeze(0)
        diagonal_scores = ((margins + transition_width / 2.0) / transition_width).clamp(
            0.0, 1.0
        )
        hard_mask = (diagonal_scores >= threshold).float()
        soft_mask = (
            diagonal_scores.clamp(0.0, 1.0)
            if scale == 0.0
            else torch.sigmoid(scale * (diagonal_scores - threshold))
        )
        adjusted_hard_mask = (floor + (1.0 - floor) * hard_mask).clamp(
            min=floor, max=1.0
        )
        return weight_params * (adjusted_hard_mask * soft_mask)

    def test_global_score_uses_hybrid_row_mask(self):
        row_cfg = self.preset(
            input_dim=4,
            output_dim=3,
            model_type=WeightInformedScoreAxisMaskConfig,
            mask_dimension_option=MaskDimensionOptions.ROW,
        )
        row_model = WeightInformedScoreAxisMask(row_cfg)
        row_model.eval()
        row_logits = torch.zeros(2, 4)
        row_weights = torch.tensor(
            [
                [
                    [2.0, 2.0, 2.0],
                    [0.1, 0.1, 0.1],
                    [3.0, 0.0, 0.0],
                    [1.0, 1.0, 1.0],
                ],
                [
                    [0.2, 0.2, 0.2],
                    [2.0, 2.0, 2.0],
                    [0.4, 0.4, 0.4],
                    [2.0, 0.0, 0.0],
                ],
            ]
        )
        row_mask_logits = torch.tensor(
            [
                [10.0, -10.0, 10.0],
                [-10.0, 10.0, -10.0],
            ]
        )
        row_model.model = ConstantGenerator(row_mask_logits)

        row_output = row_model(row_weights, row_logits)
        row_expected = self._expected_global_output(
            row_weights,
            row_mask_logits,
            MaskDimensionOptions.ROW,
            row_cfg.mask_threshold,
            row_cfg.mask_surrogate_scale,
        )

        self.assertTrue(torch.allclose(row_output, row_expected, atol=1e-6))
        self.assertTrue(
            torch.allclose(row_output[0, 1], torch.zeros_like(row_output[0, 1]))
        )
        self.assertTrue(
            torch.allclose(row_output[1, 0], torch.zeros_like(row_output[1, 0]))
        )

    def test_global_score_uses_hybrid_column_mask(self):
        column_cfg = self.preset(
            input_dim=3,
            output_dim=5,
            model_type=WeightInformedScoreAxisMaskConfig,
            mask_dimension_option=MaskDimensionOptions.COLUMN,
        )
        column_model = WeightInformedScoreAxisMask(column_cfg)
        column_model.eval()
        column_logits = torch.zeros(2, 3)
        column_weights = torch.tensor(
            [
                [
                    [2.0, 0.2, 2.0, 0.2, 2.0],
                    [2.0, 0.2, 2.0, 0.2, 2.0],
                    [2.0, 0.2, 2.0, 0.2, 2.0],
                ],
                [
                    [0.2, 2.0, 0.2, 2.0, 0.2],
                    [0.2, 2.0, 0.2, 2.0, 0.2],
                    [0.2, 2.0, 0.2, 2.0, 0.2],
                ],
            ]
        )
        column_mask_logits = torch.tensor([[10.0, -10.0, 10.0], [-10.0, 10.0, -10.0]])
        column_model.model = ConstantGenerator(column_mask_logits)

        column_output = column_model(column_weights, column_logits)
        column_expected = self._expected_global_output(
            column_weights,
            column_mask_logits,
            MaskDimensionOptions.COLUMN,
            column_cfg.mask_threshold,
            column_cfg.mask_surrogate_scale,
        )

        self.assertTrue(torch.allclose(column_output, column_expected, atol=1e-6))
        self.assertTrue(
            torch.allclose(
                column_output[0, :, 1], torch.zeros_like(column_output[0, :, 1])
            )
        )
        self.assertTrue(
            torch.allclose(
                column_output[1, :, 0], torch.zeros_like(column_output[1, :, 0])
            )
        )

    def test_global_score_zero_surrogate_scale_uses_axis_scores_directly(self):
        cfg = self.preset(
            input_dim=4,
            output_dim=3,
            model_type=WeightInformedScoreAxisMaskConfig,
            mask_dimension_option=MaskDimensionOptions.ROW,
            mask_threshold=0.5,
            mask_surrogate_scale=0.0,
        )
        model = WeightInformedScoreAxisMask(cfg)
        model.eval()
        logits = torch.zeros(2, 4)
        weight_params = torch.tensor(
            [
                [
                    [0.76, 0.0, 0.76],
                    [1.5, 0.0, 1.5],
                    [0.375, 0.0, 0.375],
                    [2.25, 0.0, 2.25],
                ],
                [
                    [0.0, 0.75, 0.0],
                    [0.0, 1.5, 0.0],
                    [0.0, 3.0, 0.0],
                    [0.0, 4.5, 0.0],
                ],
            ]
        )
        mask_logits = torch.tensor([[10.0, -10.0, 10.0], [-10.0, 10.0, -10.0]])
        model.model = ConstantGenerator(mask_logits)

        output = model(weight_params, logits)
        expected = self._expected_global_output(
            weight_params,
            mask_logits,
            MaskDimensionOptions.ROW,
            cfg.mask_threshold,
            cfg.mask_surrogate_scale,
        )

        self.assertTrue(torch.allclose(output, expected, atol=1e-6))
        self.assertTrue(torch.allclose(output[0, 2], torch.zeros_like(output[0, 2])))
        self.assertTrue(
            torch.all(output[0, 0, [0, 2]].abs() < weight_params[0, 0, [0, 2]].abs())
        )
        self.assertTrue(torch.all(output[0, 0, [0, 2]].abs() > 0.0))
        self.assertTrue(
            torch.all(output[0, 1, [0, 2]].abs() > output[0, 0, [0, 2]].abs())
        )

    def test_global_score_end_to_end_with_internal_generator(self):
        batch_size = 2
        dimension_cases = [(3, 2), (4, 5), (1, 3)]
        hidden_dims = [4, 8]
        bias_flags = [True, False]
        mask_dimensions = [
            MaskDimensionOptions.ROW,
            MaskDimensionOptions.COLUMN,
        ]
        mask_floors = [0.0, 0.2]
        mask_thresholds = [0.2, 0.5, 0.8]
        mask_surrogate_scales = [1.0, 5.0, 20.0]

        for input_dim, output_dim in dimension_cases:
            for hidden_dim in hidden_dims:
                for bias_flag in bias_flags:
                    for mask_dimension in mask_dimensions:
                        for mask_floor in mask_floors:
                            for mask_threshold in mask_thresholds:
                                for mask_surrogate_scale in mask_surrogate_scales:
                                    message = (
                                        f"input_dim={input_dim}, "
                                        f"output_dim={output_dim}, "
                                        f"hidden_dim={hidden_dim}, "
                                        f"bias_flag={bias_flag}, "
                                        f"mask_dimension={mask_dimension}, "
                                        f"mask_floor={mask_floor}, "
                                        f"mask_threshold={mask_threshold}, "
                                        f"mask_surrogate_scale={mask_surrogate_scale}"
                                    )
                                    with self.subTest(msg=message):
                                        torch.manual_seed(0)
                                        cfg = self.preset(
                                            input_dim=input_dim,
                                            hidden_dim=hidden_dim,
                                            output_dim=output_dim,
                                            bias_flag=bias_flag,
                                            model_type=WeightInformedScoreAxisMaskConfig,
                                            mask_dimension_option=mask_dimension,
                                            mask_threshold=mask_threshold,
                                            mask_surrogate_scale=mask_surrogate_scale,
                                            mask_floor=mask_floor,
                                        )
                                        model = WeightInformedScoreAxisMask(cfg)
                                        model.eval()
                                        logits = torch.randn(batch_size, input_dim)
                                        weight_params = torch.randn(
                                            batch_size, input_dim, output_dim
                                        )

                                        mask_state = Layer.run_model_from_hidden(
                                            model.model, logits
                                        )
                                        mask_logits = mask_state.hidden
                                        output = model(weight_params, logits)
                                        expected = self._expected_global_output(
                                            weight_params,
                                            mask_logits,
                                            mask_dimension,
                                            cfg.mask_threshold,
                                            cfg.mask_surrogate_scale,
                                            cfg.mask_floor,
                                        )
                                        expected_mask_shape = (
                                            (batch_size, output_dim)
                                            if mask_dimension
                                            == MaskDimensionOptions.ROW
                                            else (batch_size, input_dim)
                                        )

                                        self.assertEqual(
                                            tuple(mask_logits.shape),
                                            expected_mask_shape,
                                        )
                                        self.assertEqual(
                                            tuple(output.shape),
                                            tuple(weight_params.shape),
                                        )
                                        self.assertTrue(
                                            torch.isfinite(mask_logits).all()
                                        )
                                        self.assertTrue(torch.isfinite(output).all())
                                        self.assertTrue(
                                            torch.allclose(output, expected, atol=1e-6)
                                        )
                                        self.assertTrue(
                                            torch.all(
                                                output.abs()
                                                <= weight_params.abs() + 1e-6
                                            )
                                        )

    def test_per_axis_score_applies_direct_hybrid_row_mask(self):
        row_cfg = self.preset(
            input_dim=4,
            output_dim=3,
            model_type=PerAxisScoreMaskConfig,
            mask_dimension_option=MaskDimensionOptions.ROW,
        )
        row_model = PerAxisScoreMask(row_cfg)
        row_model.eval()
        row_logits = torch.zeros(2, 4)
        row_weights = torch.tensor(
            [
                [
                    [1.0, 2.0, 3.0],
                    [4.0, 5.0, 6.0],
                    [7.0, 8.0, 9.0],
                    [1.0, 1.0, 1.0],
                ],
                [
                    [-1.0, -2.0, -3.0],
                    [2.0, 3.0, 4.0],
                    [5.0, 6.0, 7.0],
                    [8.0, 9.0, 1.0],
                ],
            ]
        )
        row_mask_logits = torch.tensor(
            [
                [10.0, -10.0, 10.0, -10.0],
                [-10.0, 10.0, -10.0, 10.0],
            ]
        )
        row_model.model = ConstantGenerator(row_mask_logits)

        row_output = row_model(row_weights, row_logits)
        row_expected = self._expected_per_axis_output(
            row_weights,
            row_mask_logits,
            MaskDimensionOptions.ROW,
            row_cfg.mask_threshold,
            row_cfg.mask_surrogate_scale,
        )

        self.assertTrue(torch.allclose(row_output, row_expected, atol=1e-6))
        self.assertTrue(
            torch.allclose(row_output[0, 1], torch.zeros_like(row_output[0, 1]))
        )
        self.assertTrue(
            torch.allclose(row_output[1, 0], torch.zeros_like(row_output[1, 0]))
        )

    def test_per_axis_score_applies_direct_hybrid_column_mask(self):
        column_cfg = self.preset(
            input_dim=3,
            output_dim=5,
            model_type=PerAxisScoreMaskConfig,
            mask_dimension_option=MaskDimensionOptions.COLUMN,
        )
        column_model = PerAxisScoreMask(column_cfg)
        column_model.eval()
        column_logits = torch.zeros(2, 3)
        column_weights = torch.tensor(
            [
                [
                    [1.0, 2.0, 3.0, 4.0, 5.0],
                    [6.0, 7.0, 8.0, 9.0, 1.0],
                    [2.0, 3.0, 4.0, 5.0, 6.0],
                ],
                [
                    [-1.0, -2.0, -3.0, -4.0, -5.0],
                    [5.0, 4.0, 3.0, 2.0, 1.0],
                    [9.0, 8.0, 7.0, 6.0, 5.0],
                ],
            ]
        )
        column_mask_logits = torch.tensor(
            [
                [10.0, -10.0, 10.0, -10.0, 10.0],
                [-10.0, 10.0, -10.0, 10.0, -10.0],
            ]
        )
        column_model.model = ConstantGenerator(column_mask_logits)

        column_output = column_model(column_weights, column_logits)
        column_expected = self._expected_per_axis_output(
            column_weights,
            column_mask_logits,
            MaskDimensionOptions.COLUMN,
            column_cfg.mask_threshold,
            column_cfg.mask_surrogate_scale,
        )

        self.assertTrue(torch.allclose(column_output, column_expected, atol=1e-6))
        self.assertTrue(
            torch.allclose(
                column_output[0, :, 1], torch.zeros_like(column_output[0, :, 1])
            )
        )
        self.assertTrue(
            torch.allclose(
                column_output[1, :, 0], torch.zeros_like(column_output[1, :, 0])
            )
        )

    def test_per_axis_score_zero_surrogate_scale_uses_axis_scores_directly(self):
        cfg = self.preset(
            input_dim=4,
            output_dim=3,
            model_type=PerAxisScoreMaskConfig,
            mask_dimension_option=MaskDimensionOptions.ROW,
            mask_threshold=0.5,
            mask_surrogate_scale=0.0,
        )
        model = PerAxisScoreMask(cfg)
        model.eval()
        logits = torch.zeros(2, 4)
        weight_params = torch.tensor(
            [
                [
                    [1.0, 2.0, 3.0],
                    [4.0, 5.0, 6.0],
                    [7.0, 8.0, 9.0],
                    [1.0, 1.0, 1.0],
                ],
                [
                    [-1.0, -2.0, -3.0],
                    [2.0, 3.0, 4.0],
                    [5.0, 6.0, 7.0],
                    [8.0, 9.0, 1.0],
                ],
            ]
        )
        mask_logits = torch.tensor(
            [
                [10.0, -10.0, 0.0, 2.0],
                [-10.0, 10.0, 2.0, 0.0],
            ]
        )
        model.model = ConstantGenerator(mask_logits)

        output = model(weight_params, logits)
        expected = self._expected_per_axis_output(
            weight_params,
            mask_logits,
            MaskDimensionOptions.ROW,
            cfg.mask_threshold,
            cfg.mask_surrogate_scale,
        )

        self.assertTrue(torch.allclose(output, expected, atol=1e-6))

    def test_huge_surrogate_scale_saturates_to_active_dtype(self):
        cases = (
            (torch.float32, 0.5, 0.5, 0.0),
            (torch.float64, 0.0, 1.0e-100, 1.0),
        )

        for dtype, threshold, score, expected_logit in cases:
            with self.subTest(dtype=dtype):
                cfg = self.preset(
                    input_dim=2,
                    output_dim=3,
                    model_type=PerAxisScoreMaskConfig,
                    mask_threshold=threshold,
                    mask_surrogate_scale=1.0e100,
                )
                model = cfg.build().to(dtype=dtype)
                scores = torch.tensor([score], dtype=dtype, requires_grad=True)

                actual = model._compute_soft_mask(scores)
                expected = torch.sigmoid(torch.tensor([expected_logit], dtype=dtype))

                torch.testing.assert_close(actual, expected)
                self.assertEqual(actual.dtype, dtype)
                self.assertTrue(torch.isfinite(actual).all())
                actual.sum().backward()
                self.assertIsNotNone(scores.grad)
                self.assertTrue(torch.isfinite(scores.grad).all())
                self.assertGreater(torch.count_nonzero(scores.grad).item(), 0)

    def test_representable_subnormal_transition_width_is_preserved(self):
        model = self.preset(
            input_dim=2,
            output_dim=3,
            model_type=DiagonalAxisMaskConfig,
        ).build()
        reference = torch.zeros((), dtype=torch.float32)
        subnormal_width = torch.finfo(torch.float32).tiny / 2.0

        actual = model._saturate_scalar_to_dtype(
            subnormal_width,
            reference,
            strictly_positive=True,
        )

        torch.testing.assert_close(
            actual,
            reference.new_tensor(subnormal_width),
            rtol=0.0,
            atol=0.0,
        )

    def test_per_axis_threshold_is_inclusive(self):
        cfg = self.preset(
            input_dim=2,
            output_dim=3,
            model_type=PerAxisScoreMaskConfig,
            mask_dimension_option=MaskDimensionOptions.ROW,
            mask_threshold=0.5,
            mask_surrogate_scale=0.0,
            mask_floor=0.0,
        )
        model = PerAxisScoreMask(cfg)
        model.eval()
        model.model = ConstantGenerator(torch.zeros(1, 2))
        weights = torch.ones(1, 2, 3)

        output = model(weights, torch.zeros(1, 2))

        torch.testing.assert_close(output, torch.full_like(weights, 0.5))

    def test_per_axis_score_end_to_end_with_internal_generator(self):
        batch_size = 2
        dimension_cases = [(3, 2), (4, 5), (1, 3)]
        hidden_dims = [4, 8]
        bias_flags = [True, False]
        mask_dimensions = [
            MaskDimensionOptions.ROW,
            MaskDimensionOptions.COLUMN,
        ]
        mask_floors = [0.0, 0.2]
        mask_thresholds = [0.2, 0.5, 0.8]
        mask_surrogate_scales = [1.0, 5.0, 20.0]

        for input_dim, output_dim in dimension_cases:
            for hidden_dim in hidden_dims:
                for bias_flag in bias_flags:
                    for mask_dimension in mask_dimensions:
                        for mask_floor in mask_floors:
                            for mask_threshold in mask_thresholds:
                                for mask_surrogate_scale in mask_surrogate_scales:
                                    message = (
                                        f"input_dim={input_dim}, "
                                        f"output_dim={output_dim}, "
                                        f"hidden_dim={hidden_dim}, "
                                        f"bias_flag={bias_flag}, "
                                        f"mask_dimension={mask_dimension}, "
                                        f"mask_floor={mask_floor}, "
                                        f"mask_threshold={mask_threshold}, "
                                        f"mask_surrogate_scale={mask_surrogate_scale}"
                                    )
                                    with self.subTest(msg=message):
                                        torch.manual_seed(0)
                                        cfg = self.preset(
                                            input_dim=input_dim,
                                            hidden_dim=hidden_dim,
                                            output_dim=output_dim,
                                            bias_flag=bias_flag,
                                            model_type=PerAxisScoreMaskConfig,
                                            mask_dimension_option=mask_dimension,
                                            mask_threshold=mask_threshold,
                                            mask_surrogate_scale=mask_surrogate_scale,
                                            mask_floor=mask_floor,
                                        )
                                        model = PerAxisScoreMask(cfg)
                                        model.eval()
                                        logits = torch.randn(batch_size, input_dim)
                                        weight_params = torch.randn(
                                            batch_size, input_dim, output_dim
                                        )

                                        mask_state = Layer.run_model_from_hidden(
                                            model.model, logits
                                        )
                                        mask_logits = mask_state.hidden
                                        output = model(weight_params, logits)
                                        expected = self._expected_per_axis_output(
                                            weight_params,
                                            mask_logits,
                                            mask_dimension,
                                            cfg.mask_threshold,
                                            cfg.mask_surrogate_scale,
                                            cfg.mask_floor,
                                        )
                                        expected_mask_shape = (
                                            (batch_size, input_dim)
                                            if mask_dimension
                                            == MaskDimensionOptions.ROW
                                            else (batch_size, output_dim)
                                        )

                                        self.assertEqual(
                                            tuple(mask_logits.shape),
                                            expected_mask_shape,
                                        )
                                        self.assertEqual(
                                            tuple(output.shape),
                                            tuple(weight_params.shape),
                                        )
                                        self.assertTrue(
                                            torch.isfinite(mask_logits).all()
                                        )
                                        self.assertTrue(torch.isfinite(output).all())
                                        self.assertTrue(
                                            torch.allclose(output, expected, atol=1e-6)
                                        )
                                        self.assertTrue(
                                            torch.all(
                                                output.abs()
                                                <= weight_params.abs() + 1e-6
                                            )
                                        )

    def test_top_slice_row_mode_zeroes_first_below_threshold_row_and_all_later_rows(
        self,
    ):
        cfg = self.preset(
            input_dim=4,
            output_dim=3,
            model_type=TopSliceAxisMaskConfig,
            mask_dimension_option=MaskDimensionOptions.ROW,
        )
        model = TopSliceAxisMask(cfg)
        model.eval()
        logits = torch.zeros(2, 4)
        weight_params = torch.tensor(
            [
                [
                    [1.0, 2.0, 3.0],
                    [4.0, 5.0, 6.0],
                    [7.0, 8.0, 9.0],
                    [1.0, 1.0, 1.0],
                ],
                [
                    [2.0, 2.0, 2.0],
                    [3.0, 3.0, 3.0],
                    [4.0, 4.0, 4.0],
                    [5.0, 5.0, 5.0],
                ],
            ]
        )
        mask_logits = torch.tensor(
            [
                [10.0, 10.0, -10.0, 10.0],
                [10.0, -10.0, 10.0, 10.0],
            ]
        )
        model.model = ConstantGenerator(mask_logits)

        output = model(weight_params, logits)
        expected = self._expected_top_slice_output(
            weight_params,
            mask_logits,
            MaskDimensionOptions.ROW,
            cfg.mask_threshold,
            cfg.mask_surrogate_scale,
        )

        self.assertTrue(torch.allclose(output, expected, atol=1e-6))
        self.assertTrue(torch.allclose(output[0, 2], torch.zeros_like(output[0, 2])))
        self.assertTrue(torch.allclose(output[0, 3], torch.zeros_like(output[0, 3])))
        self.assertTrue(torch.allclose(output[1, 1], torch.zeros_like(output[1, 1])))
        self.assertTrue(torch.allclose(output[1, 2], torch.zeros_like(output[1, 2])))

    def test_top_slice_column_mode_zeroes_threshold_and_later_columns(
        self,
    ):
        cfg = self.preset(
            input_dim=3,
            output_dim=5,
            model_type=TopSliceAxisMaskConfig,
            mask_dimension_option=MaskDimensionOptions.COLUMN,
        )
        model = TopSliceAxisMask(cfg)
        model.eval()
        logits = torch.zeros(2, 3)
        weight_params = torch.tensor(
            [
                [
                    [1.0, 2.0, 3.0, 4.0, 5.0],
                    [6.0, 7.0, 8.0, 9.0, 1.0],
                    [2.0, 3.0, 4.0, 5.0, 6.0],
                ],
                [
                    [-1.0, -2.0, -3.0, -4.0, -5.0],
                    [5.0, 4.0, 3.0, 2.0, 1.0],
                    [9.0, 8.0, 7.0, 6.0, 5.0],
                ],
            ]
        )
        mask_logits = torch.tensor(
            [
                [10.0, 10.0, -10.0, 10.0, 10.0],
                [10.0, -10.0, 10.0, 10.0, 10.0],
            ]
        )
        model.model = ConstantGenerator(mask_logits)

        output = model(weight_params, logits)
        expected = self._expected_top_slice_output(
            weight_params,
            mask_logits,
            MaskDimensionOptions.COLUMN,
            cfg.mask_threshold,
            cfg.mask_surrogate_scale,
        )

        self.assertTrue(torch.allclose(output, expected, atol=1e-6))
        self.assertTrue(
            torch.allclose(output[0, :, 2], torch.zeros_like(output[0, :, 2]))
        )
        self.assertTrue(
            torch.allclose(output[0, :, 3], torch.zeros_like(output[0, :, 3]))
        )
        self.assertTrue(
            torch.allclose(output[1, :, 1], torch.zeros_like(output[1, :, 1]))
        )
        self.assertTrue(
            torch.allclose(output[1, :, 4], torch.zeros_like(output[1, :, 4]))
        )

    def test_top_slice_zero_surrogate_scale_uses_axis_scores_directly(self):
        cfg = self.preset(
            input_dim=4,
            output_dim=3,
            model_type=TopSliceAxisMaskConfig,
            mask_dimension_option=MaskDimensionOptions.ROW,
            mask_threshold=0.5,
            mask_surrogate_scale=0.0,
        )
        model = TopSliceAxisMask(cfg)
        model.eval()
        logits = torch.zeros(2, 4)
        weight_params = torch.tensor(
            [
                [
                    [1.0, 2.0, 3.0],
                    [4.0, 5.0, 6.0],
                    [7.0, 8.0, 9.0],
                    [1.0, 1.0, 1.0],
                ],
                [
                    [-1.0, -2.0, -3.0],
                    [2.0, 3.0, 4.0],
                    [5.0, 6.0, 7.0],
                    [8.0, 9.0, 1.0],
                ],
            ]
        )
        mask_logits = torch.tensor(
            [
                [10.0, 2.0, 0.0, 10.0],
                [10.0, -10.0, 10.0, 10.0],
            ]
        )
        model.model = ConstantGenerator(mask_logits)

        output = model(weight_params, logits)
        expected = self._expected_top_slice_output(
            weight_params,
            mask_logits,
            MaskDimensionOptions.ROW,
            cfg.mask_threshold,
            cfg.mask_surrogate_scale,
        )

        self.assertTrue(torch.allclose(output, expected, atol=1e-6))

    def test_top_slice_end_to_end_with_internal_generator(self):
        batch_size = 2
        dimension_cases = [(3, 2), (4, 5), (1, 3)]
        hidden_dims = [4, 8]
        bias_flags = [True, False]
        mask_dimensions = [
            MaskDimensionOptions.ROW,
            MaskDimensionOptions.COLUMN,
        ]
        mask_floors = [0.0, 0.2]
        mask_thresholds = [0.2, 0.5, 0.8]
        mask_surrogate_scales = [1.0, 5.0, 20.0]

        for input_dim, output_dim in dimension_cases:
            for hidden_dim in hidden_dims:
                for bias_flag in bias_flags:
                    for mask_dimension in mask_dimensions:
                        for mask_floor in mask_floors:
                            for mask_threshold in mask_thresholds:
                                for mask_surrogate_scale in mask_surrogate_scales:
                                    message = (
                                        f"input_dim={input_dim}, "
                                        f"output_dim={output_dim}, "
                                        f"hidden_dim={hidden_dim}, "
                                        f"bias_flag={bias_flag}, "
                                        f"mask_dimension={mask_dimension}, "
                                        f"mask_floor={mask_floor}, "
                                        f"mask_threshold={mask_threshold}, "
                                        f"mask_surrogate_scale={mask_surrogate_scale}"
                                    )
                                    with self.subTest(msg=message):
                                        torch.manual_seed(0)
                                        cfg = self.preset(
                                            input_dim=input_dim,
                                            hidden_dim=hidden_dim,
                                            output_dim=output_dim,
                                            bias_flag=bias_flag,
                                            model_type=TopSliceAxisMaskConfig,
                                            mask_dimension_option=mask_dimension,
                                            mask_threshold=mask_threshold,
                                            mask_surrogate_scale=mask_surrogate_scale,
                                            mask_floor=mask_floor,
                                        )
                                        model = TopSliceAxisMask(cfg)
                                        model.eval()
                                        logits = torch.randn(batch_size, input_dim)
                                        weight_params = torch.randn(
                                            batch_size, input_dim, output_dim
                                        )

                                        mask_state = Layer.run_model_from_hidden(
                                            model.model, logits
                                        )
                                        mask_logits = mask_state.hidden
                                        output = model(weight_params, logits)
                                        expected = self._expected_top_slice_output(
                                            weight_params,
                                            mask_logits,
                                            mask_dimension,
                                            cfg.mask_threshold,
                                            cfg.mask_surrogate_scale,
                                            cfg.mask_floor,
                                        )
                                        expected_mask_shape = (
                                            (batch_size, input_dim)
                                            if mask_dimension
                                            == MaskDimensionOptions.ROW
                                            else (batch_size, output_dim)
                                        )

                                        self.assertEqual(
                                            tuple(mask_logits.shape),
                                            expected_mask_shape,
                                        )
                                        self.assertEqual(
                                            tuple(output.shape),
                                            tuple(weight_params.shape),
                                        )
                                        self.assertTrue(
                                            torch.isfinite(mask_logits).all()
                                        )
                                        self.assertTrue(torch.isfinite(output).all())
                                        self.assertTrue(
                                            torch.allclose(output, expected, atol=1e-6)
                                        )
                                        self.assertTrue(
                                            torch.all(
                                                output.abs()
                                                <= weight_params.abs() + 1e-6
                                            )
                                        )

    def test_diagonal_zero_surrogate_scale_uses_diagonal_scores_directly(self):
        cfg = self.preset(
            input_dim=4,
            output_dim=4,
            model_type=DiagonalAxisMaskConfig,
            mask_threshold=0.5,
            mask_surrogate_scale=0.0,
        )
        model = DiagonalAxisMask(cfg)
        model.eval()
        logits = torch.zeros(2, 4)
        weight_params = torch.ones(2, 4, 4)
        mask_logits = torch.tensor([[0.0], [2.0]])
        model.model = ConstantGenerator(mask_logits)

        output = model(weight_params, logits)
        expected = self._expected_diagonal_output(
            weight_params,
            mask_logits,
            cfg.mask_threshold,
            cfg.mask_surrogate_scale,
        )

        self.assertTrue(torch.allclose(output, expected, atol=1e-6))
        self.assertTrue(torch.any((output[0] > 0.0) & (output[0] < 1.0)))

    def test_diagonal_end_to_end_with_internal_generator(self):
        batch_size = 2
        dimension_cases = [(3, 2), (4, 5), (1, 3)]
        hidden_dims = [4, 8]
        bias_flags = [True, False]
        mask_floors = [0.0, 0.2]
        mask_thresholds = [0.2, 0.5, 0.8]
        mask_surrogate_scales = [0.0, 5.0]

        for input_dim, output_dim in dimension_cases:
            for hidden_dim in hidden_dims:
                for bias_flag in bias_flags:
                    for mask_floor in mask_floors:
                        for mask_threshold in mask_thresholds:
                            for mask_surrogate_scale in mask_surrogate_scales:
                                message = (
                                    f"input_dim={input_dim}, "
                                    f"output_dim={output_dim}, "
                                    f"hidden_dim={hidden_dim}, "
                                    f"bias_flag={bias_flag}, "
                                    f"mask_floor={mask_floor}, "
                                    f"mask_threshold={mask_threshold}, "
                                    f"mask_surrogate_scale={mask_surrogate_scale}"
                                )
                                with self.subTest(msg=message):
                                    torch.manual_seed(0)
                                    cfg = self.preset(
                                        input_dim=input_dim,
                                        hidden_dim=hidden_dim,
                                        output_dim=output_dim,
                                        bias_flag=bias_flag,
                                        model_type=DiagonalAxisMaskConfig,
                                        mask_threshold=mask_threshold,
                                        mask_surrogate_scale=mask_surrogate_scale,
                                        mask_floor=mask_floor,
                                    )
                                    model = DiagonalAxisMask(cfg)
                                    model.eval()
                                    logits = torch.randn(batch_size, input_dim)
                                    weight_params = torch.randn(
                                        batch_size, input_dim, output_dim
                                    )

                                    mask_state = Layer.run_model_from_hidden(
                                        model.model, logits
                                    )
                                    mask_logits = mask_state.hidden
                                    output = model(weight_params, logits)
                                    expected = self._expected_diagonal_output(
                                        weight_params,
                                        mask_logits,
                                        cfg.mask_threshold,
                                        cfg.mask_surrogate_scale,
                                        cfg.mask_floor,
                                    )

                                    self.assertEqual(
                                        tuple(mask_logits.shape),
                                        (batch_size, 1),
                                    )
                                    self.assertEqual(
                                        tuple(output.shape),
                                        tuple(weight_params.shape),
                                    )
                                    self.assertTrue(torch.isfinite(mask_logits).all())
                                    self.assertTrue(torch.isfinite(output).all())
                                    self.assertTrue(
                                        torch.allclose(output, expected, atol=1e-6)
                                    )
                                    self.assertTrue(
                                        torch.all(
                                            output.abs() <= weight_params.abs() + 1e-6
                                        )
                                    )

    def test_diagonal_mask_matches_geometric_boundary(self):
        cfg = self.preset(
            input_dim=4,
            output_dim=4,
            model_type=DiagonalAxisMaskConfig,
        )
        model = DiagonalAxisMask(cfg)
        model.eval()
        logits = torch.zeros(2, 4)
        weight_params = torch.ones(2, 4, 4)
        mask_logits = torch.tensor([[2.0], [-2.0]])
        model.model = ConstantGenerator(mask_logits)

        output = model(weight_params, logits)
        expected = self._expected_diagonal_output(
            weight_params,
            mask_logits,
            cfg.mask_threshold,
            cfg.mask_surrogate_scale,
        )

        self.assertTrue(torch.allclose(output, expected, atol=1e-6))
        high_keep_nonzero = (output[0].abs() > 1e-6).sum().item()
        low_keep_nonzero = (output[1].abs() > 1e-6).sum().item()
        self.assertGreater(high_keep_nonzero, low_keep_nonzero)
        for row in range(3):
            kept_this_row = (output[0, row].abs() > 1e-6).sum().item()
            kept_next_row = (output[0, row + 1].abs() > 1e-6).sum().item()
            self.assertGreaterEqual(kept_this_row, kept_next_row)

    def test_diagonal_mask_boundary_slides_with_keep_fraction(self):
        cfg = self.preset(
            input_dim=4,
            output_dim=4,
            model_type=DiagonalAxisMaskConfig,
            mask_threshold=0.5,
        )
        weight_params = torch.ones(3, 4, 4)
        logits = torch.zeros(3, 4)

        high_logits = torch.tensor([[10.0], [-10.0], [0.0]])
        model = DiagonalAxisMask(cfg)
        model.eval()
        model.model = ConstantGenerator(high_logits)

        output = model(weight_params, logits)

        high_kept = (output[0].abs() > 1e-6).sum().item()
        low_kept = (output[1].abs() > 1e-6).sum().item()
        mid_kept = (output[2].abs() > 1e-6).sum().item()

        self.assertGreater(high_kept, mid_kept)
        self.assertGreater(mid_kept, low_kept)

        expected = self._expected_diagonal_output(
            weight_params,
            high_logits,
            cfg.mask_threshold,
            cfg.mask_surrogate_scale,
        )
        self.assertTrue(torch.allclose(output, expected, atol=1e-6))

    def test_diagonal_mask_batch_semantics(self):
        cfg = self.preset(
            input_dim=3,
            output_dim=4,
            model_type=DiagonalAxisMaskConfig,
        )
        model = DiagonalAxisMask(cfg)
        model.eval()
        logits = torch.zeros(2, 3)
        weight_params = torch.ones(2, 3, 4)
        mask_logits = torch.tensor([[3.0], [-3.0]])
        model.model = ConstantGenerator(mask_logits)

        output = model(weight_params, logits)

        self.assertFalse(torch.allclose(output[0], output[1], atol=1e-6))
        kept_0 = (output[0].abs() > 1e-6).sum().item()
        kept_1 = (output[1].abs() > 1e-6).sum().item()
        self.assertGreater(kept_0, kept_1)

    def test_diagonal_mask_floor_attenuates_dropped_region(self):
        cfg = self.preset(
            input_dim=4,
            output_dim=4,
            model_type=DiagonalAxisMaskConfig,
            mask_floor=0.2,
        )
        model = DiagonalAxisMask(cfg)
        model.eval()
        logits = torch.zeros(1, 4)
        weight_params = torch.ones(1, 4, 4)
        mask_logits = torch.tensor([[0.0]])
        model.model = ConstantGenerator(mask_logits)

        output = model(weight_params, logits)
        expected = self._expected_diagonal_output(
            weight_params,
            mask_logits,
            cfg.mask_threshold,
            cfg.mask_surrogate_scale,
            cfg.mask_floor,
        )

        self.assertTrue(torch.allclose(output, expected, atol=1e-6))

        output_no_floor = self._expected_diagonal_output(
            weight_params,
            mask_logits,
            cfg.mask_threshold,
            cfg.mask_surrogate_scale,
            0.0,
        )
        zero_in_no_floor = output_no_floor.abs() < 1e-6
        nonzero_in_floor = output[zero_in_no_floor].abs() > 1e-7
        if zero_in_no_floor.any():
            self.assertTrue(nonzero_in_floor.any())

    def test_mask_options_produce_distinct_outputs_for_crafted_inputs(self):
        logits = torch.zeros(1, 4)
        weight_params = torch.tensor(
            [
                [
                    [2.0, 2.0, 2.0],
                    [0.1, 0.1, 0.1],
                    [3.0, 0.0, 0.0],
                    [1.0, 1.0, 1.0],
                ]
            ]
        )

        global_cfg = self.preset(
            input_dim=4,
            output_dim=3,
            model_type=WeightInformedScoreAxisMaskConfig,
            mask_dimension_option=MaskDimensionOptions.ROW,
        )
        global_model = WeightInformedScoreAxisMask(global_cfg)
        global_model.eval()
        global_model.model = ConstantGenerator(torch.tensor([[10.0, -10.0, 10.0]]))
        global_output = global_model(weight_params, logits)

        per_axis_cfg = self.preset(
            input_dim=4,
            output_dim=3,
            model_type=PerAxisScoreMaskConfig,
            mask_dimension_option=MaskDimensionOptions.ROW,
        )
        per_axis_model = PerAxisScoreMask(per_axis_cfg)
        per_axis_model.eval()
        per_axis_model.model = ConstantGenerator(
            torch.tensor([[10.0, -10.0, 10.0, -10.0]])
        )
        per_axis_output = per_axis_model(weight_params, logits)

        top_slice_cfg = self.preset(
            input_dim=4,
            output_dim=3,
            model_type=TopSliceAxisMaskConfig,
            mask_dimension_option=MaskDimensionOptions.ROW,
        )
        top_slice_model = TopSliceAxisMask(top_slice_cfg)
        top_slice_model.eval()
        top_slice_model.model = ConstantGenerator(
            torch.tensor([[10.0, 10.0, -10.0, 10.0]])
        )
        top_slice_output = top_slice_model(weight_params, logits)

        diagonal_cfg = self.preset(
            input_dim=4,
            output_dim=3,
            model_type=DiagonalAxisMaskConfig,
            mask_dimension_option=MaskDimensionOptions.ROW,
        )
        diagonal_model = DiagonalAxisMask(diagonal_cfg)
        diagonal_model.eval()
        diagonal_model.model = ConstantGenerator(torch.tensor([[0.0]]))
        diagonal_output = diagonal_model(weight_params, logits)

        outputs = [global_output, per_axis_output, top_slice_output, diagonal_output]
        for i in range(len(outputs)):
            for j in range(i + 1, len(outputs)):
                with self.subTest(i=i, j=j):
                    self.assertFalse(torch.allclose(outputs[i], outputs[j], atol=1e-6))

    def test_batch_semantics_allow_different_sample_masks_for_global_score(self):
        cfg = self.preset(
            input_dim=4,
            output_dim=3,
            model_type=WeightInformedScoreAxisMaskConfig,
            mask_dimension_option=MaskDimensionOptions.ROW,
        )
        model = WeightInformedScoreAxisMask(cfg)
        model.eval()
        logits = torch.zeros(2, 4)
        weight_params = torch.tensor(
            [
                [
                    [3.0, 3.0, 0.1],
                    [0.2, 0.2, 0.2],
                    [2.0, 2.0, 0.1],
                    [0.1, 0.1, 0.1],
                ],
                [
                    [0.1, 3.0, 3.0],
                    [0.2, 0.2, 0.2],
                    [0.1, 2.0, 2.0],
                    [0.1, 0.1, 0.1],
                ],
            ]
        )
        mask_logits = torch.tensor(
            [
                [10.0, 10.0, -10.0],
                [-10.0, 10.0, 10.0],
            ]
        )
        model.model = ConstantGenerator(mask_logits)

        output = model(weight_params, logits)

        self.assertFalse(torch.allclose(output[0], output[1], atol=1e-6))
        self.assertTrue(torch.allclose(output[0, 1], torch.zeros_like(output[0, 1])))
        self.assertTrue(torch.allclose(output[1, 1], torch.zeros_like(output[1, 1])))

    def test_batch_semantics_allow_different_sample_masks_for_per_axis_score(self):
        cfg = self.preset(
            input_dim=4,
            output_dim=3,
            model_type=PerAxisScoreMaskConfig,
            mask_dimension_option=MaskDimensionOptions.ROW,
        )
        model = PerAxisScoreMask(cfg)
        model.eval()
        logits = torch.zeros(2, 4)
        weight_params = torch.tensor(
            [
                [
                    [1.0, 1.0, 1.0],
                    [2.0, 2.0, 2.0],
                    [3.0, 3.0, 3.0],
                    [4.0, 4.0, 4.0],
                ],
                [
                    [5.0, 5.0, 5.0],
                    [6.0, 6.0, 6.0],
                    [7.0, 7.0, 7.0],
                    [8.0, 8.0, 8.0],
                ],
            ]
        )
        mask_logits = torch.tensor(
            [
                [10.0, -10.0, 10.0, -10.0],
                [-10.0, 10.0, -10.0, 10.0],
            ]
        )
        model.model = ConstantGenerator(mask_logits)

        output = model(weight_params, logits)

        self.assertFalse(torch.allclose(output[0], output[1], atol=1e-6))
        self.assertTrue(torch.allclose(output[0, 1], torch.zeros_like(output[0, 1])))
        self.assertTrue(torch.allclose(output[1, 0], torch.zeros_like(output[1, 0])))

    def test_batch_semantics_allow_different_sample_masks_for_top_slice(self):
        cfg = self.preset(
            input_dim=4,
            output_dim=3,
            model_type=TopSliceAxisMaskConfig,
            mask_dimension_option=MaskDimensionOptions.ROW,
        )
        model = TopSliceAxisMask(cfg)
        model.eval()
        logits = torch.zeros(2, 4)
        weight_params = torch.tensor(
            [
                [
                    [1.0, 1.0, 1.0],
                    [2.0, 2.0, 2.0],
                    [3.0, 3.0, 3.0],
                    [4.0, 4.0, 4.0],
                ],
                [
                    [5.0, 5.0, 5.0],
                    [6.0, 6.0, 6.0],
                    [7.0, 7.0, 7.0],
                    [8.0, 8.0, 8.0],
                ],
            ]
        )
        mask_logits = torch.tensor(
            [
                [10.0, 10.0, -10.0, 10.0],
                [10.0, -10.0, 10.0, 10.0],
            ]
        )
        model.model = ConstantGenerator(mask_logits)

        output = model(weight_params, logits)

        self.assertFalse(torch.allclose(output[0], output[1], atol=1e-6))
        self.assertTrue(torch.allclose(output[0, 2], torch.zeros_like(output[0, 2])))
        self.assertTrue(torch.allclose(output[1, 1], torch.zeros_like(output[1, 1])))

    def test_top_slice_transition_width_produces_gradual_falloff(self):
        cfg = self.preset(
            input_dim=6,
            output_dim=3,
            model_type=TopSliceAxisMaskConfig,
            mask_dimension_option=MaskDimensionOptions.ROW,
            mask_transition_width=4.0,
        )
        model = TopSliceAxisMask(cfg)
        model.eval()
        logits = torch.zeros(1, 6)
        weight_params = torch.ones(1, 6, 3)
        mask_logits = torch.tensor([[10.0, 10.0, 10.0, -10.0, 10.0, 10.0]])
        model.model = ConstantGenerator(mask_logits)

        output = model(weight_params, logits)
        expected = self._expected_top_slice_output(
            weight_params,
            mask_logits,
            MaskDimensionOptions.ROW,
            cfg.mask_threshold,
            cfg.mask_surrogate_scale,
            transition_width=4.0,
        )

        self.assertTrue(torch.allclose(output, expected, atol=1e-6))
        row_norms = output[0].abs().sum(dim=-1)
        self.assertGreater(row_norms[2].item(), row_norms[3].item())
        self.assertGreater(row_norms[3].item(), row_norms[4].item())

    def test_huge_transition_widths_have_finite_half_mask_limit(self):
        cases = (
            (TopSliceAxisMaskConfig, torch.zeros(1, 2)),
            (DiagonalAxisMaskConfig, torch.zeros(1, 1)),
        )
        logits = torch.zeros(1, 2)
        weight_params = torch.ones(1, 2, 3)

        for config_cls, generator_output in cases:
            with self.subTest(config_cls=config_cls.__name__):
                cfg = self.preset(
                    input_dim=2,
                    output_dim=3,
                    model_type=config_cls,
                    mask_surrogate_scale=0.0,
                    mask_transition_width=1.0e100,
                )
                model = cfg.build()
                model.model = ConstantGenerator(generator_output)

                actual = model(weight_params, logits)

                torch.testing.assert_close(
                    actual,
                    torch.full_like(weight_params, 0.5),
                )
                self.assertTrue(torch.isfinite(actual).all())

    def test_top_slice_transition_width_one_uses_cumprod(self):
        cfg = self.preset(
            input_dim=4,
            output_dim=3,
            model_type=TopSliceAxisMaskConfig,
            mask_dimension_option=MaskDimensionOptions.ROW,
            mask_transition_width=1.0,
        )
        model = TopSliceAxisMask(cfg)
        model.eval()
        logits = torch.zeros(1, 4)
        weight_params = torch.ones(1, 4, 3)
        mask_logits = torch.tensor([[10.0, 10.0, -10.0, 10.0]])
        model.model = ConstantGenerator(mask_logits)

        output = model(weight_params, logits)
        expected = self._expected_top_slice_output(
            weight_params,
            mask_logits,
            MaskDimensionOptions.ROW,
            cfg.mask_threshold,
            cfg.mask_surrogate_scale,
            transition_width=1.0,
        )

        self.assertTrue(torch.allclose(output, expected, atol=1e-6))
        self.assertTrue(torch.allclose(output[0, 2], torch.zeros_like(output[0, 2])))
        self.assertTrue(torch.allclose(output[0, 3], torch.zeros_like(output[0, 3])))

    def test_top_slice_transition_width_none_uses_cumprod(self):
        cfg = self.preset(
            input_dim=4,
            output_dim=3,
            model_type=TopSliceAxisMaskConfig,
            mask_dimension_option=MaskDimensionOptions.ROW,
        )
        model = TopSliceAxisMask(cfg)
        model.eval()
        logits = torch.zeros(1, 4)
        weight_params = torch.ones(1, 4, 3)
        mask_logits = torch.tensor([[10.0, 10.0, -10.0, 10.0]])
        model.model = ConstantGenerator(mask_logits)

        output = model(weight_params, logits)
        expected = self._expected_top_slice_output(
            weight_params,
            mask_logits,
            MaskDimensionOptions.ROW,
            cfg.mask_threshold,
            cfg.mask_surrogate_scale,
        )

        self.assertTrue(torch.allclose(output, expected, atol=1e-6))
        self.assertTrue(torch.allclose(output[0, 2], torch.zeros_like(output[0, 2])))
        self.assertTrue(torch.allclose(output[0, 3], torch.zeros_like(output[0, 3])))

    def test_diagonal_mask_custom_transition_width(self):
        for width in (1.0, 4.0, 8.0):
            with self.subTest(width=width):
                cfg = self.preset(
                    input_dim=4,
                    output_dim=4,
                    model_type=DiagonalAxisMaskConfig,
                    mask_transition_width=width,
                )
                model = DiagonalAxisMask(cfg)
                model.eval()
                logits = torch.zeros(1, 4)
                weight_params = torch.ones(1, 4, 4)
                mask_logits = torch.tensor([[0.0]])
                model.model = ConstantGenerator(mask_logits)

                output = model(weight_params, logits)
                expected = self._expected_diagonal_output(
                    weight_params,
                    mask_logits,
                    cfg.mask_threshold,
                    cfg.mask_surrogate_scale,
                    transition_width=width,
                )
                self.assertTrue(torch.allclose(output, expected, atol=1e-6))

    def test_tiny_diagonal_transition_width_has_finite_hard_transition_limit(self):
        cfg = self.preset(
            input_dim=2,
            output_dim=3,
            model_type=DiagonalAxisMaskConfig,
            mask_surrogate_scale=0.0,
            mask_transition_width=1.0e-100,
        )
        model = cfg.build()
        keep_fraction = torch.tensor(0.4)
        generator_output = torch.logit(keep_fraction).reshape(1, 1)
        model.model = ConstantGenerator(generator_output)
        logits = torch.zeros(1, 2)
        weight_params = torch.ones(1, 2, 3, requires_grad=True)

        actual = model(weight_params, logits)
        expected = torch.tensor([[[1.0, 0.5, 0.0], [0.5, 0.0, 0.0]]])

        torch.testing.assert_close(actual, expected)
        self.assertTrue(torch.isfinite(actual).all())
        actual.sum().backward()
        self.assertIsNotNone(weight_params.grad)
        self.assertTrue(torch.isfinite(weight_params.grad).all())

    def test_diagonal_mask_default_transition_width_matches_explicit_two(self):
        default_cfg = self.preset(
            input_dim=4,
            output_dim=4,
            model_type=DiagonalAxisMaskConfig,
            mask_transition_width=None,
        )
        explicit_cfg = self.preset(
            input_dim=4,
            output_dim=4,
            model_type=DiagonalAxisMaskConfig,
            mask_transition_width=2.0,
        )
        default_model = DiagonalAxisMask(default_cfg)
        explicit_model = DiagonalAxisMask(explicit_cfg)
        default_model.eval()
        explicit_model.eval()
        logits = torch.zeros(1, 4)
        weight_params = torch.ones(1, 4, 4)
        mask_logits = torch.tensor([[0.0]])
        default_model.model = ConstantGenerator(mask_logits)
        explicit_model.model = ConstantGenerator(mask_logits)

        default_output = default_model(weight_params, logits)
        explicit_output = explicit_model(weight_params, logits)

        self.assertTrue(torch.allclose(default_output, explicit_output, atol=1e-6))

    def test_diagonal_wider_transition_produces_more_partial_scores(self):
        logits = torch.zeros(1, 8)
        weight_params = torch.ones(1, 8, 8)
        mask_logits = torch.tensor([[0.0]])

        narrow_cfg = self.preset(
            input_dim=8,
            output_dim=8,
            model_type=DiagonalAxisMaskConfig,
            mask_transition_width=0.5,
        )
        narrow_model = DiagonalAxisMask(narrow_cfg)
        narrow_model.eval()
        narrow_model.model = ConstantGenerator(mask_logits)
        narrow_output = narrow_model(weight_params, logits)

        wide_cfg = self.preset(
            input_dim=8,
            output_dim=8,
            model_type=DiagonalAxisMaskConfig,
            mask_transition_width=8.0,
        )
        wide_model = DiagonalAxisMask(wide_cfg)
        wide_model.eval()
        wide_model.model = ConstantGenerator(mask_logits)
        wide_output = wide_model(weight_params, logits)

        narrow_near_binary = (
            (narrow_output.abs() < 1e-3) | (narrow_output > 0.9)
        ).sum()
        wide_near_binary = ((wide_output.abs() < 1e-3) | (wide_output > 0.9)).sum()
        self.assertGreater(narrow_near_binary.item(), wide_near_binary.item())

    def test_invalid_mask_transition_width_raises(self):
        for invalid_width in (-1.0, 0.0):
            with self.subTest(width=invalid_width):
                cfg = self.preset(
                    model_type=TopSliceAxisMaskConfig,
                    mask_transition_width=invalid_width,
                )
                with self.assertRaises(ValueError):
                    cfg.build()

    def test_gradients_flow_through_top_slice_transition_path(self):
        cfg = self.preset(
            input_dim=4,
            output_dim=3,
            model_type=TopSliceAxisMaskConfig,
            mask_threshold=0.2,
            mask_surrogate_scale=5.0,
            mask_transition_width=4.0,
        )
        model = cfg.build()
        logits = torch.randn(2, 4)
        weight_params = torch.randn(2, 4, 3, requires_grad=True)
        loss = model(weight_params, logits).pow(2).sum()
        loss.backward()

        grads = [param.grad for param in model.parameters() if param.requires_grad]
        nonzero_grads = [
            grad for grad in grads if grad is not None and grad.abs().sum() > 0
        ]
        self.assertTrue(len(nonzero_grads) > 0)
        self.assertIsNotNone(weight_params.grad)

    def test_build_creates_model_for_each_leaf_config(self):
        for config_cls, _ in self.mask_cases():
            with self.subTest(config_cls=config_cls.__name__):
                model = self.preset(config_cls=config_cls).build()
                self.assertIsInstance(model, AxisMaskAbstract)

    def test_obsolete_enums_removed(self):
        for name in (
            "DynamicDiagonalOptions",
            "DynamicBiasOptions",
            "AxisMaskOptions",
        ):
            self.assertFalse(
                hasattr(options, name),
                f"{name} should be removed from options module",
            )

    def test_build_maps_each_leaf_config_to_distinct_mask_class(self):
        for config_cls, model_cls in self.mask_cases():
            with self.subTest(config_cls=config_cls.__name__):
                cfg = self.preset(config_cls=config_cls)
                self.assertIsInstance(cfg.build(), model_cls)

    def test_abstract_mask_config_cannot_build(self):
        cfg = self.preset(config_cls=AxisMaskConfig)

        with self.assertRaises(ValueError) as raised:
            cfg.build()

        self.assertEqual(
            str(raised.exception),
            "AxisMaskConfig is abstract and has no registered AxisMask class; "
            "instantiate a concrete leaf config instead.",
        )

    def test_concrete_constructor_applies_overrides_without_mutating_source(self):
        source = self.preset(
            model_type=PerAxisScoreMaskConfig,
            mask_threshold=0.25,
            mask_surrogate_scale=3.0,
            mask_floor=0.0,
        )
        overrides = PerAxisScoreMaskConfig(
            mask_threshold=0.75,
            mask_floor=0.2,
        )

        model = PerAxisScoreMask(source, overrides)

        self.assertIsNot(model.cfg, source)
        self.assertEqual(model.mask_threshold, 0.75)
        self.assertEqual(model.mask_surrogate_scale, 3.0)
        self.assertEqual(model.mask_floor, 0.2)
        self.assertEqual(source.mask_threshold, 0.25)
        self.assertEqual(source.mask_floor, 0.0)

    def test_missing_leaf_fields_report_the_exact_config_owner(self):
        dimensioned_configs = (
            WeightInformedScoreAxisMaskConfig,
            PerAxisScoreMaskConfig,
            TopSliceAxisMaskConfig,
        )
        for config_cls in dimensioned_configs:
            with self.subTest(config_cls=config_cls.__name__, field="dimension"):
                cfg = self.preset(config_cls=config_cls)
                cfg.mask_dimension_option = None

                with self.assertRaises(ValueError) as raised:
                    cfg.build()

                self.assertEqual(
                    str(raised.exception),
                    "mask_dimension_option is required for "
                    f"{config_cls.__name__}, received None",
                )

        for config_cls, _ in self.mask_cases():
            with self.subTest(config_cls=config_cls.__name__, field="model_config"):
                cfg = self.preset(config_cls=config_cls)
                cfg.model_config = None

                with self.assertRaises(ValueError) as raised:
                    cfg.build()

                self.assertEqual(
                    str(raised.exception),
                    f"model_config is required for {config_cls.__name__}, "
                    "received None",
                )

    def test_mask_dimension_field_absent_on_full_matrix_masks(self):
        for config_cls in (
            OuterProductMaskConfig,
            BroadcastSumMaskConfig,
            DiagonalAxisMaskConfig,
        ):
            with self.subTest(config_cls=config_cls.__name__):
                with self.assertRaises(TypeError):
                    config_cls(
                        input_dim=4,
                        output_dim=3,
                        mask_threshold=0.5,
                        mask_surrogate_scale=5.0,
                        mask_floor=0.0,
                        mask_dimension_option=MaskDimensionOptions.ROW,
                        model_config=self.preset().model_config,
                    )

    def test_mask_transition_width_field_absent_on_non_transition_leaves(self):
        for config_cls in (
            WeightInformedScoreAxisMaskConfig,
            PerAxisScoreMaskConfig,
            OuterProductMaskConfig,
            BroadcastSumMaskConfig,
        ):
            with self.subTest(config_cls=config_cls.__name__):
                with self.assertRaises(TypeError):
                    config_cls(
                        input_dim=4,
                        output_dim=3,
                        mask_threshold=0.5,
                        mask_surrogate_scale=5.0,
                        mask_floor=0.0,
                        mask_transition_width=2.0,
                        model_config=self.preset().model_config,
                    )

    def test_invalid_mask_threshold_raises(self):
        cfg = self.preset(mask_threshold=1.5)

        with self.assertRaises(ValueError):
            cfg.build()

    def test_invalid_negative_mask_threshold_raises(self):
        cfg = self.preset(mask_threshold=-0.1)

        with self.assertRaises(ValueError):
            cfg.build()

    def test_invalid_mask_surrogate_scale_raises(self):
        cfg = self.preset(mask_surrogate_scale=-0.1)

        with self.assertRaises(ValueError):
            cfg.build()

    def test_invalid_mask_floor_raises(self):
        for invalid_mask_floor in (-0.1, 1.0):
            with self.subTest(mask_floor=invalid_mask_floor):
                cfg = self.preset(mask_floor=invalid_mask_floor)

                with self.assertRaises(ValueError):
                    cfg.build()

    def test_mask_floor_is_applied_inside_the_hard_mask(self):
        cfg = self.preset(
            input_dim=4,
            output_dim=3,
            model_type=PerAxisScoreMaskConfig,
            mask_dimension_option=MaskDimensionOptions.ROW,
            mask_floor=0.2,
        )
        model = PerAxisScoreMask(cfg)
        model.eval()
        logits = torch.zeros(1, 4)
        weight_params = torch.tensor(
            [[[1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [3.0, 3.0, 3.0], [4.0, 4.0, 4.0]]]
        )
        mask_logits = torch.tensor([[10.0, -10.0, 10.0, -10.0]])
        model.model = ConstantGenerator(mask_logits)

        output = model(weight_params, logits)
        expected = self._expected_per_axis_output(
            weight_params,
            mask_logits,
            MaskDimensionOptions.ROW,
            cfg.mask_threshold,
            cfg.mask_surrogate_scale,
            cfg.mask_floor,
        )

        self.assertTrue(torch.allclose(output, expected, atol=1e-6))
        dropped_axis_score = torch.sigmoid(mask_logits[0, 1])
        dropped_row_scale = cfg.mask_floor * torch.sigmoid(
            cfg.mask_surrogate_scale * (dropped_axis_score - cfg.mask_threshold)
        )
        self.assertTrue(
            torch.allclose(
                output[0, 1],
                weight_params[0, 1] * dropped_row_scale,
                atol=1e-6,
            )
        )

    def test_per_axis_score_supports_unbatched_weight_matrices(self):
        cfg = self.preset(
            input_dim=4,
            output_dim=3,
            model_type=PerAxisScoreMaskConfig,
            mask_dimension_option=MaskDimensionOptions.ROW,
        )
        model = PerAxisScoreMask(cfg)
        model.eval()
        logits = torch.zeros(1, 4)
        weight_params = torch.tensor(
            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0], [1.0, 1.0, 1.0]]
        )
        mask_logits = torch.tensor([[10.0, -10.0, 10.0, -10.0]])
        model.model = ConstantGenerator(mask_logits)

        output = model(weight_params, logits)
        expected = self._expected_per_axis_output(
            weight_params,
            mask_logits,
            MaskDimensionOptions.ROW,
            cfg.mask_threshold,
            cfg.mask_surrogate_scale,
        )

        self.assertEqual(tuple(output.shape), (1, 4, 3))
        self.assertTrue(torch.allclose(output, expected, atol=1e-6))

    def test_invalid_dimensions_raise(self):
        cfg = WeightInformedScoreAxisMaskConfig(
            input_dim=0,
            output_dim=3,
            mask_dimension_option=MaskDimensionOptions.ROW,
            model_config=self.preset().model_config,
            mask_threshold=0.5,
            mask_surrogate_scale=5.0,
            mask_floor=0.0,
        )

        with self.assertRaises(ValueError):
            cfg.build()

    def test_validate_generator_model_raises_on_unknown_generator_type(self):
        class InvalidGeneratorConfig:
            def build(self, overrides):
                return nn.Identity()

        cfg = self.preset(model_type=WeightInformedScoreAxisMaskConfig)
        model = WeightInformedScoreAxisMask(cfg)
        model.model_config = InvalidGeneratorConfig()

        with self.assertRaises(TypeError) as raised:
            model._init_model(1)

        self.assertEqual(
            str(raised.exception),
            "Expected model_config.build(...) to return a Layer, Sequential, or "
            "LayerStack, received Identity.",
        )

    def test_gradients_flow_to_generator_parameters_for_all_enabled_options(self):
        batch_size = 2
        input_dim = 4
        output_dim = 3

        for config_cls, _ in self.mask_cases():
            with self.subTest(config_cls=config_cls.__name__):
                torch.manual_seed(0)
                cfg = self.preset(
                    input_dim=input_dim,
                    output_dim=output_dim,
                    config_cls=config_cls,
                    mask_threshold=0.5,
                    mask_surrogate_scale=5.0,
                )
                model = cfg.build()
                torch.manual_seed(123)
                logits = torch.randn(batch_size, input_dim)
                weight_params = torch.randn(
                    batch_size, input_dim, output_dim, requires_grad=True
                )
                loss = model(weight_params, logits).pow(2).sum()
                loss.backward()

                grads = [
                    param.grad for param in model.parameters() if param.requires_grad
                ]
                nonzero_grads = [
                    grad for grad in grads if grad is not None and grad.abs().sum() > 0
                ]
                self.assertTrue(len(nonzero_grads) > 0)
                self.assertIsNotNone(weight_params.grad)

    def test_option_matrix_forward_shapes(self):
        batch_size = 2
        input_dims = [4, 3]
        output_dims = [3, 5]

        for config_cls, _ in self.mask_cases():
            for mask_dimension_option in MaskDimensionOptions:
                for input_dim, output_dim in zip(
                    input_dims,
                    output_dims,
                    strict=True,
                ):
                    with self.subTest(
                        config_cls=config_cls.__name__,
                        mask_dimension_option=mask_dimension_option,
                        input_dim=input_dim,
                        output_dim=output_dim,
                    ):
                        cfg = self.preset(
                            input_dim=input_dim,
                            output_dim=output_dim,
                            config_cls=config_cls,
                            mask_dimension_option=mask_dimension_option,
                        )
                        model = cfg.build()
                        logits = torch.randn(batch_size, input_dim)
                        weight_params = torch.randn(batch_size, input_dim, output_dim)
                        output = model(weight_params, logits)
                        self.assertEqual(
                            output.shape, (batch_size, input_dim, output_dim)
                        )


class TestOuterProductMask(unittest.TestCase):
    def _build_outer_product_model(
        self,
        input_dim: int,
        output_dim: int,
        mask_threshold: float = 0.5,
        mask_surrogate_scale: float = 10.0,
        mask_floor: float = 0.0,
    ) -> OuterProductMask:
        cfg = TestAxisMaskHandlers().preset(
            input_dim=input_dim,
            output_dim=output_dim,
            model_type=OuterProductMaskConfig,
            mask_threshold=mask_threshold,
            mask_surrogate_scale=mask_surrogate_scale,
            mask_floor=mask_floor,
        )
        return cfg.build()

    def test_outer_product_mask_matches_exact_sigmoid_and_floor_math(self):
        batch_size = 2
        input_dim = 2
        output_dim = 3
        threshold = 0.55
        floor_value = 0.25
        model = self._build_outer_product_model(
            input_dim,
            output_dim,
            mask_threshold=threshold,
            mask_surrogate_scale=0.0,
            mask_floor=floor_value,
        )
        input_vectors = torch.tensor([[0.0, 1.0], [2.0, -1.0]])
        output_vectors = torch.tensor([[1.0, -2.0, 0.5], [0.5, 1.0, -1.0]])
        model.input_model = ConstantGenerator(input_vectors)
        model.output_model = ConstantGenerator(output_vectors)
        weight_params = torch.arange(
            1,
            batch_size * input_dim * output_dim + 1,
            dtype=torch.float32,
        ).view(batch_size, input_dim, output_dim)
        logits = torch.zeros(batch_size, input_dim)

        output = model(weight_params, logits)

        scores = torch.sigmoid(
            torch.einsum("bi,bj->bij", input_vectors, output_vectors)
        )
        hard_mask = (scores >= threshold).to(dtype=scores.dtype)
        adjusted_hard_mask = floor_value + (1.0 - floor_value) * hard_mask
        expected = weight_params * adjusted_hard_mask * scores
        torch.testing.assert_close(output, expected)

    def test_per_sample_mask_differs(self):
        batch_size = 2
        input_dim = 3
        output_dim = 3
        model = self._build_outer_product_model(input_dim, output_dim)
        input_logits = torch.tensor(
            [
                [5.0, -5.0, 5.0],
                [5.0, 5.0, -5.0],
            ]
        )
        output_logits = torch.tensor(
            [
                [5.0, -5.0, 5.0],
                [5.0, -5.0, 5.0],
            ]
        )
        model.input_model = ConstantGenerator(input_logits)
        model.output_model = ConstantGenerator(output_logits)
        weight_params = torch.ones(batch_size, input_dim, output_dim)
        logits = torch.randn(batch_size, input_dim)
        output = model(weight_params, logits)

        sample_zero_pattern = (output[0] > 1e-3).float()
        sample_one_pattern = (output[1] > 1e-3).float()
        self.assertFalse(torch.equal(sample_zero_pattern, sample_one_pattern))

    def test_zero_threshold_keeps_all_cells(self):
        batch_size = 2
        input_dim = 4
        output_dim = 5
        model = self._build_outer_product_model(
            input_dim,
            output_dim,
            mask_threshold=0.0,
            mask_surrogate_scale=0.0,
        )
        weight_params = torch.ones(batch_size, input_dim, output_dim)
        logits = torch.randn(batch_size, input_dim)
        output = model(weight_params, logits)
        self.assertTrue(torch.all(output > 0.0))

    def test_high_threshold_sparsifies(self):
        batch_size = 2
        input_dim = 3
        output_dim = 3
        model = self._build_outer_product_model(
            input_dim,
            output_dim,
            mask_threshold=0.99,
            mask_surrogate_scale=20.0,
        )
        positive_logits = torch.full((batch_size, input_dim), 0.1)
        negative_logits = torch.full((batch_size, output_dim), -10.0)
        model.input_model = ConstantGenerator(positive_logits)
        model.output_model = ConstantGenerator(negative_logits)
        weight_params = torch.ones(batch_size, input_dim, output_dim)
        logits = torch.randn(batch_size, input_dim)
        output = model(weight_params, logits)
        zero_count = (output.abs() < 1e-6).sum().item()
        total_count = output.numel()
        self.assertGreater(zero_count, total_count // 2)

    def test_floor_attenuates_dropped_cells(self):
        batch_size = 1
        input_dim = 3
        output_dim = 3
        floor_value = 0.25
        model = self._build_outer_product_model(
            input_dim,
            output_dim,
            mask_threshold=0.99,
            mask_surrogate_scale=20.0,
            mask_floor=floor_value,
        )
        positive_logits = torch.full((batch_size, input_dim), 0.1)
        negative_logits = torch.full((batch_size, output_dim), -10.0)
        model.input_model = ConstantGenerator(positive_logits)
        model.output_model = ConstantGenerator(negative_logits)
        weight_params = torch.ones(batch_size, input_dim, output_dim)
        logits = torch.randn(batch_size, input_dim)
        output = model(weight_params, logits)
        self.assertTrue(torch.all(output > 0.0))
        self.assertTrue(torch.all(output <= weight_params * 1.0 + 1e-6))
        self.assertTrue(torch.any(output < floor_value + 1e-3))

    def test_gradient_flow_through_both_generators(self):
        batch_size = 2
        input_dim = 4
        output_dim = 5
        model = self._build_outer_product_model(
            input_dim,
            output_dim,
            mask_threshold=0.5,
            mask_surrogate_scale=5.0,
        )
        weight_params = torch.randn(
            batch_size, input_dim, output_dim, requires_grad=True
        )
        logits = torch.randn(batch_size, input_dim, requires_grad=True)
        output = model(weight_params, logits)
        output.sum().backward()
        input_grads = [
            param.grad
            for param in model.input_model.parameters()
            if param.requires_grad
        ]
        output_grads = [
            param.grad
            for param in model.output_model.parameters()
            if param.requires_grad
        ]
        self.assertTrue(any(grad is not None for grad in input_grads))
        self.assertTrue(any(grad is not None for grad in output_grads))
        self.assertIsNotNone(weight_params.grad)


class TestPairedAxisMasks(unittest.TestCase):
    def test_broadcast_sum_masks_rectangular_weights_before_applying_the_floor(self):
        mask_config = TestAxisMaskHandlers().preset(
            config_cls=BroadcastSumMaskConfig,
            input_dim=2,
            output_dim=3,
            mask_threshold=0.55,
            mask_surrogate_scale=0.0,
            mask_floor=0.25,
        )
        model = mask_config.build()
        model.input_model = ConstantGenerator(torch.tensor([[1.0, -1.0]]))
        model.output_model = ConstantGenerator(torch.tensor([[2.0, -1.0, -2.0]]))
        weights = torch.arange(1.0, 7.0).reshape(2, 3)
        expected_scores = torch.sigmoid(
            torch.tensor([[[3.0, 0.0, -1.0], [1.0, -2.0, -3.0]]])
        )
        expected_gate = torch.tensor([[[1.0, 0.25, 0.25], [1.0, 0.25, 0.25]]])

        torch.testing.assert_close(
            model(weights, torch.zeros(1, 2)),
            weights * expected_scores * expected_gate,
        )

    def test_both_paired_masks_build_and_call_one_shared_generator(self):
        test_cases = (
            (OuterProductMaskConfig, [[4.0, -2.0], [-2.0, 1.0]]),
            (BroadcastSumMaskConfig, [[4.0, 1.0], [1.0, -2.0]]),
        )
        for config_cls, scores in test_cases:
            with self.subTest(config_cls=config_cls.__name__):
                dual_config = TestAxisMaskHandlers().preset(
                    config_cls=config_cls,
                    input_dim=2,
                    output_dim=2,
                    mask_threshold=0.0,
                    mask_surrogate_scale=0.0,
                )
                shared_config = replace(dual_config, share_generator_flag=True)
                augmentation = AdaptiveParameterAugmentationConfig(
                    input_dim=2, output_dim=2, mask_config=shared_config
                ).build()
                model = augmentation.mask_model
                self.assertEqual(list(model._modules), ["model"])

                dual = shared_config.build(config_cls(share_generator_flag=False))
                self.assertEqual(list(dual._modules), ["input_model", "output_model"])
                self.assertEqual(
                    tuple(dual.state_dict()), tuple(dual_config.build().state_dict())
                )
                self.assertTrue(shared_config.share_generator_flag)

                model.model = ConstantGenerator(torch.tensor([[2.0, -1.0]]))
                generator_calls = []
                with model.model.register_forward_hook(
                    lambda *_, generator_calls=generator_calls: generator_calls.append(
                        True
                    )
                ):
                    masked = model(torch.ones(2, 2), torch.zeros(1, 2))
                self.assertEqual(generator_calls, [True])
                torch.testing.assert_close(
                    masked, torch.sigmoid(torch.tensor([scores]))
                )

    def test_shared_generators_require_square_dimensions_and_a_boolean_flag(self):
        for config_cls in (OuterProductMaskConfig, BroadcastSumMaskConfig):
            with self.subTest(config_cls=config_cls.__name__):
                rectangular = TestAxisMaskHandlers().preset(config_cls=config_cls)
                shared = replace(rectangular, share_generator_flag=True)
                with self.assertRaisesRegex(ValueError, "matching input and output"):
                    shared.build()
                invalid = replace(rectangular, share_generator_flag=1)
                with self.assertRaisesRegex(
                    TypeError, "share_generator_flag must be bool"
                ):
                    invalid.build()
