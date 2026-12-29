from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor

from emperor._validation import ConfigurationVisit
from emperor.transformer.sequence_expansion._validation.state import (
    ExpansionStateValidator,
)

if TYPE_CHECKING:
    from emperor.config import ConfigBase
    from emperor.layers import RecurrentCompositionConfig
    from emperor.transformer.sequence_expansion._config import SequenceExpansionConfig
    from emperor.transformer.sequence_expansion._model import SequenceExpansion


class SequenceExpansionValidator(ExpansionStateValidator):
    @classmethod
    def validate_growth_state(cls, state: object) -> None:
        from emperor.transformer import TransformerDecoderLayerState
        from emperor.transformer.sequence_expansion._state import SequenceExpansionState

        if not isinstance(state, SequenceExpansionState):
            raise TypeError(
                "Scheduled expansion requires a transformer sequence state."
            )
        if isinstance(state, TransformerDecoderLayerState):
            cls._validate_decoder_masks(state)
        elif getattr(state, "attention_mask", None) is not None:
            raise ValueError(
                "Scheduled growth requires padding masks without arbitrary pairwise restrictions."
            )

    @classmethod
    def validate_hierarchy(cls, root: object) -> None:
        """Check effective ownership before materializing any predictors or slots."""
        from emperor.layers import LayerStackConfig, RecurrentCompositionConfig
        from emperor.transformer.sequence_expansion import (
            ExpansionOwner,
            SequenceExpansionConfig,
        )

        parents: dict[str, ConfigBase] = {}
        declarations: dict[str, SequenceExpansionConfig] = {}
        for visit in ConfigurationVisit.walk(root, "model", resolve_boundaries=False):
            config = visit.config
            if hasattr(config, "neuron_config") or isinstance(
                config, (LayerStackConfig, RecurrentCompositionConfig)
            ):
                parents[visit.path] = config
                continue
            if not isinstance(config, SequenceExpansionConfig):
                continue
            ancestors = [
                (path, parent)
                for path, parent in parents.items()
                if visit.path.startswith(path + ".")
            ]
            if not ancestors:
                continue
            key, outer = ancestors[0]
            previous = declarations.setdefault(key, config)
            if (previous.policy or config.policy) and previous != config:
                raise ValueError(f"Conflicting expansion owners or schedules in {key}.")
            if config.policy is None:
                continue
            cls.validate_template(config)
            policy = config.policy
            if not policy.enabled:
                continue
            if any(
                isinstance(parent, LayerStackConfig)
                and getattr(parent.layer_config, "sequence_expansion_config", None)
                is not None
                for _, parent in ancestors[:-1]
            ):
                raise ValueError(
                    f"Nested expansion at {visit.path} would spend the same budget twice."
                )
            if hasattr(outer, "neuron_config"):
                visitor = ConfigurationVisit(key, outer, None, "")
                validate = getattr(visitor.validator, "validate_expansion", None)
                if not callable(validate):
                    raise ValueError(f"{key} cannot own sequence expansion.")
                validate(outer)
                continue
            if policy.owner is ExpansionOwner.NEURON:
                raise ValueError(
                    "NEURON expansion requires a whole-sequence cluster owner."
                )
            loops = [
                item
                for _, item in ancestors
                if isinstance(item, RecurrentCompositionConfig)
            ]
            if len(loops) > 1:
                raise ValueError(
                    "Scheduled expansion cannot belong to nested recurrent loops."
                )
            if loops:
                cls.validate_recurrent_placement(
                    config, path=visit.path, recurrent_config=loops[0]
                )
            elif policy.owner is ExpansionOwner.RECURRENT:
                raise ValueError("RECURRENT expansion requires a recurrent owner.")
            if policy.owner is ExpansionOwner.LAYER:
                stack = ancestors[-1][1]
                if (
                    not isinstance(stack, LayerStackConfig)
                    or stack.layer_config is None
                ):
                    raise ValueError("LAYER expansion requires a transformer stack.")
                from emperor.layers import LayerStack

                LayerStack.VALIDATOR.validate_expansion(stack, config)

    @staticmethod
    def validate_fixed_token_output(config: ConfigBase, operation: str) -> None:
        for visit in ConfigurationVisit.walk(config, operation):
            if getattr(visit.config, "sequence_expansion_config", None) is not None:
                raise ValueError(
                    f"{operation} requires unchanged token positions and sequence "
                    "lengths, but Sequence Expansion changes them. Disable expansion "
                    "on this output stack or use an expansion-aware task."
                )

    @staticmethod
    def validate_recurrent_placement(
        config: SequenceExpansionConfig,
        *,
        path: str,
        recurrent_config: RecurrentCompositionConfig,
    ) -> None:
        from emperor.layers import AdditiveResidualConfig, AttentionResidualConfig

        if config.policy is not None:
            from emperor.layers import (
                EnergyDescentRecurrentConfig,
                FixedPointRecurrentConfig,
                FlowReasoningRecurrentConfig,
                HierarchicalReasoningModelRecurrentConfig,
                InnerThinkingRecurrentConfig,
                MultiRateRecurrentConfig,
                RecurrentIterationSchedule,
                RecurrentLayerConfig,
                TinyRecursiveModelRecurrentConfig,
            )
            from emperor.transformer.sequence_expansion import ExpansionOwner

            policy = config.policy
            if policy.owner is ExpansionOwner.DISABLED:
                return
            entry_only = (
                MultiRateRecurrentConfig,
                FixedPointRecurrentConfig,
                EnergyDescentRecurrentConfig,
                FlowReasoningRecurrentConfig,
            )
            if isinstance(recurrent_config, entry_only) and not policy.on_entry:
                raise ValueError(
                    f"{type(recurrent_config).__name__} owns fixed solver state. Expand once on recurrent entry."
                )
            if (
                isinstance(recurrent_config, InnerThinkingRecurrentConfig)
                and recurrent_config.compression_config is not None
            ):
                raise ValueError(
                    "Inner thinking compresses selected subsets. Full-sequence expansion needs a dense transition or no recurrent compression."
                )
            if type(recurrent_config) not in (
                *entry_only,
                InnerThinkingRecurrentConfig,
                RecurrentLayerConfig,
                TinyRecursiveModelRecurrentConfig,
                HierarchicalReasoningModelRecurrentConfig,
            ):
                raise ValueError(
                    f"{type(recurrent_config).__name__} uses private positions or fixed state that cannot be resized by scheduled expansion."
                )
            if policy.owner is ExpansionOwner.NEURON:
                raise ValueError("Neuron expansion requires a whole-sequence cluster.")
            compression = recurrent_config.compression_config
            if compression is not None and compression.requires_fixed_sequence:
                raise ValueError(
                    "Sequence Expansion requires variable-length recurrent compression."
                )
            if recurrent_config.smooth_iteration_growth_flag:
                raise ValueError(
                    "Scheduled expansion cannot mix provisional recurrent depths with different budgets."
                )
            bounds = RecurrentIterationSchedule.describe(recurrent_config)
            if bounds.untracked(
                bounds.maximum_iterations * bounds.transitions_per_iteration
            ):
                raise ValueError(
                    "Scheduled expansion requires full gradients. Set no_gradient_transition_count=0 and omit gradient_transition_count to train early positions."
                )
            if not policy.on_entry:
                if (
                    policy.owner is ExpansionOwner.RECURRENT
                    and policy.first > bounds.maximum_iterations
                ):
                    raise ValueError("No eligible recurrent expansion event.")
                if (
                    recurrent_config.halting_config is not None
                    or recurrent_config.stopping_config is not None
                ):
                    raise ValueError(
                        "Use recurrent entry expansion before creating a halting accumulator."
                    )
            if recurrent_config.residual_config is not None and type(
                recurrent_config.residual_config
            ) not in (AdditiveResidualConfig, AttentionResidualConfig):
                raise ValueError(
                    "SequenceExpansion requires additive or attention recurrent residuals."
                )
            if policy.owner is ExpansionOwner.LAYER and (
                recurrent_config.gate_config or recurrent_config.memory_config
            ):
                raise ValueError(
                    "Layer expansion cannot resize recurrent gates or memory inside a transition."
                )
            return

        if recurrent_config.compression_config is not None:
            raise ValueError(
                f"Sequence Expansion inside a compressed recurrent block changes slot positions at {path}."
            )
        for name in ("halting_config", "memory_config", "gate_config"):
            if getattr(recurrent_config, name, None) is not None:
                raise ValueError(
                    f"SequenceExpansion does not support recurrent {name} at {path}."
                )
        residual = recurrent_config.residual_config
        if residual is not None and type(residual) is not AdditiveResidualConfig:
            raise ValueError(
                "SequenceExpansion supports additive recurrent residual connections only."
            )

    @classmethod
    def validate_config(cls, cfg: SequenceExpansionConfig) -> None:
        if type(cfg.embedding_dim) is not int or cfg.embedding_dim <= 0:
            raise ValueError(
                "SequenceExpansion embedding_dim must be a positive integer."
            )
        cls.validate_template(cfg)

    @classmethod
    def validate_template(cls, cfg: object) -> None:
        from emperor.transformer.sequence_expansion._config import (
            SequenceExpansionConfig,
        )

        if not isinstance(cfg, SequenceExpansionConfig):
            raise TypeError(
                "sequence_expansion_config must be SequenceExpansionConfig or None."
            )
        cls.validate_policy(cfg)
        if cfg.policy is not None and not cfg.policy.enabled:
            return
        if type(cfg.max_new_tokens) is not int or cfg.max_new_tokens <= 0:
            raise ValueError(
                "SequenceExpansion max_new_tokens must be a positive integer."
            )
        if (
            cfg.policy is None
            or cfg.policy.fixed_count is None
            or cfg.model_config is not None
        ):
            cls._validate_predictor_config(cfg.model_config)
        cls._validate_position_config(cfg.positional_embedding_config)

    @staticmethod
    def validate_policy(cfg: SequenceExpansionConfig) -> None:
        from emperor.transformer.sequence_expansion._config import (
            ExpansionOwner,
            ExpansionPolicy,
        )

        p: object = getattr(cfg, "policy", None)
        if p is None:
            return
        if not isinstance(p, ExpansionPolicy) or not isinstance(
            getattr(p, "owner", None), ExpansionOwner
        ):
            raise TypeError(
                "SequenceExpansion requires an ExpansionPolicy with one ExpansionOwner."
            )
        for name in ("first", "skip", "cutoff", "budget", "max_length", "fixed_count"):
            value = getattr(p, name)
            if value is None and name not in ("first", "skip"):
                continue
            if type(value) is not int or value < (
                0 if name in ("skip", "budget") else 1
            ):
                raise ValueError(f"Invalid expansion {name}.")
        if p.cutoff is not None and p.cutoff < p.first:
            raise ValueError("Expansion cutoff precedes first event.")
        if type(p.on_entry) is not bool or type(p.allow_stop) is not bool:
            raise TypeError("Expansion on_entry and allow_stop must be bool.")
        if p.on_entry and (
            p.owner is not ExpansionOwner.RECURRENT
            or p.first != 1
            or p.skip
            or p.cutoff is not None
        ):
            raise ValueError(
                "Recurrent entry expansion cannot specify a step schedule."
            )
        if type(p.exploration) not in (int, float) or not 0 <= p.exploration <= 1:
            raise ValueError("Expansion exploration must be a probability.")
        if p.fixed_count is not None and (
            cfg.max_new_tokens is None
            or p.fixed_count > cfg.max_new_tokens
            or p.exploration
            or p.allow_stop
        ):
            raise ValueError(
                "Expansion fixed_count must fit max_new_tokens and excludes adaptive controls."
            )

    @staticmethod
    def _validate_predictor_config(config: object) -> None:
        from emperor.config import ConfigBase

        if config is None:
            raise ValueError(
                "SequenceExpansion model_config is required to predict token counts."
            )
        if not isinstance(config, ConfigBase):
            raise TypeError("SequenceExpansion model_config must be a ConfigBase.")

    @staticmethod
    def _validate_position_config(config: object) -> None:
        from emperor.embedding.absolute import (
            TextLearnedPositionalEmbeddingConfig,
            TextSinusoidalPositionalEmbeddingConfig,
        )

        if config is not None and not isinstance(
            config,
            (
                TextLearnedPositionalEmbeddingConfig,
                TextSinusoidalPositionalEmbeddingConfig,
            ),
        ):
            raise TypeError(
                "SequenceExpansion positional_embedding_config must supply learned "
                "or sinusoidal text positions, or None."
            )

    @staticmethod
    def validate_model(model: object) -> None:
        if not isinstance(model, torch.nn.Module):
            raise TypeError(
                "SequenceExpansion model_config must build a torch.nn.Module."
            )

    @classmethod
    def validate_prediction(
        cls, model: SequenceExpansion, state: object, context: Tensor
    ) -> None:
        from emperor.layers import LayerState

        if not isinstance(state, LayerState):
            raise TypeError("SequenceExpansion count predictor must return LayerState.")
        cls._validate_logits(state.hidden, context, model.count_classes)
        cls._validate_loss(state.loss, context)

    @staticmethod
    def _validate_logits(logits: object, context: Tensor, max_new_tokens: int) -> None:
        if (
            not isinstance(logits, torch.Tensor)
            or logits.shape != (context.size(0), max_new_tokens)
            or not logits.is_floating_point()
            or logits.device != context.device
            or not logits.isfinite().all()
        ):
            raise ValueError(
                "SequenceExpansion count predictor must return finite floating [batch, max_new_tokens] logits on the context device."
            )

    @staticmethod
    def _validate_loss(loss: object, context: Tensor) -> None:
        if loss is not None and (
            not isinstance(loss, torch.Tensor)
            or not loss.is_floating_point()
            or loss.device != context.device
            or not loss.isfinite().all()
        ):
            raise ValueError(
                "SequenceExpansion count predictor loss must be a finite floating tensor on the context device."
            )

    @classmethod
    def validate_inputs(
        cls,
        cfg: SequenceExpansion | SequenceExpansionConfig,
        hidden: Tensor,
        padding: Tensor | None,
    ) -> None:
        cls._validate_hidden(cfg.embedding_dim, hidden)
        cls._validate_padding_mask(hidden, padding)

    @staticmethod
    def _validate_hidden(embedding_dim: int | None, hidden: object) -> None:
        if (
            not isinstance(hidden, torch.Tensor)
            or hidden.ndim != 3
            or not hidden.is_floating_point()
            or hidden.size(-1) != embedding_dim
            or hidden.size(0) == 0
            or hidden.size(1) == 0
        ):
            raise ValueError(
                "SequenceExpansion requires nonempty floating [batch, sequence, embedding_dim] input."
            )
        if not hidden.isfinite().all():
            raise ValueError("SequenceExpansion hidden input must be finite.")

    @staticmethod
    def _validate_padding_mask(hidden: Tensor, padding: object) -> None:
        if padding is None:
            return
        if (
            not isinstance(padding, torch.Tensor)
            or padding.shape != hidden.shape[:2]
            or padding.device != hidden.device
        ):
            raise ValueError(
                "SequenceExpansion padding mask must match input shape and device."
            )
        if padding.dtype != torch.bool and (
            not padding.is_floating_point()
            or not ((padding == 0) | padding.isneginf()).all()
        ):
            raise ValueError(
                "SequenceExpansion padding mask must be Boolean or contain only 0/-inf."
            )
        if (padding != 0).all(dim=1).any():
            raise ValueError(
                "SequenceExpansion requires a valid context position in every sample."
            )

    @staticmethod
    def validate_event(
        hidden: Tensor,
        event: int,
        *,
        active: object = None,
        capacity: object = None,
        spent: object = None,
        explore: object = None,
    ) -> None:
        if type(event) is not int or event < 1:
            raise ValueError("Expansion events are one-based integers.")
        if explore is not None and type(explore) is not bool:
            raise TypeError("explore must be a bool or None.")
        for name, value, dtype in (
            ("active", active, torch.bool),
            ("capacity", capacity, torch.long),
            ("spent", spent, torch.long),
        ):
            if value is not None and (
                not isinstance(value, Tensor)
                or value.shape != (hidden.size(0),)
                or value.dtype != dtype
                or value.device != hidden.device
                or (dtype == torch.long and (value < 0).any())
            ):
                raise ValueError(
                    f"{name} requires one nonnegative {dtype} value per example on {hidden.device}."
                )

    @staticmethod
    def validate_position_offset(
        hidden: Tensor, padding_mask: Tensor, position_offset: object
    ) -> None:
        if position_offset is not None and (
            not isinstance(position_offset, torch.Tensor)
            or position_offset.shape != (hidden.size(0),)
            or position_offset.dtype != torch.long
            or position_offset.device != hidden.device
            or (position_offset < (~padding_mask).sum(1)).any()
        ):
            raise ValueError(
                "position_offset must contain valid full-sequence token counts."
            )
