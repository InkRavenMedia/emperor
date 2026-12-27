from __future__ import annotations

from collections.abc import MutableMapping, Sequence


class ConditionalDDPValidator:
    @staticmethod
    def validate_options_mapping(ddp_options: object, missing: object) -> None:
        if ddp_options is missing:
            raise RuntimeError(
                "The installed Lightning DDPStrategy does not expose the DDP "
                "configuration required by NeuronCluster conditional routing."
            )
        if not isinstance(ddp_options, MutableMapping):
            raise RuntimeError(
                "The installed Lightning DDPStrategy does not expose the DDP "
                "configuration as a mutable mapping required by NeuronCluster "
                "conditional routing."
            )

    @staticmethod
    def validate_routing_options(ddp_options: MutableMapping[str, object]) -> None:
        if ddp_options.get("static_graph") is True:
            raise RuntimeError(
                "NeuronCluster conditional routing, growth, and pruning require "
                "static_graph=False under DDP because the set of used parameters "
                "can change between batches."
            )
        if ddp_options.get("skip_all_reduce_unused_params") is True:
            raise RuntimeError(
                "NeuronCluster conditional routing requires "
                "skip_all_reduce_unused_params=False under DDP because unused "
                "parameters can differ between batches and ranks."
            )
        if ddp_options.get("find_unused_parameters") is False:
            raise RuntimeError(
                "NeuronCluster conditional routing requires "
                "find_unused_parameters=True under DDP; explicitly disabling it "
                "causes repeated backward passes to fail when routes skip neurons."
            )


class GradientReductionValidator:
    @staticmethod
    def validate_rank_manifests(
        manifest: Sequence[object], rank_manifests: Sequence[object]
    ) -> None:
        if any(rank_manifest != manifest for rank_manifest in rank_manifests):
            raise RuntimeError(
                "Distributed Neuron post-wrap parameter manifests differ across ranks; "
                "ordered roles, shapes, dtypes and trainability must agree."
            )

    @staticmethod
    def validate_gradient_layouts(contributions: list[list[int]]) -> None:
        if any(sparse for sparse, _, _ in contributions):
            raise RuntimeError(
                "Distributed Neuron growth does not support sparse gradients."
            )
