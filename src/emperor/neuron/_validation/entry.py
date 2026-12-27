from emperor.neuron._validation.common import NeuronValidationMixin
from emperor.sampler import CentroidRouterConfig, RouterConfig, SamplerConfig


class EntrySamplerValidator(NeuronValidationMixin):
    @staticmethod
    def validate_terminal_router(sampler: SamplerConfig) -> None:
        if isinstance(sampler.router_config, CentroidRouterConfig):
            raise ValueError(
                "Centroid Terminals require a separate entry_sampler_config."
            )

    @classmethod
    def validate_explicit_sampler(cls, sampler: object, count: int) -> None:
        if not isinstance(sampler, SamplerConfig):
            raise TypeError(
                "entry_sampler_config must be a SamplerConfig for "
                f"NeuronClusterConfig, got {type(sampler).__name__}."
            )
        cls.validate_entry_sampler_dimensions(sampler, count)
        if sampler.router_config is not None:
            cls.validate_entry_router_dimensions(sampler.router_config, count)

    @classmethod
    def validate_entry_sampler_dimensions(
        cls,
        sampler_config: SamplerConfig,
        initialized_entry_count: int,
    ) -> None:
        cls.validate_positive_integer(
            "entry_sampler_config.num_experts",
            sampler_config.num_experts,
        )
        if sampler_config.num_experts != initialized_entry_count:
            raise ValueError(
                "entry_sampler_config.num_experts must equal the initialized "
                "entry coordinate count, received "
                f"num_experts={sampler_config.num_experts} and "
                f"entry_coordinate_count={initialized_entry_count}."
            )
        cls.validate_positive_integer(
            "entry_sampler_config.top_k",
            sampler_config.top_k,
        )
        assert sampler_config.top_k is not None
        if sampler_config.top_k > initialized_entry_count:
            raise ValueError(
                "entry_sampler_config.top_k cannot exceed the initialized entry "
                "coordinate count, received "
                f"top_k={sampler_config.top_k} and "
                f"entry_coordinate_count={initialized_entry_count}."
            )

    @classmethod
    def validate_entry_router_dimensions(
        cls,
        router_config: object,
        initialized_entry_count: int,
    ) -> None:
        if not isinstance(router_config, RouterConfig):
            raise TypeError(
                "entry_sampler_config.router_config must be a RouterConfig for "
                "NeuronClusterConfig, got "
                f"{type(router_config).__name__}."
            )
        cls.validate_positive_integer(
            "entry_sampler_config.router_config.num_experts",
            router_config.num_experts,
        )
        if router_config.num_experts != initialized_entry_count:
            raise ValueError(
                "entry_sampler_config.router_config.num_experts must equal the "
                "initialized entry coordinate count, received "
                f"num_experts={router_config.num_experts} and "
                f"entry_coordinate_count={initialized_entry_count}."
            )

    @staticmethod
    def validate_entry_logit_width(
        sampler_config: SamplerConfig, input_dim: int
    ) -> None:
        required_width = sampler_config.required_logit_width()
        if input_dim != required_width:
            raise ValueError(
                "Routerless entry sampler requires input_dim to equal its logit width, "
                f"received input_dim={input_dim} and required_logit_width={required_width}."
            )
