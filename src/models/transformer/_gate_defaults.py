from collections.abc import MutableMapping
from types import ModuleType

from model_runtime.packages.gate_composition import (
    SELECTOR,
    gate_parent,
    gate_setting,
    normalize_gate_stacks,
    validate_gate_compositions,
)


def resolve_gate_assignments(
    config: ModuleType, base: object, supplied: MutableMapping[str, object]
) -> tuple[tuple[str, object], ...]:
    assignments = dict(getattr(base, "_gate_assignments", ()))
    assignments.update(
        (key, value)
        for key, value in supplied.items()
        if gate_setting(key) and not key.endswith((SELECTOR, "stack_gate_flag"))
    )
    if base is None:
        return tuple(assignments.items())
    effective = assignments | dict(supplied)

    def include(prefix: str, options: object) -> None:
        layer = getattr(options, "layer_controller_options", options)
        recurrent = getattr(options, "recurrent_controller_options", options)
        for role, controls in (("", layer), ("recurrent_", recurrent)):
            scope = prefix + role
            parent = gate_parent(scope)
            switches = ("stack_gate_flag", "flag") if role else ("stack_gate_flag",)
            for suffix in switches:
                fallback = getattr(controls, role + suffix)
                if parent:
                    fallback = supplied.get(parent + suffix, fallback)
                effective.setdefault(scope + suffix, fallback)
            source = getattr(controls, role + "gate_stack_options", None)
            if source is not None:
                independent = "gate_stack_independent_flag"
                fallback = source.independent_flag
                if parent:
                    fallback = supplied.get(parent + independent, fallback)
                effective.setdefault(scope + independent, fallback)
                terminal = "gate_stack_apply_output_postprocessing_flag"
                if (
                    parent
                    and parent + terminal in supplied
                    and scope + terminal not in supplied
                ):
                    effective.pop(scope + terminal, None)
                    assignments.pop(scope + terminal, None)
            previous = getattr(controls, role + SELECTOR)
            if previous is None or not all(effective[scope + k] for k in switches):
                continue
            key = scope + SELECTOR
            if key in supplied and supplied[key] is not previous:
                raise ValueError(f"{key} conflicts with its inherited composition.")
            effective[key] = previous

    for scope, name in (
        ("", "encoder_options"),
        ("encoder_attn_", "encoder_attention_options"),
        ("decoder_self_attn_", "decoder_self_attention_options"),
        ("decoder_cross_attn_", "decoder_cross_attention_options"),
        ("encoder_ff_", "encoder_feed_forward_options"),
        ("decoder_ff_", "decoder_feed_forward_options"),
    ):
        include(scope, getattr(base, name))
    experts = getattr(base, "attention_expert_options", None)
    if experts is not None:
        include("expert_", experts.expert_path_options)
        include("router_", experts.router_path_options)
    validate_gate_compositions(config, effective)
    for key, value in normalize_gate_stacks(config, effective).items():
        if key not in effective:
            supplied[key] = value
    return tuple(assignments.items())
