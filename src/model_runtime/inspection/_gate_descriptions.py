from collections.abc import Iterator

_ROOT = "emperor.layers._composition.gate"
_PRODUCTS = (
    ("glu", "GLUGate", "sigmoid"),
    ("swiglu", "SwiGLUGate", "SiLU"),
    ("geglu", "GEGLUGate", "GELU"),
    ("reglu", "ReGLUGate", "ReLU"),
    ("bilinear", "BilinearGate", "identity"),
    ("singlu", "SinGLUGate", "sine"),
    ("tanh_glu", "TanhGLUGate", "tanh"),
    ("mish_glu", "MishGLUGate", "Mish"),
)
_VARIANTS = (
    (
        "parallel",
        "ParallelGate",
        "Projects the model input independently and combines it with the value.",
    ),
    (
        "residual_multiplicative",
        "ResidualMultiplicativeGate",
        "Modulates the value with one plus the projected gate.",
    ),
    (
        "partial",
        "PartialGate",
        "Modulates leading features and preserves the remaining channels.",
    ),
    (
        "adaptive_activation",
        "AdaptiveActivationGate",
        "Blends two activations with learned sigmoid probabilities.",
    ),
    *(
        (
            module,
            name,
            f"Multiplies the value by an independent projection with {activation} activation.",
        )
        for module, name, activation in _PRODUCTS
    ),
)


def gate_descriptions() -> Iterator[tuple[str, str]]:
    yield (
        f"{_ROOT}.core.LayerGate",
        "Combines a learned gate output with the current layer value by scaling or addition.",
    )
    yield (
        "emperor.layers._config.GateConfig",
        "Configures a layer gate network and how its output is composed with the current value.",
    )
    for module, name, description in _VARIANTS:
        yield f"{_ROOT}.variants.{module}.{name}", description
        yield f"{_ROOT}.config.{name}Config", f"Configures {name}. {description}"
