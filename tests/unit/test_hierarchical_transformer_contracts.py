"""Hierarchical model contracts at construction and before child execution."""

from dataclasses import replace

import pytest
import torch

from emperor.attention import IndependentAttentionConfig, MixerAttentionConfig
from emperor.embedding.absolute import TextLearnedPositionalEmbeddingConfig
from emperor.embedding.hierarchical import END_OF_TOKEN
from emperor.experts import SparseTopKMixtureOfExpertsConfig
from emperor.layers import (
    InnerThinkingRecurrentConfig,
    LayerConfig,
    LayerStackConfig,
    LayerState,
)
from emperor.neuron import NeuronClusterConfig, NeuronSequenceRoutingOptions
from emperor.transformer.hierarchical import (
    HatV2Reference,
    HierarchicalLanguageModelBatch,
    HierarchicalTextCodec,
    HierarchicalTextGenerationOutput,
)
from emperor.transformer.hierarchical._language_model import HierarchicalLanguageModel


def reference(**overrides: int):
    options = dict(
        byte_dim=8,
        backbone_dim=8,
        byte_heads=2,
        backbone_heads=2,
        byte_layers=1,
        backbone_layers=1,
        max_token_bytes=8,
        sequence_length=4,
        batch_size=1,
        ffn_multiple=4,
    )
    return HatV2Reference(**(options | overrides)).build()


def batch_for(*texts):
    codec = HierarchicalTextCodec(8)
    examples = [next(codec.training_windows(text, 4)) for text in texts]
    return HierarchicalLanguageModelBatch.collate(examples)


def backbone_layer(config):
    return config.backbone_config.layer_config.layer_model_config


@pytest.mark.parametrize(
    "change, message",
    [
        ("mixer", "causal self-attention"),
        ("missing_length", "target_sequence_length"),
        ("incompatible_heads", "divisible"),
        ("odd_rotary", "even"),
    ],
)
def test_invalid_backbone_fails_before_parameter_initialization(change, message):
    config = reference(backbone_dim=6 if change == "odd_rotary" else 8)
    layer = backbone_layer(config)
    if change == "mixer":
        layer.self_attention_config = MixerAttentionConfig(batch_first_flag=True)
    if change == "missing_length":
        layer.self_attention_config.target_sequence_length = None
    if change == "incompatible_heads":
        layer.self_attention_config.num_heads = 3

    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match=message):
        config.build()
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("options", [False, 0, {}, []])
def test_generation_defaults_only_when_options_are_omitted(options):
    model = reference().build()
    with pytest.raises(TypeError, match="ByteGenerationOptions"):
        model.generate_text(options=options, max_new_bytes=0)
    with pytest.raises(TypeError, match="ByteGenerationOptions"):
        model.decoder.generate_token(torch.zeros(8), options=options, max_new_bytes=0)


@pytest.mark.parametrize(
    "change,error,match",
    [
        ("oversized_later_group", ValueError, "batch_size bound"),
        ("float_prefix", TypeError, "byte_prefix_ids"),
        ("oversized_prefix", ValueError, "byte_lengths"),
        ("reserved_symbol", ValueError, "reserved"),
        ("oversized_context", ValueError, "max_token_bytes"),
    ],
)
def test_invalid_batch_never_reaches_a_child_or_consumes_dropout(change, error, match):
    model = replace(reference(), dropout_probability=0.25).build()
    valid = batch_for("", "b")  # Each distinct length fits the bound of one.
    invalid = valid
    if change == "oversized_later_group":
        invalid = batch_for("", "a", "b")
    elif change == "float_prefix":
        invalid = replace(valid, byte_prefix_ids=valid.byte_prefix_ids.float())
    elif change == "oversized_prefix":
        invalid = replace(valid, byte_lengths=valid.byte_lengths + 8)
    elif change == "reserved_symbol":
        invalid = replace(
            valid, byte_prefix_ids=torch.full_like(valid.byte_prefix_ids, 255)
        )
    elif change == "oversized_context":
        invalid = replace(valid, context_texts=(("", ""), ("", "b" * 9)))

    calls = []
    for name in ("encoder", "backbone", "decoder"):
        getattr(model, name).register_forward_pre_hook(
            lambda module, args, label=name: calls.append(label)
        )

    before = torch.random.get_rng_state()
    with pytest.raises(error, match=match):
        model(invalid)
    assert calls == []
    assert torch.equal(before, torch.random.get_rng_state())

    output = model(valid)
    assert calls == ["encoder", "backbone", "backbone", "decoder"]
    assert torch.isfinite(output.logits).all()


def test_wrong_templates_and_reference_dimensions_fail_at_the_owner():
    owner = reference().registry_owner()
    with pytest.raises(TypeError, match="cfg must be HierarchicalLanguageModelConfig"):
        owner(object())
    with pytest.raises(TypeError, match="overrides"):
        reference().build(object())
    with pytest.raises(ValueError, match="ffn_multiple"):
        reference(ffn_multiple=0)


@pytest.mark.parametrize(
    "setting, value, error, message",
    [
        ("embedding_config", None, TypeError, "embedding_config"),
        ("decoding_config", None, TypeError, "decoding_config"),
        ("backbone_config", None, TypeError, "decoder stack"),
        ("backbone_config", LayerConfig(), TypeError, "decoder stack"),
        ("backbone_config", LayerStackConfig(), ValueError, "causal self-attention"),
        ("dropout_probability", 1, ValueError, "dropout_probability"),
        ("position_config", LayerConfig(), TypeError, "text positions"),
        (
            "position_config",
            TextLearnedPositionalEmbeddingConfig(num_embeddings=3),
            ValueError,
            "real backbone positions",
        ),
        (
            "embedding_normalization_config",
            LayerStackConfig(),
            TypeError,
            "LayerConfig",
        ),
        (
            "output_normalization_config",
            LayerConfig(input_dim=9),
            ValueError,
            "input_dim must equal",
        ),
    ],
)
def test_invalid_hierarchical_setting_reports_owner(setting, value, error, message):
    with pytest.raises(error, match=message):
        replace(reference(), **{setting: value}).build()


def test_resolving_dimensions_preserves_supplied_normalization_template():
    config = reference()
    config.output_normalization_config.input_dim = None
    first = config.build()
    second = config.build()
    assert config.output_normalization_config.input_dim is None
    assert first.cfg.output_normalization_config.input_dim == 8
    first.cfg.output_normalization_config.input_dim = 9
    assert second.cfg.output_normalization_config.input_dim == 8
    assert first.encoder.byte_embedding.weight is first.decoder.byte_embedding.weight
    assert (
        first.encoder.byte_embedding.weight is not second.encoder.byte_embedding.weight
    )


def test_encoder_and_decoder_byte_limits_must_agree():
    config = reference()
    config.decoding_config.max_token_bytes += 1
    with pytest.raises(ValueError, match="max_token_bytes must agree"):
        config.build()


def test_encoder_stack_is_not_a_causal_backbone():
    config = reference()
    config.backbone_config = config.embedding_config.encoder_config.encoder_stack_config
    with pytest.raises(ValueError, match="causal self-attention"):
        config.build()


def test_backbone_cannot_depend_on_a_separate_encoder():
    config = reference()
    backbone_layer(config).cross_attention_config = IndependentAttentionConfig()
    with pytest.raises(ValueError, match="cross-attention"):
        config.build()


@pytest.mark.parametrize(
    "field, value, error, message",
    [
        ("batch_first_flag", False, ValueError, "batch-first"),
        ("causal_attention_mask_flag", False, ValueError, "causal"),
        ("source_sequence_length", 3, ValueError, "source_sequence_length"),
        ("rotary_base", None, TypeError, "rotary"),
    ],
)
def test_backbone_attention_contract(field, value, error, message):
    config = reference()
    setattr(backbone_layer(config).self_attention_config, field, value)
    with pytest.raises(error, match=message):
        config.build()


@pytest.mark.parametrize(
    "stack, message",
    [
        (InnerThinkingRecurrentConfig(sampler_config=object()), "sampler_config"),
        (
            LayerStackConfig(
                layer_config=LayerConfig(
                    layer_model_config=SparseTopKMixtureOfExpertsConfig(
                        capacity_factor=1.0
                    )
                )
            ),
            "capacity_factor",
        ),
        (
            LayerStackConfig(layer_config=LayerConfig(memory_config=object())),
            "memory_config",
        ),
    ],
)
def test_backbone_rejects_batch_dependent_routing(stack, message):
    with pytest.raises(ValueError, match=message):
        replace(reference(), backbone_config=stack).build()


def test_cluster_owns_sequential_stack_and_preserves_causality():
    from tests.unit.test_neuron import NeuronTestCase

    config = reference(backbone_dim=4)
    neuron = NeuronTestCase().full_sampler_neuron_config(
        model_config=config.backbone_config
    )
    cluster = NeuronClusterConfig(
        x_axis_total_neurons=2,
        y_axis_total_neurons=1,
        z_axis_total_neurons=1,
        max_steps=2,
        sequence_routing_mode=NeuronSequenceRoutingOptions.SEQUENTIAL,
        neuron_config=neuron,
    )
    assert cluster.sequential_backbone_config() is config.backbone_config
    model = replace(config, backbone_config=cluster).build().eval()
    original = model(batch_for("a b")).logits
    perturbed = model(batch_for("a c")).logits
    torch.testing.assert_close(original[:3], perturbed[:3])
    with pytest.raises(ValueError, match="sequential routing"):
        replace(
            config,
            backbone_config=replace(
                cluster, sequence_routing_mode=NeuronSequenceRoutingOptions.LEARNED
            ),
        ).build()
    with pytest.raises(ValueError, match="nucleus"):
        replace(config, backbone_config=replace(cluster, neuron_config=None)).build()


@pytest.fixture
def model():
    return reference().build().eval()


def test_empty_and_malformed_batches_are_distinct(model):
    with pytest.raises(TypeError, match="HierarchicalLanguageModelBatch"):
        model(object())
    batch = batch_for("a")
    with pytest.raises(TypeError, match="attention_mask"):
        model(replace(batch, attention_mask=batch.attention_mask.float()))
    with pytest.raises(ValueError, match="nonempty"):
        model(replace(batch, attention_mask=batch.attention_mask[:0]))
    with pytest.raises(TypeError, match="bos_mask"):
        model(replace(batch, bos_mask=None))
    with pytest.raises(ValueError, match="select valid positions"):
        model(replace(batch, attention_mask=torch.zeros_like(batch.attention_mask)))
    with pytest.raises(ValueError, match="right padding"):
        model(
            replace(
                batch,
                attention_mask=torch.tensor([[False, True]]),
                bos_mask=torch.zeros_like(batch.bos_mask),
            )
        )
    with pytest.raises(ValueError, match="beginning"):
        model(replace(batch, bos_mask=torch.ones_like(batch.bos_mask)))
    with pytest.raises(ValueError, match="match the batch"):
        model(replace(batch, context_texts=(("",),)))
    with pytest.raises(ValueError, match="placeholder"):
        model(replace(batch, context_texts=(("x", "a"),)))
    padded = replace(
        batch,
        bos_mask=torch.zeros_like(batch.bos_mask),
        attention_mask=torch.zeros_like(batch.attention_mask),
    )
    assert model(padded).logits.shape == (0, 256)


def test_empty_input_and_invalid_examples_fail_during_collation():
    collate = HierarchicalLanguageModelBatch.collate
    with pytest.raises(ValueError, match="at least one example"):
        collate([])
    with pytest.raises(ValueError, match="at least one context"):
        collate([dict(context_texts=[])])
    with pytest.raises(ValueError, match="equal nonzero lengths"):
        collate([dict(context_texts=[""], target_texts=[], bos_mask=[True])])
    with pytest.raises(TypeError, match="BOS values"):
        collate([dict(context_texts=[""], target_texts=[""], bos_mask=[1])])
    with pytest.raises(ValueError, match="valid UTF-8"):
        collate([dict(context_texts=[""], target_texts=["\ud800"], bos_mask=[True])])
    with pytest.raises(ValueError, match="reserved"):
        collate([dict(context_texts=[""], target_texts=[b"\xff"], bos_mask=[True])])


def test_invalid_codec_controls_and_malformed_utf8():
    with pytest.raises(ValueError, match="max_token_bytes"):
        HierarchicalTextCodec(0)
    with pytest.raises(TypeError, match="split_long_tokens"):
        HierarchicalTextCodec(8, split_long_tokens=1)
    with pytest.raises(TypeError, match="string"):
        list(HierarchicalTextCodec(8).split_text(3))
    with pytest.raises(ValueError, match="sequence_length"):
        list(HierarchicalTextCodec(8).training_windows("", 0))
    for chunk in (True, False):
        with pytest.raises(ValueError, match="UTF-8"):
            list(HierarchicalTextCodec(8, split_long_tokens=chunk).split_text("\ud800"))


def test_invalid_continuations_are_rejected_before_sampling(model):
    result = model.generate_text("one", max_new_tokens=0)
    with pytest.raises(ValueError, match="already records"):
        model.generate_text(result, prompt_is_complete=True)
    with pytest.raises(ValueError, match="terminated"):
        model.generate_text(replace(result, stop_reason="end_of_document"))
    with pytest.raises(TypeError, match="raw bytes"):
        model.generate_text(replace(result, partial_token="one"))
    with pytest.raises(ValueError, match="agree"):
        model.generate_text(replace(result, partial_token=b"other"))


def test_generation_budget_and_context_limits(model):
    with pytest.raises(ValueError, match="max_new_tokens"):
        model.generate_text(max_new_tokens=-1)
    with pytest.raises(TypeError, match="prompt_is_complete"):
        model.generate_text(prompt_is_complete=0)
    with pytest.raises(TypeError, match="roll_context"):
        model.generate_text(roll_context=1)
    assert model.generate_text(max_new_tokens=0).stop_reason == "token_budget"
    assert model.generate_text(max_new_bytes=0).stop_reason == "byte_budget"
    assert model.generate_text("a b c d ").stop_reason == "context_limit"


def test_rolling_generation_bounds_conditioning_but_retains_token_history(model):
    contexts = []
    symbols = iter([ord("x"), END_OF_TOKEN, ord("y"), END_OF_TOKEN])

    def record_context(module, inputs):
        contexts.append(tuple(inputs[0][0]))

    def predict_symbol(module, inputs, output):
        logits = torch.zeros_like(output.logits)
        logits[-1, next(symbols)] = 20
        return replace(output, logits=logits)

    with (
        model.encoder.register_forward_pre_hook(record_context),
        model.decoder.register_forward_hook(predict_symbol),
    ):
        result = model.generate_text("a b c d e ", roll_context=True, max_new_tokens=2)

    assert contexts == [(b"b ", b"c ", b"d ", b"e "), (b"c ", b"d ", b"e ", b"x")]
    assert result.completed_tokens == (b"a ", b"b ", b"c ", b"d ", b"e ", b"x", b"y")
    assert result.data == b"a b c d e xy"
    assert result.stop_reason == "token_budget"


def test_invalid_generation_preserves_training_state(model):
    model.train()
    model.decoder.eval()
    before = [child.training for child in model.modules()]
    with pytest.raises(ValueError, match="reserved"):
        model.generate_text(
            HierarchicalTextGenerationOutput(b"\xff", "byte_budget", 0, 0, (), b"\xff")
        )
    assert [child.training for child in model.modules()] == before


def test_group_loss_weights_use_valid_tokens_including_groups_without_loss(model):
    class GroupBackbone(torch.nn.Module):
        def forward(self, state):
            width = state.hidden.shape[1]
            return LayerState(
                hidden=state.hidden,
                loss=None if width == 1 else state.hidden.new_tensor(3.0),
            )

    model.backbone = GroupBackbone()
    output = model(batch_for("", "b"))
    # One row contributes no loss. The two valid tokens in the other contribute 2/3.
    torch.testing.assert_close(output.loss, output.loss.new_tensor(2.0))


def test_batch_and_text_checks_receive_lengths_and_encoded_bytes() -> None:
    examples = [next(HierarchicalTextCodec(8).training_windows("é", 2))]
    validator = HierarchicalLanguageModelBatch.VALIDATOR
    assert validator.validate_examples(examples) is None
    assert validator.validate_encoded_tokens([b""], ["é".encode()]) is None
    assert HierarchicalTextCodec.VALIDATOR.validate_character_byte_count(2, 2) is None
    events = []

    class TrackingValidator(HierarchicalLanguageModelBatch.VALIDATOR):
        @staticmethod
        def validate_encoded_tokens(contexts, targets):
            events.append((contexts, targets))
            validator.validate_encoded_tokens(contexts, targets)

    class TrackingBatch(HierarchicalLanguageModelBatch):
        VALIDATOR = TrackingValidator

    batch = TrackingBatch.collate(examples)
    assert events == [([b"", "é".encode()], ["é".encode(), None])]
    assert batch.byte_count == 2
    assert examples[0]["target_texts"] == ["é", None]


def test_invalid_context_utf8_preserves_encoding_failure() -> None:
    with pytest.raises(ValueError, match="valid UTF-8 strings") as failure:
        HierarchicalLanguageModelBatch.collate(
            [dict(context_texts=["\ud800"], target_texts=[None], bos_mask=[False])]
        )
    assert isinstance(failure.value.__cause__, UnicodeEncodeError)


def test_validation_rejects_before_resolved_dimensions_escape_or_allocation() -> None:
    class RejectingAttention(HierarchicalLanguageModel.VALIDATOR):
        @classmethod
        def validate_attention_capacity(cls, attention, path, length):
            super().validate_attention_capacity(attention, path, length)
            raise RuntimeError("rejected resolved attention")

    class RejectingModel(HierarchicalLanguageModel):
        VALIDATOR = RejectingAttention

    config = reference()
    config.backbone_config.input_dim = None
    config.decoding_config.conditioning_dim = None
    before = torch.random.get_rng_state()
    with pytest.raises(RuntimeError, match="rejected resolved attention"):
        RejectingModel(config)
    assert config.backbone_config.input_dim is None
    assert config.decoding_config.conditioning_dim is None
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("role", ["backbone", "embedding", "decoding"])
def test_hierarchical_paths_require_real_attention(role):
    from emperor.transformer import DisabledSelfAttentionConfig
    from tests.support.hierarchical_decoding import decoder_config
    from tests.support.hierarchical_embedding import embedding_config

    disabled = DisabledSelfAttentionConfig(True, role != "embedding")
    if role == "backbone":
        config = reference()
        backbone_layer(config).self_attention_config = disabled
    elif role == "embedding":
        config = embedding_config()
        stack = config.encoder_config.encoder_stack_config
        stack.layer_config.layer_model_config.attention_config = disabled
    else:
        config = decoder_config()
        stack = config.decoder_config.decoder_stack_config
        stack.layer_config.layer_model_config.self_attention_config = disabled
    before = torch.random.get_rng_state()
    with pytest.raises((TypeError, ValueError), match="attention"):
        config.build()
    assert torch.equal(before, torch.random.get_rng_state())
