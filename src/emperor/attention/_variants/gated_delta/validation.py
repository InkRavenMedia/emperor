from emperor.attention._ops.recurrent_validation import RecurrentMixerValidator


class GatedDeltaNetValidator(RecurrentMixerValidator):
    PROJECTION_ROLES = (*RecurrentMixerValidator.PROJECTION_ROLES, "decay", "write")
    OPTIONAL_FIELDS = RecurrentMixerValidator.OPTIONAL_FIELDS | {
        "decay_model_config",
        "write_model_config",
    }
