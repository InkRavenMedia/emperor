class MixtureAttentionConfigValidator:
    @staticmethod
    def validate_expert_config(experts: object, mode: str) -> None:
        if experts is None:
            raise ValueError(f"{mode} attention requires experts_config.")
