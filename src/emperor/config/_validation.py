class OptionValidator:
    @staticmethod
    def validate_member_name(
        name: str | None, member_name: str | None, owner_name: str
    ) -> None:
        if member_name is None:
            raise ValueError(f"Option '{name}' does not exist in {owner_name}.")
