"""Actionable errors: every failure states the cause and a suggestion."""

from __future__ import annotations


class CadError(ValueError):
    """Error meant to be shown to an agent: `cause` + `hint` (what to do instead)."""

    def __init__(self, cause: str, hint: str = "") -> None:
        self.cause = cause
        self.hint = hint
        super().__init__(f"{cause} Hint: {hint}" if hint else cause)

    def to_dict(self) -> dict[str, str]:
        return {"error": self.cause, "hint": self.hint}
