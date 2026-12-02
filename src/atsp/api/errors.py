"""One error shape for every API failure: {"error": {"code", "message", "details"}}."""

from typing import Any


class ApiError(Exception):
    def __init__(
        self, status: int, code: str, message: str, details: Any | None = None
    ):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.details = details

    def body(self) -> dict:
        return {
            "error": {
                "code": self.code,
                "message": self.message,
                "details": self.details,
            }
        }
