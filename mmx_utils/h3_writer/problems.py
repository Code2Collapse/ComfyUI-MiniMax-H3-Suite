"""The errors of the writer window's routes (ours): one sentence, the item it is about, and what fixes it."""

from __future__ import annotations

STATUS = {
    "bad_request": 400, "unknown_reference": 400, "too_many_references": 400, "empty_brief": 400,
    "bad_key_name": 400, "file_not_allowed": 400,
    "not_local": 403, "address_blocked": 403, "consent_needed": 403,
    "target_missing": 404, "unknown_capture": 404, "unknown_job": 404, "file_missing": 404,
    "unknown_version": 404, "unknown_preset": 404, "built_in": 409, "no_folder": 409,
    "unknown_sequence": 404, "sequence_changed": 409,
    "capture_stale": 409, "capture_not_ready": 409, "queue_busy": 409, "role_needed": 409,
    "too_large": 413,
    "target_muted": 422, "target_unsupported": 422, "model_cannot_see": 422, "missing_node_type": 422,
    "internal": 500, "ollama_unreachable": 502, "provider_error": 502, "timeout": 504,
    "cancelled": 409, "graph_failed": 502,          # only inside a capture or job reply, never an HTTP error
}


class Problem(Exception):
    def __init__(self, code: str, message: str, item: str = "", action: str = "none", label: str = "", **extra):
        super().__init__(message)
        self.code, self.message = code, message
        self.status = STATUS[code]
        self.item, self.fix = item, {"action": action, "label": label, **extra}

    def as_dict(self) -> dict:
        return {"code": self.code, "message": self.message, "item": self.item, "fix": self.fix}


def from_writer(message: str, provider: str = "") -> Problem:
    """A sentence of the writing code -> the code and the button that helps. Unknown ones stay provider_error."""
    low = message.lower()
    if "timed out" in low:
        return Problem("timeout", message, provider, "retry", "Try again")
    if "ollama" in low and "cannot reach" in low:
        return Problem("ollama_unreachable", message, "Ollama", "start_ollama", "Start Ollama, then try again")
    if "cannot take images" in low or "may not accept images" in low:
        return Problem("model_cannot_see", message, provider, "pick_model", "Pick a model that sees pictures")
    if "has no model" in low or "cannot refine" in low or "name the " in low:
        return Problem("provider_error", message, provider, "pick_model", "Pick a model")
    if "doesn't exist. connect that reference" in low or "removed or unavailable media" in low:
        return Problem("unknown_reference", message, action="none")
    if low.startswith("write a brief"):
        return Problem("empty_brief", message, "brief")
    return Problem("provider_error", message, provider, "retry", "Try again")
