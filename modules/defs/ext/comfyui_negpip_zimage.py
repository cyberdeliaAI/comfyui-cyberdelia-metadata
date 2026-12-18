"""Metadata integration for NegPiP Prompt (Multi-Model & MOSS)."""

from ..meta import MetaField


NEGPIP_CLASSES = ("ZImageNegPipPrompt", "MOSSNegPipPrompt")

CAPTURE_FIELD_LIST = {
    name: {
        MetaField.POSITIVE_PROMPT: {"field_name": "positive"},
        MetaField.NEGATIVE_PROMPT: {"field_name": "negative"},
    } for name in NEGPIP_CLASSES
}
