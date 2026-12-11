from contextvars import ContextVar
from dataclasses import dataclass, field

from .node_ids import SAVE_IMAGE_NODE_CLASS


@dataclass
class PromptRun:
    prompt: dict
    extra_data: dict
    executor: object
    recorded_texts: dict = field(default_factory=dict)
    traces: dict = field(default_factory=dict)


current_run = ContextVar("metadata_prompt_run", default=None)


def find_save_node(prompt, node_id=None):
    if node_id not in prompt and str(node_id) in prompt:
        node_id = str(node_id)
    if prompt.get(node_id, {}).get("class_type") == SAVE_IMAGE_NODE_CLASS:
        return node_id
    return next(
        (key for key, node in prompt.items() if node.get("class_type") == SAVE_IMAGE_NODE_CLASS),
        None,
    )
