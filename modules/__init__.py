import asyncio
import functools
import inspect
import nodes as _comfy_nodes
from comfy_execution.utils import get_executing_context

from . import hook
import execution


def _wrap_prompt_executor(function):
    if inspect.iscoroutinefunction(function):
        @functools.wraps(function)
        async def async_run(*args, **kwargs):
            with hook.capture_prompt(*args, **kwargs):
                return await function(*args, **kwargs)
        return async_run

    @functools.wraps(function)
    def sync_run(*args, **kwargs):
        with hook.capture_prompt(*args, **kwargs):
            return function(*args, **kwargs)
    return sync_run


# ComfyUI 0.48 calls execute_async directly. On versions exposing it, the
# synchronous execute method delegates to it, so wrap the shared entry point.
_executor = execution.PromptExecutor
_entry_point = "execute_async" if hasattr(_executor, "execute_async") else "execute"
setattr(_executor, _entry_point, _wrap_prompt_executor(getattr(_executor, _entry_point)))


# ---------------------------------------------------------------------------
# Intercept CLIPTextEncode.encode at runtime to capture the *resolved* prompt
# text (after wildcard expansion, dynamic prompt generation, etc.).
# This is the most reliable source for the actual text that was encoded.
# ---------------------------------------------------------------------------
def _wrap_clip_text_encode():
    clip_text_encode = getattr(_comfy_nodes, "CLIPTextEncode", None)
    original_encode = getattr(clip_text_encode, "encode", None)
    if original_encode is None or getattr(original_encode, "__metadata_capture_wrapped__", False):
        return

    @functools.wraps(original_encode)
    def wrapped_encode(self, clip, text):
        try:
            context = get_executing_context()
            # get_executing_context() may be async in newer ComfyUI versions.
            # If it returns a coroutine or future, we can't await it from a
            # sync function — skip gracefully rather than crashing.
            if asyncio.iscoroutine(context) or asyncio.isfuture(context):
                return original_encode(self, clip, text)
            if context is not None:
                hook.record_resolved_text(context.node_id, text, context.list_index)
        except Exception:
            pass
        return original_encode(self, clip, text)

    wrapped_encode.__metadata_capture_wrapped__ = True
    clip_text_encode.encode = wrapped_encode


_wrap_clip_text_encode()
