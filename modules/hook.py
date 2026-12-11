from contextlib import contextmanager

from .runtime import PromptRun, current_run


@contextmanager
def capture_prompt(executor, prompt, prompt_id, extra_data=None, execute_outputs=None):
    # Child tasks running ComfyUI nodes inherit this prompt's capture state.
    if extra_data is None:
        extra_data = {}
    token = current_run.set(PromptRun(prompt, extra_data, executor))
    try:
        yield
    finally:
        current_run.reset(token)


def record_resolved_text(node_id, text, list_index=None):
    run = current_run.get()
    if run is None or not isinstance(text, str) or not text.strip():
        return

    node_key = str(node_id)
    if list_index is None:
        run.recorded_texts[node_key] = text
        return

    existing = run.recorded_texts.get(node_key)
    if isinstance(existing, list):
        values = existing
    elif isinstance(existing, str):
        values = [existing]
    else:
        values = []

    while len(values) <= list_index:
        values.append("")
    values[list_index] = text
    run.recorded_texts[node_key] = values
