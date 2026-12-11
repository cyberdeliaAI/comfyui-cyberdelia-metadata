# https://github.com/willmiao/ComfyUI-Lora-Manager
import json
import os
import posixpath
from pathlib import PureWindowsPath

import folder_paths

from ..formatters import calc_lora_hash
from ..meta import MetaField


def _widget_rows(value):
    """Yield rows from the widget payload and ComfyUI's input-list wrapper."""
    if isinstance(value, dict):
        if "__value__" in value:
            yield from _widget_rows(value["__value__"])
        else:
            yield value
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _widget_rows(item)
    elif isinstance(value, str) and value.lstrip().startswith(("[", "{")):
        try:
            decoded = json.loads(value)
        except ValueError:
            return
        yield from _widget_rows(decoded)


def _active_rows(input_data):
    for row in _widget_rows(input_data[0].get("loras")):
        name = row.get("name")
        strength = row.get("strength")
        if (
            row.get("active", True) and isinstance(name, str) and name.strip()
            and isinstance(strength, (str, int, float)) and str(strength).strip()
        ):
            yield row


def _path_key(name):
    return posixpath.normpath(os.path.normcase(name).replace("\\", "/"))


def _resolve_filename(name, indexed_files):
    name = _path_key(name)
    if posixpath.isabs(name) or PureWindowsPath(name).drive:
        return None

    exact = []
    stems = []
    basenames = []
    basename = posixpath.basename(name)
    for filename, path in indexed_files:
        stem = posixpath.splitext(path)[0]
        if path == name:
            exact.append(filename)
        if stem == name:
            stems.append(filename)
        if basename in (posixpath.basename(path), posixpath.basename(stem)):
            basenames.append(filename)

    # Full relative paths take priority. For a legacy basename, a hash is
    # only safe when it points to one indexed file.
    matches = exact or stems or basenames
    return matches[0] if len(matches) == 1 else None


def get_lora_model_name_stack(node_id, obj, prompt, extra_data, outputs, input_data):
    return [row["name"] for row in _active_rows(input_data)]


def get_lora_strength_model_stack(node_id, obj, prompt, extra_data, outputs, input_data):
    return [row["strength"] for row in _active_rows(input_data)]


def get_lora_strength_clip_stack(node_id, obj, prompt, extra_data, outputs, input_data):
    return [row.get("clipStrength", row["strength"]) for row in _active_rows(input_data)]


def get_lora_model_hash_stack(node_id, obj, prompt, extra_data, outputs, input_data):
    rows = list(_active_rows(input_data))
    if not rows:
        return []

    indexed_files = [(name, _path_key(name)) for name in folder_paths.get_filename_list("loras")]
    filenames = (_resolve_filename(row["name"], indexed_files) for row in rows)
    # Keep one slot per active row so a missing file cannot shift later hashes.
    return [calc_lora_hash(filename) if filename else "" for filename in filenames]


CAPTURE_FIELD_LIST = {
    "Lora Loader (LoraManager)": {
        MetaField.LORA_MODEL_NAME: {"selector": get_lora_model_name_stack},
        MetaField.LORA_MODEL_HASH: {"selector": get_lora_model_hash_stack},
        MetaField.LORA_STRENGTH_MODEL: {"selector": get_lora_strength_model_stack},
        MetaField.LORA_STRENGTH_CLIP: {"selector": get_lora_strength_clip_stack},
    }
}
