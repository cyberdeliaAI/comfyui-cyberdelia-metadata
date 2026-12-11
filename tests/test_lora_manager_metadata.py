import asyncio
import hashlib
import json

from test_execution_capture import MetadataHostTests, advanced_workflow


def row(name, strength="0.75", **fields):
    return {"name": name, "strength": strength, "active": True, **fields}


class LoraManagerMetadataTests(MetadataHostTests):
    def setUp(self):
        super().setUp()
        self.lora_files = {}
        self.folders.get_filename_list = lambda kind: list(self.lora_files)
        unet = self.directory / "example.safetensors"
        unet.write_bytes(b"fixture UNET")
        self.folders.get_full_path = lambda kind, name: {
            "loras": self.lora_files, "unet": {unet.name: str(unet)},
        }.get(kind, {}).get(name)
        self.manager_class = "Lora Loader (LoraManager)"

    def add_lora(self, filename, content):
        path = self.directory / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        self.lora_files[filename] = str(path)
        return hashlib.sha256(content).hexdigest()[:10]

    def render_parameters(self, loras, scope="full", text="portrait"):
        prompt = advanced_workflow(42)
        sampler = prompt["sampler"]
        sampler["class_type"] = "ClownsharKSampler_Beta"
        sampler["inputs"].update(model=["manager", 0], seed=42)
        prompt["manager"] = {"class_type": self.manager_class, "inputs": {
            "model": ["unet", 0], "loras": loras,
        }}
        prompt["unet"] = {"class_type": "UNETLoader", "inputs": {"unet_name": "example.safetensors"}}
        prompt["decode"] = {"class_type": "VAEDecode", "inputs": {"samples": ["sampler", 0]}}
        prompt["save"]["inputs"]["images"] = ["decode", 0]
        prompt["text"]["inputs"]["text"] = text

        async def run_nodes(graph):
            return await self.save(graph, metadata_scope=scope)

        executor = self.async_executor(run_nodes)
        _, chunks = asyncio.run(executor.execute_async(prompt, "lora"))
        return chunks["parameters"]

    def test_single_full_path_row_is_captured_in_both_metadata_scopes(self):
        digest = self.add_lora("intended/portrait.v2.pt", b"expected model")
        other = self.add_lora("other/portrait.v2.safetensors", b"different model")
        for scope in ("full", "parameters_only"):
            with self.subTest(scope=scope):
                parameters = self.render_parameters([row(r"intended\portrait.v2")], scope)
                self.assertIn("<lora:portrait.v2:0.75>", parameters)
                self.assertIn(f'Lora hashes: "portrait.v2: {digest}"', parameters)
                self.assertIn("Lora_0 name: portrait.v2", parameters)
                self.assertNotIn(other, parameters)

    def test_legacy_wrapper_json_and_single_rows(self):
        digest = self.add_lora("folder/legacy.safetensors", b"legacy")
        entry = row("legacy")
        del entry["active"]
        for widget_value in (
            {"__value__": [entry]}, entry, json.dumps([entry]),
            json.dumps({"__value__": [entry]}),
        ):
            with self.subTest(widget_value=widget_value):
                parameters = self.render_parameters(widget_value)
                self.assertIn("<lora:legacy:0.75>", parameters)
                self.assertIn(f'Lora hashes: "legacy: {digest}"', parameters)

    def test_disabled_missing_and_invalid_rows_do_not_shift_later_hashes(self):
        self.add_lora("disabled.safetensors", b"disabled")
        digest = self.add_lora("subfolder/active.ckpt", b"active")
        rows = [
            {"name": "disabled", "strength": 1, "active": False},
            row("missing", "-0.25", clipStrength=0),
            row("", "1.5"),
            row("subfolder/active.ckpt", 0, clipStrength="0.2"),
        ]
        parameters = self.render_parameters(rows)
        self.assertIn("<lora:missing:-0.25> <lora:active:0>", parameters)
        self.assertIn(f'Lora hashes: "active: {digest}"', parameters)
        self.assertNotIn("Lora_0 hash", parameters)
        self.assertIn(f"Lora_1 hash: {digest}", parameters)
        self.assertNotIn("disabled", parameters)

        meta = self.capture.MetaField
        fields = self.capture.CAPTURE_FIELD_LIST[self.manager_class]
        clip_selector = fields[meta.LORA_STRENGTH_CLIP]["selector"]
        self.assertEqual(clip_selector("manager", None, {}, {}, None, ({"loras": [rows]},)), [0, "0.2"])

    def test_ambiguous_basename_keeps_tag_without_claiming_a_hash(self):
        self.add_lora("one/portrait.safetensors", b"one")
        self.add_lora("two/portrait.safetensors", b"two")
        parameters = self.render_parameters([row("portrait")])
        self.assertIn("<lora:portrait:0.75>", parameters)
        self.assertNotIn("Lora hashes", parameters)
        self.assertNotIn("Lora_0 hash", parameters)

    def test_existing_prompt_tag_is_preserved_once_when_hash_is_unavailable(self):
        parameters = self.render_parameters(
            [row("folder/missing", "-0.50")],
            text="portrait <lora:folder/missing:-0.5:0.2>",
        )
        self.assertEqual(parameters.splitlines()[0], "portrait <lora:missing:-0.5:0.2>")
        self.assertNotIn("Lora hashes", parameters)

    def test_unhashed_lora_from_other_integration_does_not_need_hash_row(self):
        meta = self.capture.MetaField
        metadata = {
            meta.LORA_MODEL_NAME: [("first", "missing.safetensors"), ("second", "known.safetensors")],
            meta.LORA_STRENGTH_MODEL: [("first", 0.1), ("second", 0.2)],
            meta.LORA_MODEL_HASH: [("second", "1234567890")],
        }
        tags, hashes, _ = self.capture.Capture.get_lora_strings_and_hashes(metadata)
        self.assertEqual(tags, ["<lora:missing:0.1>", "<lora:known:0.2>"])
        self.assertEqual(hashes, "known: 1234567890")
