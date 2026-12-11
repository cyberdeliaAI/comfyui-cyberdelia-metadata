import asyncio
import importlib
import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from test_node_metadata import ROOT, _FakeTensor, _load_node_module


class MetadataHostTests(unittest.TestCase):
    def setUp(self):
        modules = patch.dict(sys.modules)
        modules.start()
        self.addCleanup(modules.stop)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.saved_pnginfo = []
        self.node = _load_node_module(self.directory, self.saved_pnginfo)
        self.package = self.node.__package__.rsplit(".", 1)[0]
        self.extension = sys.modules[self.package]
        self.extension.__package__ = self.package
        for name in ("capture", "trace", "utils", "utils.log"):
            del sys.modules[f"{self.package}.{name}"]
        config = types.ModuleType(f"{self.package}.config")
        config.NODE_CACHE_DIR = temp.name
        sys.modules[config.__name__] = config

        self.folders = sys.modules["folder_paths"]
        self.folders.get_folder_paths = lambda kind: []
        self.folders.get_full_path = lambda kind, name: None
        self.folders.get_save_image_path = lambda name, *args: (
            temp.name, name, 1, "", name
        )

        self.nodes = types.ModuleType("nodes")
        self.nodes.NODE_CLASS_MAPPINGS = {
            "CyberdeliaSaveImageWithMetaData": self.node.SaveImageWithMetaData,
        }
        sys.modules[self.nodes.__name__] = self.nodes
        self.host = types.ModuleType("execution")
        self.host.get_input_data = self._get_input_data
        sys.modules[self.host.__name__] = self.host
        sys.modules["comfy_execution"] = types.ModuleType("comfy_execution")
        graph = types.ModuleType("comfy_execution.graph")
        graph.DynamicPrompt = lambda prompt: prompt
        sys.modules[graph.__name__] = graph
        utils = types.ModuleType("comfy_execution.utils")
        utils.get_executing_context = lambda: None
        sys.modules[utils.__name__] = utils

        self.capture = importlib.import_module(f"{self.package}.capture")
        self.node.Capture = self.capture.Capture
        self.node.Trace = self.capture.Trace
        self.runtime = importlib.import_module(f"{self.package}.runtime")

    @staticmethod
    def _get_input_data(inputs, *args):
        return ({key: [value] for key, value in inputs.items()}, {}, {})

    def wrap_executor(self, executor_class):
        self.host.PromptExecutor = executor_class
        spec = importlib.util.spec_from_file_location(
            self.package, ROOT / "modules" / "__init__.py"
        )
        spec.loader.exec_module(self.extension)
        return executor_class()

    async def save(self, prompt, save_id="save", metadata_scope="full"):
        for node in prompt.values():
            self.nodes.NODE_CLASS_MAPPINGS.setdefault(node["class_type"], object)
        saver = self.node.SaveImageWithMetaData()
        result = await saver.save_images(
            [_FakeTensor()], prompt=prompt, unique_id=save_id,
            filename_prefix="seed-%seed%", include_batch_num=False,
            metadata_scope=metadata_scope,
        )
        filename = result["ui"]["images"][0]["filename"]
        return filename, dict(self.saved_pnginfo[-1].chunks)

    def async_executor(self, run_nodes):
        class Executor:
            def execute(self, prompt, prompt_id, extra_data=None, execute_outputs=()):
                return asyncio.run(self.execute_async(prompt, prompt_id, extra_data, execute_outputs))

            async def execute_async(self, prompt, prompt_id, extra_data=None, execute_outputs=()):
                return await run_nodes(prompt)

        return self.wrap_executor(Executor)


def advanced_workflow(seed):
    return {
        "save": {"class_type": "CyberdeliaSaveImageWithMetaData", "inputs": {"images": ["sampler", 0]}},
        "sampler": {"class_type": "KSamplerAdvanced", "inputs": {
            "positive": ["text", 0], "noise_seed": seed, "steps": 23,
            "sampler_name": "euler", "scheduler": "normal", "cfg": 4,
        }},
        "text": {"class_type": "CLIPTextEncode", "inputs": {"text": "widget text"}},
    }


def custom_workflow(seed):
    return {
        "save": {"class_type": "CyberdeliaSaveImageWithMetaData", "inputs": {"images": ["sampler", 0]}},
        "sampler": {"class_type": "SamplerCustomAdvanced", "inputs": {
            "noise": ["noise", 0], "guider": ["guider", 0],
            "sampler": ["selector", 0], "sigmas": ["scheduler", 0],
        }},
        "noise": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "guider": {"class_type": "CFGGuider", "inputs": {"model": ["model", 0], "positive": ["text", 0], "cfg": 4}},
        "selector": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "scheduler": {"class_type": "BasicScheduler", "inputs": {"model": ["model", 0], "steps": 23, "scheduler": "normal", "denoise": 1}},
        "model": {"class_type": "UNETLoader", "inputs": {"unet_name": "example.safetensors"}},
        "text": {"class_type": "CLIPTextEncode", "inputs": {"text": "widget text"}},
    }


class ExecutionCaptureTests(MetadataHostTests):
    def test_direct_async_executor_writes_full_parameters(self):
        executor = self.async_executor(self.save)
        model = self.directory / "example.safetensors"
        model.write_bytes(b"fixture model")
        self.folders.get_full_path = lambda kind, name: str(model) if name == model.name else None

        filename, chunks = asyncio.run(executor.execute_async(custom_workflow(42), "direct"))
        self.assertEqual(filename, "seed-42.png")
        self.assertIn("Steps: 23", chunks["parameters"])
        self.assertIn("Seed: 42", chunks["parameters"])
        self.assertIn("Model hash: ", chunks["parameters"])
        self.assertIn("Model: example", chunks["parameters"])
        self.assertIsNone(self.runtime.current_run.get())

    def test_legacy_and_delegating_sync_entry_points_capture_once(self):
        for delegates in (False, True):
            with self.subTest(delegates=delegates):
                if delegates:
                    executor = self.async_executor(self.save)
                else:
                    save = self.save

                    class Executor:
                        def execute(self, prompt, prompt_id, extra_data=None, execute_outputs=()):
                            return asyncio.run(save(prompt))

                    executor = self.wrap_executor(Executor)

                hook = self.extension.hook
                with patch.object(hook, "capture_prompt", wraps=hook.capture_prompt) as capture_prompt:
                    filename, chunks = executor.execute(advanced_workflow(35), "sync")
                capture_prompt.assert_called_once()
                self.assertEqual(filename, "seed-35.png")
                self.assertIn("Seed: 35", chunks["parameters"])

    def test_failed_execution_releases_its_context(self):
        async def fail(prompt):
            raise RuntimeError("execution failed")

        executor = self.async_executor(fail)

        async def run():
            with self.assertRaisesRegex(RuntimeError, "execution failed"):
                await executor.execute_async(advanced_workflow(123), "failed")
            self.assertIsNone(self.runtime.current_run.get())

        asyncio.run(run())

    def test_overlapping_workflows_keep_save_node_seed_and_runtime_text(self):
        first = advanced_workflow(11)
        second = advanced_workflow(22)
        for prompt in (first, second):
            prompt["other_save"] = prompt["save"]
            prompt["save"] = {"class_type": "CyberdeliaSaveImageWithMetaData", "inputs": {}}
            prompt["text"]["inputs"]["text"] = "__wildcard__"

        async def run():
            first_started = asyncio.Event()
            second_finished = asyncio.Event()
            class Cache:
                prompts = {}
                # The shared backing store can contain entries with the same
                # node id from a different prompt. Only get() scopes by prompt.
                cache = {
                    "other": types.SimpleNamespace(
                        ui={"meta": {"node_id": "text"}}, outputs=[["other workflow"]]
                    ),
                }

                async def get(cache, node_id):
                    state = self.runtime.current_run.get()
                    if state.prompt is first and not first_started.is_set():
                        first_started.set()
                        await second_finished.wait()
                    return None

            async def run_nodes(prompt):
                # Match ComfyUI's async-node task creation and text hook.
                async def save_image():
                    self.extension.hook.record_resolved_text(
                        "text", "first prompt" if prompt is first else "second prompt"
                    )
                    return await self.save(prompt, save_id="other_save")

                return await asyncio.create_task(save_image())

            executor = self.async_executor(run_nodes)
            executor.caches = types.SimpleNamespace(outputs=Cache())
            first_task = asyncio.create_task(executor.execute_async(first, "one"))
            await first_started.wait()
            second_result = await executor.execute_async(second, "two")
            second_finished.set()
            return await first_task, second_result

        results = asyncio.run(asyncio.wait_for(run(), timeout=3))
        for (filename, chunks), number, text in zip(results, (11, 22), ("first prompt", "second prompt")):
            self.assertEqual(filename, f"seed-{number}.png")
            self.assertTrue(chunks["parameters"].startswith(text + "\n"))
            self.assertIn(f"Seed: {number}", chunks["parameters"])
            self.assertNotIn("other workflow", chunks["parameters"])

    def test_graph_fallback_resolves_zero_or_linked_noise_seed(self):
        for prompt in (advanced_workflow(0), advanced_workflow(["seed", 0]), custom_workflow(0)):
            with self.subTest(sampler=prompt["sampler"]):
                prompt["seed"] = {"class_type": "PrimitiveInt", "inputs": {"value": 0}}
                # Call the save node outside the executor hook to force graph fallback.
                filename, chunks = asyncio.run(self.save(prompt))
                self.assertEqual(filename, "seed-0.png")
                self.assertIn("Seed: 0", chunks["parameters"])


if __name__ == "__main__":
    unittest.main()
