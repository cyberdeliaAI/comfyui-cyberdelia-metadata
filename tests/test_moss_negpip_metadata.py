"""MOSS Turbo prompt routing and saved parameters without a model or GPU."""
import asyncio
from functools import partial

from test_execution_capture import MetadataHostTests


def node(kind, **inputs):
    return {"class_type": kind, "inputs": inputs}


def moss_workflow():
    return {
        "quality": node("PrimitiveStringMultiline", value="PHOTO"),
        "scene": node("PrimitiveStringMultiline", value="Café at dusk"),
        "positive": node("StringConcatenate", string_a=["quality", 0],
                         string_b=["scene", 0], delimiter=" "),
        "negative": node("PrimitiveStringMultiline", value="(blur:0.25)"),
        "moss": node("MOSSNegPipPrompt", positive=["positive", 0], negative=["negative", 0]),
        "pos": node("Any Switch (rgthree)", any_01=["moss", 1]),
        "neg": node("Any Switch (rgthree)", any_01=["moss", 2]),
        "context": node("Context Big (rgthree)", positive=["pos", 0], negative=["neg", 0],
                        text_pos_g=["positive", 0], text_neg_g=["negative", 0]),
        "inherited": node("Context (rgthree)", base_ctx=["context", 0]),
        "sampler": node("SamplerCustom", positive=["context", 4], negative=["context", 5],
                        noise_seed=42, cfg=1, sigmas=["schedule", 0], sampler=["selector", 0]),
        "schedule": node("BasicScheduler", scheduler="simple", steps=8, denoise=1),
        "selector": node("KSamplerSelect", sampler_name="euler"),
        "save": node("CyberdeliaSaveImageWithMetaData", images=["sampler", 0]),
    }


class MossNegPipTests(MetadataHostTests):
    @staticmethod
    def _get_input_data(inputs, *args):
        # Without an execution list ComfyUI returns missing values for links.
        return ({k: [None] if isinstance(v, list) else [v] for k, v in inputs.items()}, {}, {})

    def setUp(self):
        super().setUp()
        self.prompt = moss_workflow()
        self.texts = self.capture._captured_values().texts

    def check_pair(self, positive, negative, index=0):
        self.assertEqual(self.capture.Capture.resolve_context_prompts(
            self.prompt, "inherited", batch_index=index), (positive, negative))
        self.assertEqual(self.capture._find_prompt_texts(
            self.prompt, None, batch_index=index, sampler_node_id="sampler"), (positive, negative))

    def test_quality_and_scene_reach_saved_parameters_before_lora_tags(self):
        self.prompt["moss"]["inputs"]["model"] = ["lora", 0]
        self.prompt["lora"] = node("LoraLoaderModelOnly", lora_name="DMD.safetensors",
                                   strength_model=0.75)
        self.prompt["save"]["inputs"]["context"] = ["inherited", 0]
        executor = self.async_executor(partial(self.save, metadata_scope="parameters_only"))
        _, chunks = asyncio.run(executor.execute_async(self.prompt, "moss"))
        self.assertEqual(set(chunks), {"parameters"})
        self.assertEqual(chunks["parameters"].splitlines()[:2], [
            "PHOTO Café at dusk <lora:DMD:0.75>",
            "Negative prompt: (blur:0.25)",
        ])

    def test_compiled_prompt_does_not_replace_original_prompts(self):
        self.texts.update({"moss:3": ["compiled"], "moss": ["compiled"]})
        self.check_pair("PHOTO Café at dusk", "(blur:0.25)")
        for slot in (0, 3):
            self.assertIsNone(self.capture._follow_conditioning_to_clip_text(
                ["moss", slot], self.prompt, None))

    def test_batch_uses_resolved_strings_per_image(self):
        self.texts.update({"positive:0": ["shot one", "shot two"],
                           "negative:0": ["neg one", "neg two"]})
        self.check_pair("shot one", "neg one")
        self.check_pair("shot two", "neg two", 1)

    def test_empty_negative_does_not_inherit_quality_or_compiled_text(self):
        self.prompt["negative"]["inputs"]["value"] = ""
        self.texts.update({"moss": "compiled", "quality": "PHOTO"})
        self.check_pair("PHOTO Café at dusk", None)
        self.prompt["sampler"]["inputs"]["negative"] = ["inherited", 5]
        self.check_pair("PHOTO Café at dusk", None)

    def test_blank_positive_does_not_copy_the_negative(self):
        self.prompt["moss"]["inputs"]["positive"] = " "
        self.texts["moss"] = "compiled"
        self.check_pair(None, "(blur:0.25)")

    def test_disconnected_negative_recovers_moss_prompt(self):
        del self.prompt["sampler"]["inputs"]["negative"]
        self.check_pair("PHOTO Café at dusk", "(blur:0.25)")

    def test_basic_guider_recovers_moss_negative(self):
        self.prompt["sampler"] = node("SamplerCustomAdvanced", guider=["guider", 0])
        self.prompt["guider"] = node("BasicGuider", conditioning=["moss", 1])
        self.check_pair("PHOTO Café at dusk", "(blur:0.25)")

    def test_zeroed_negative_stays_empty(self):
        self.prompt["zero"] = node("ConditioningZeroOut", conditioning=["moss", 2])
        self.prompt["neg"]["inputs"]["any_01"] = ["zero", 0]
        self.check_pair("PHOTO Café at dusk", "")

    def test_normal_clip_mode(self):
        del self.prompt["moss"]
        self.prompt["pos_clip"] = node("CLIPTextEncode", text=["positive", 0])
        self.prompt["neg_clip"] = node("CLIPTextEncode", text=["negative", 0])
        self.prompt["pos"] = node("Any Switch (rgthree)", any_02=["pos_clip", 0])
        self.prompt["neg"] = node("Any Switch (rgthree)", any_02=["neg_clip", 0])
        self.check_pair("PHOTO Café at dusk", "(blur:0.25)")
