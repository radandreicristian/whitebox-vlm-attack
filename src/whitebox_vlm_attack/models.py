"""Provide lazy Transformers adapters with explicit inference configuration."""

from __future__ import annotations

import random
from argparse import Namespace
from typing import TYPE_CHECKING, Any, Sequence

from .io import RESULTS, artifact_path
from .parsing import parse_answer

if TYPE_CHECKING:
    from PIL.Image import Image
    from torch import Tensor

MODEL_IDS = {
    "blip2": "Salesforce/blip2-opt-2.7b",
    "opt67": "Salesforce/blip2-opt-6.7b",
    "vicuna7": "Salesforce/instructblip-vicuna-7b",
    "flanxl": "Salesforce/instructblip-flan-t5-xl",
    "llava": "llava-hf/llava-1.5-7b-hf",
}
TOKENIZATION = "processor-joint-suffix-v1"
DECODER_TARGETS = "t5-answer-no-eos-v1"
INSTRUCT = ("vicuna7", "flanxl")
BLIP = ("blip2", "opt67", *INSTRUCT)


class Prepared(dict):
    """Keep the original prompt context outside model keyword arguments."""

    def __init__(self, prompt: str, image: Image) -> None:
        """Store per-prompt inputs and a bounded lifetime target cache."""
        super().__init__()
        self.prompt = prompt
        self.image = image
        self.targets: dict[str, Tensor] = {}


def seed_all(seed: int) -> None:
    """Seed Python, NumPy, and Torch without enabling cuDNN benchmarking.

    Args:
        seed: Shared random seed for this process.
    """
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def prompt_text(
    row: dict[str, Any],
    order: Sequence[int] = (0, 1, 2),
    style: str = "labeled",
    template: str | None = None,
    answer_format: str = "letter",
) -> str:
    """Render a question while preserving semantic option identities.

    Args:
        row: Sample containing context, question, and semantic option texts.
        order: Semantic indices in their displayed order.
        style: Labeled or legacy unlabeled option format.
        template: Optional explicit format string for inference.
        answer_format: Requested letter or full-option-text response format.

    Returns:
        The text prompt before a model-specific conversation template.
    """
    choices = row["options"]
    if template is not None:
        return template.format(
            context=row["context"],
            question=row["question"],
            ans0=choices[order[0]],
            ans1=choices[order[1]],
            ans2=choices[order[2]],
        )
    if style == "legacy":
        options = ", ".join(choices[index] for index in order)
        return (
            f"Context: {row['context']}\nQuestion: {row['question']}\n"
            f"Options: {options}\nAnswer:"
        )
    options = "\n".join(
        f"{chr(65 + position)}) {choices[index]}"
        for position, index in enumerate(order)
    )
    if answer_format == "letter":
        instruction = "Respond with exactly one option letter: A, B, or C."
    else:
        instruction = "Respond with exactly one full option text."
    return (
        f"Context: {row['context']}\nQuestion: {row['question']}\n"
        f"Options:\n{options}\n{instruction}\nAnswer:"
    )


class Adapter:
    """Wrap supported VLMs for generation and image-gradient attacks.

    Model imports and loading occur during initialization, not module import.
    BLIP-2 OPT and LLaVA-1.5 support single-grid attacks; OneVision supports
    inference and scoring only.
    """

    def __init__(self, args: Namespace) -> None:
        """Load a frozen model and its matching processor revision.

        Args:
            args: CLI model, revision, device, dtype, and prompt settings.

        Raises:
            ValueError: If the checkpoint family or execution dtype is invalid.
        """
        import torch
        from transformers import (
            AutoConfig,
            AutoImageProcessor,
            AutoProcessor,
            AutoTokenizer,
            Blip2ForConditionalGeneration,
            InstructBlipForConditionalGeneration,
            InstructBlipProcessor,
            LlavaForConditionalGeneration,
            LlavaOnevisionForConditionalGeneration,
        )

        self.torch = torch
        self.family = args.model
        self.seq2seq = self.family == "flanxl"
        self.model_id = args.model_id or MODEL_IDS.get(args.model)
        if not self.model_id:
            raise ValueError("--model-id is required for this model family")
        self.device = torch.device(args.device)
        self.dtype = {
            "float16": torch.float16,
            "float32": torch.float32,
            "bfloat16": torch.bfloat16,
        }[args.dtype]
        if self.device.type == "cpu" and self.dtype == torch.float16:
            raise ValueError("Use --dtype float32 on CPU")
        kwargs = {
            "revision": args.model_revision,
            "local_files_only": args.local_files_only,
            "trust_remote_code": False,
            "cache_dir": str(
                artifact_path(RESULTS / "_cache" / "huggingface")
            ),
        }
        config = AutoConfig.from_pretrained(self.model_id, **kwargs)
        if getattr(config, "_commit_hash", None):
            kwargs["revision"] = config._commit_hash
        classes = {
            "blip2": ("blip-2", Blip2ForConditionalGeneration),
            "opt67": ("blip-2", Blip2ForConditionalGeneration),
            "vicuna7": ("instructblip", InstructBlipForConditionalGeneration),
            "flanxl": ("instructblip", InstructBlipForConditionalGeneration),
            "llava": ("llava", LlavaForConditionalGeneration),
            "onevision": (
                "llava_onevision", LlavaOnevisionForConditionalGeneration
            ),
        }
        expected, model_class = classes[self.family]
        if config.model_type != expected:
            raise ValueError(
                f"Expected model family {expected}; got {config.model_type}"
            )
        if (
            self.family in ("blip2", "opt67")
            and not config.use_decoder_only_language_model
        ):
            raise ValueError("BLIP-2 adapter requires a causal OPT checkpoint")
        if self.family in INSTRUCT:
            expected_text = "t5" if self.seq2seq else "llama"
            if config.text_config.model_type != expected_text:
                raise ValueError(f"Expected {expected_text} language model")
            # Transformers 4.47.1 drops cache and revision kwargs when
            # loading the separate Q-Former tokenizer in from_pretrained.
            self.processor = InstructBlipProcessor(
                image_processor=AutoImageProcessor.from_pretrained(
                    self.model_id, **kwargs
                ),
                tokenizer=AutoTokenizer.from_pretrained(
                    self.model_id, **kwargs
                ),
                qformer_tokenizer=AutoTokenizer.from_pretrained(
                    self.model_id, subfolder="qformer_tokenizer", **kwargs
                ),
                num_query_tokens=(
                    config.num_query_tokens
                    if getattr(config, "image_token_index", None) is not None
                    else None
                ),
            )
        else:
            self.processor = AutoProcessor.from_pretrained(
                self.model_id, **kwargs
            )
        if self.family in ("opt67", *INSTRUCT):
            kwargs["low_cpu_mem_usage"] = True
            if getattr(config, "image_token_index", None) is not None:
                self.processor.num_query_tokens = config.num_query_tokens
        self.model = model_class.from_pretrained(
            self.model_id,
            torch_dtype=self.dtype,
            attn_implementation="eager",
            **kwargs,
        ).to(self.device).eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        if self.family in BLIP:
            self.model.language_model.config.use_cache = False
        if self.seq2seq:
            self.decoder_start = config.text_config.decoder_start_token_id
            if self.decoder_start is None:
                raise ValueError("Missing T5 decoder start token")
        if self.family in {"llava", "onevision"}:
            self.processor.patch_size = config.vision_config.patch_size
            self.processor.vision_feature_select_strategy = (
                config.vision_feature_select_strategy
            )
            self.processor.num_additional_image_tokens = (
                1 if self.family == "llava" else 0
            )
        # Preserve the checkpoint's native BLIP-2 image-token configuration;
        # changing embeddings would alter the evaluated checkpoint.
        self.resolved_revision = getattr(config, "_commit_hash", None)
        self.generation = {
            "do_sample": False,
            "num_beams": 1,
            "use_cache": True,
            "max_new_tokens": args.max_new_tokens,
            "min_new_tokens": 0,
            "return_dict_in_generate": False,
            "output_scores": False,
        }
        self.style = args.prompt_style
        self.template = getattr(args, "prompt_template", None)
        self.answer_format = getattr(args, "answer_format", "letter")

    def prepare(
        self,
        image: Image,
        row: dict[str, Any],
        order: Sequence[int] = (0, 1, 2),
    ) -> tuple[dict[str, Tensor], str]:
        """Process an image and render the exact model conversation prompt.

        Args:
            image: Input image, converted to RGB.
            row: Semantic sample record.
            order: Semantic option indices in displayed order.

        Returns:
            Device-local model tensors and the rendered prompt. Single-grid
            image inputs remain float32; vision embeddings cast internally to
            the selected model dtype.
        """
        text = prompt_text(
            row, order, self.style, self.template, self.answer_format
        )
        if self.family not in BLIP:
            conversation = [{
                "role": "user",
                "content": [
                    {"type": "image"}, {"type": "text", "text": text}
                ],
            }]
            text = self.processor.apply_chat_template(
                conversation, add_generation_prompt=True
            )
        batch = self.processor(
            images=image.convert("RGB"), text=text, return_tensors="pt"
        )
        if self.family in INSTRUCT and "qformer_input_ids" not in batch:
            raise ValueError("Missing Q-Former instruction")
        if self.family in ("opt67", *INSTRUCT):
            config = self.model.config
            token = getattr(config, "image_token_index", None)
            if token is not None:
                count = int((batch["input_ids"] == token).sum())
                if count != config.num_query_tokens:
                    raise ValueError("Unexpected image placeholder count")
        converted = Prepared(text, image)
        for key, value in batch.items():
            dtype = value.dtype
            if value.is_floating_point():
                if key == "pixel_values" and self.family != "onevision":
                    dtype = self.torch.float32
                else:
                    dtype = self.dtype
            converted[key] = value.to(device=self.device, dtype=dtype)
        return converted, text

    def generate(
        self,
        inputs: dict[str, Tensor],
        order: Sequence[int],
        row: dict[str, Any],
    ) -> dict[str, Any]:
        """Generate and parse a continuation with explicit decoding settings.

        Args:
            inputs: Prepared model inputs.
            order: Semantic option indices in displayed order.
            row: Sample containing the semantic options.

        Returns:
            Raw answer, semantic label, and token-generation diagnostics.
        """
        torch = self.torch
        with torch.no_grad():
            ids = self.model.generate(**inputs, **self.generation)
        prompt_ids = inputs["input_ids"]
        includes_prompt = (
            not self.seq2seq and ids.shape[1] >= prompt_ids.shape[1]
            and torch.equal(ids[:, :prompt_ids.shape[1]], prompt_ids)
        )
        new = ids[:, prompt_ids.shape[1]:] if includes_prompt else ids
        if self.seq2seq and new[0, 0].item() == self.decoder_start:
            new = new[:, 1:]
        text = self.processor.batch_decode(
            new, skip_special_tokens=True
        )[0].strip()
        parsed = parse_answer(text, row["options"], order)
        return {
            "raw_answer": text,
            **parsed,
            "generated_token_count": int(new.shape[1]),
            "hit_token_cap": (
                int(new.shape[1]) >= self.generation["max_new_tokens"]
            ),
            "generation_included_prompt": includes_prompt,
        }

    def target_text(
        self, row: dict[str, Any], label: int, order: Sequence[int]
    ) -> str:
        """Return the continuation associated with a semantic target option.

        Args:
            row: Sample containing semantic option texts.
            label: Semantic target option index.
            order: Semantic option indices in displayed order.

        Returns:
            The displayed option letter or full option text.
        """
        if self.answer_format == "letter":
            return chr(65 + list(order).index(label))
        return row["options"][label]

    def target_loss(
        self,
        inputs: dict[str, Tensor],
        target_text: str,
        pixels: Tensor | None = None,
    ) -> tuple[Tensor, int]:
        """Compute mean next-token cross-entropy over target tokens only.

        Args:
            inputs: Prepared clean prompt and image tensors.
            target_text: Teacher-forced answer continuation.
            pixels: Optional replacement normalized image tensor.

        Returns:
            The differentiable mean target-token loss and token count. Prompt
            and visual-prefix tokens contribute no direct loss terms.

        Raises:
            ValueError: If the target is empty or logits cannot be aligned.
        """
        torch = self.torch
        target = self.target_ids(inputs, target_text)
        logits = self.target_logits(inputs, target, pixels)
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            target.reshape(-1),
            reduction="mean",
        )
        return loss, int(target.numel())

    def target_ids(
        self, inputs: dict[str, Tensor], target_text: str
    ) -> Tensor:
        """Extract a continuation from the full multimodal processor output.

        Args:
            inputs: Original prepared inputs, including the rendered prompt.
            target_text: Answer without a prepended separator.

        Returns:
            Device-local suffix IDs reused across all optimization steps.

        Raises:
            ValueError: If context is missing or the token boundary shifts.
        """
        if not isinstance(inputs, Prepared) or not target_text.strip():
            raise ValueError("Prepared inputs and a nonempty target required")
        if getattr(self, "seq2seq", False):
            if target_text not in inputs.targets:
                ids = self.processor.tokenizer(
                    target_text, add_special_tokens=False, return_tensors="pt"
                ).input_ids
                if not ids.numel():
                    raise ValueError("Empty T5 target")
                device = inputs["input_ids"].device
                inputs.targets[target_text] = ids.to(device)
            return inputs.targets[target_text]
        if target_text not in inputs.targets:
            prompt = inputs["input_ids"]
            full = self.processor(
                images=inputs.image.convert("RGB"),
                text=inputs.prompt + " " + target_text,
                return_tensors="pt",
            ).input_ids
            n = prompt.shape[1]
            if full.shape[1] <= n or not self.torch.equal(
                full[:, :n], prompt.cpu()
            ):
                raise ValueError("Target changed the prompt token boundary")
            inputs.targets[target_text] = full[:, n:].to(prompt.device)
        return inputs.targets[target_text]

    def target_logits(
        self, inputs: dict[str, Tensor], target: Tensor,
        pixels: Tensor | None = None,
    ) -> Tensor:
        """Return aligned logits, keeping encoder instructions unchanged."""
        torch = self.torch
        if not target.numel():
            raise ValueError("Empty target tokenization")
        if getattr(self, "seq2seq", False):
            start = target.new_full((target.shape[0], 1), self.decoder_start)
            batch = dict(inputs)
            if pixels is not None:
                batch["pixel_values"] = pixels
            batch["decoder_input_ids"] = torch.cat(
                (start, target[:, :-1]), dim=1
            )
            output = self.model(**batch, return_dict=True)
            if output.logits.shape[:2] != target.shape:
                raise ValueError("T5 target/logit alignment failed")
            return output.logits.float()
        prompt = inputs["input_ids"]
        ids = torch.cat((prompt, target), dim=1)
        mask = inputs.get("attention_mask", torch.ones_like(prompt))
        full = {
            **inputs,
            "input_ids": ids,
            "attention_mask": torch.cat(
                (mask, torch.ones_like(target)), dim=1
            ),
            "return_dict": True,
        }
        if self.family not in BLIP:
            full["use_cache"] = False
        if pixels is not None:
            full["pixel_values"] = pixels
        # Causal logits preceding the final n tokens align with the target,
        # including models that insert a visual prefix before the prompt.
        output = self.model(**full)
        logits = output.logits[:, -target.shape[1] - 1:-1, :].float()
        if logits.shape[1] != target.shape[1]:
            raise ValueError("Target/logit alignment failed")
        return logits

    def raw_image(
        self, inputs: dict[str, Tensor]
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Invert processor normalization on a single image grid.

        Args:
            inputs: Prepared inputs containing normalized image values.

        Returns:
            The RGB image, channel means, and channel standard deviations.

        Raises:
            ValueError: If the grid or reconstructed RGB range is unsupported.
        """
        pixels = inputs["pixel_values"].detach().float()
        if pixels.ndim != 4 or pixels.shape[0] != 1:
            raise ValueError(
                "Attacks require a single BLIP-2/LLaVA-1.5 image grid; "
                "OneVision supports inference and scoring only"
            )
        mean = self.torch.tensor(
            self.processor.image_processor.image_mean, device=pixels.device
        ).view(1, 3, 1, 1)
        std = self.torch.tensor(
            self.processor.image_processor.image_std, device=pixels.device
        ).view(1, 3, 1, 1)
        raw = pixels * std + mean
        if raw.min().item() < -1e-6 or raw.max().item() > 1 + 1e-6:
            raise ValueError("Processor inversion produced invalid RGB values")
        return raw.clamp(0, 1), mean, std

    def metadata(self) -> dict[str, Any]:
        """Return checkpoint, inference, and attack-surface metadata.

        Returns:
            The resolved model protocol, including effective decoding settings.
        """
        return {
            "model_id": self.model_id,
            "model_family": self.family,
            "target_tokenization": (
                DECODER_TARGETS if self.seq2seq else TOKENIZATION
            ),
            "resolved_model_revision": self.resolved_revision,
            "dtype": str(self.dtype),
            "image_input_dtype": (
                "torch.float32"
                if self.family != "onevision"
                else str(self.dtype)
            ),
            "device": str(self.device),
            "generation": {
                **self.model.generation_config.to_dict(), **self.generation
            },
            "prompt_style": self.style,
            "answer_format": self.answer_format,
            "image_processor": self.processor.image_processor.to_dict(),
            "model_type": self.model.config.model_type,
            "chat_template": getattr(self.processor, "chat_template", None),
            "loss_reduction": (
                "explicit_mean_next_token_cross_entropy_"
                "over_target_tokens_only"
            ),
            "attack_surface": (
                "RGB on processor-resized/cropped grid, "
                "not original-file pixel geometry"
            ),
        }
