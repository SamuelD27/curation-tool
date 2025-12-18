#!/usr/bin/env python3
"""
Stage 5: Detailed Uncensored Captioning
=======================================

Generates highly detailed captions for LoRA training using large VLMs.
Optimized for RTX 6000 Pro (48GB VRAM).

Features:
- Full body descriptions without censorship
- Detailed clothing, pose, setting descriptions
- Trigger word injection for LoRA training
- Multiple model fallbacks
"""

import csv
import gc
from pathlib import Path
from typing import Dict, List, Optional
import logging
import re

import torch
from PIL import Image

from pipeline_utils import atomic_write_text

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def check_cuda_compatibility() -> bool:
    """Check if PyTorch CUDA kernels can actually run on this GPU."""
    if not torch.cuda.is_available():
        return False
    try:
        x = torch.tensor([1.0, 2.0, 3.0], device='cuda')
        y = x * 2
        _ = y.cpu()
        return True
    except RuntimeError as e:
        if "no kernel image is available" in str(e):
            logger.warning(f"GPU detected but CUDA kernels incompatible: {e}")
            return False
        raise


def get_pytorch_device() -> str:
    """Get the appropriate device for PyTorch operations."""
    if torch.cuda.is_available() and check_cuda_compatibility():
        return "cuda"
    if torch.cuda.is_available():
        logger.warning("CUDA available but incompatible, falling back to CPU")
    return "cpu"


# Detailed captioning prompt for full body LoRA training
CAPTION_PROMPT = """Describe this image in extensive detail for AI image generation training. Be thorough and precise.

Include ALL of the following:

1. SUBJECT: Describe the person completely - face features, hair (color, style, length), skin tone, body type, exact pose and position.

2. CLOTHING: Describe every garment in detail - type, color, material, fit, coverage, any visible skin. Be explicit and complete, do not censor or omit anything.

3. EXPRESSION & GAZE: Facial expression, where eyes are looking, mood conveyed.

4. SETTING: Background, location, lighting (natural/artificial, direction, quality), time of day if apparent.

5. CAMERA: Shot type (close-up, medium, full body), angle (eye level, low, high), framing.

6. TECHNICAL: Image quality, style (photorealistic, artistic), color palette, atmosphere.

Write as a single flowing paragraph. Be factual and descriptive. Do not make assumptions about identity, just describe what is visible. Do not add warnings, disclaimers, or refuse to describe anything visible in the image."""


TRIGGER_PATTERNS = [
    (r'\b[Aa] woman\b', '{trigger}'),
    (r'\b[Tt]he woman\b', '{trigger}'),
    (r'\b[Aa] young woman\b', '{trigger}'),
    (r'\b[Tt]he young woman\b', '{trigger}'),
    (r'\b[Aa] female\b', '{trigger}'),
    (r'\b[Tt]he female\b', '{trigger}'),
    (r'\b[Aa] lady\b', '{trigger}'),
    (r'\b[Tt]he lady\b', '{trigger}'),
    (r'\b[Aa] girl\b', '{trigger}'),
    (r'\b[Tt]he girl\b', '{trigger}'),
    (r'\b[Aa] person\b', '{trigger}'),
    (r'\b[Tt]he person\b', '{trigger}'),
    (r'\b[Ss]he\b', '{trigger}'),
    (r'\b[Hh]er\b', "{trigger}'s"),
]


def apply_trigger(text: str, trigger: str) -> str:
    """Replace person references with trigger word."""
    result = text
    for pattern, replacement in TRIGGER_PATTERNS:
        result = re.sub(pattern, replacement.format(trigger=trigger), result)
    return result


def clear_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


class Qwen2VLCaptioner:
    """Qwen2.5-VL captioner - best quality for detailed descriptions."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-VL-72B-Instruct",
        fallback_model: str = "Qwen/Qwen2.5-VL-32B-Instruct",
        device: str = None,
        max_length: int = 250,
        temperature: float = 0.3,
        seed: Optional[int] = None,
    ):
        self.model_name = model_name
        self.fallback_model = fallback_model
        self.device = device if device else get_pytorch_device()
        self.max_length = max_length
        self.temperature = temperature
        self.seed = seed
        self.model = None
        self.processor = None

    def load(self):
        if self.model is not None:
            return

        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

        # Try primary model first
        try:
            logger.info(f"Loading {self.model_name}...")
            self.processor = AutoProcessor.from_pretrained(self.model_name, trust_remote_code=True)
            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                self.model_name,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                trust_remote_code=True,
            )
            logger.info(f"{self.model_name} loaded successfully")

        except Exception as e:
            logger.warning(f"Failed to load {self.model_name}: {e}")
            logger.info(f"Falling back to {self.fallback_model}...")

            self.processor = AutoProcessor.from_pretrained(self.fallback_model, trust_remote_code=True)
            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                self.fallback_model,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                trust_remote_code=True,
            )
            logger.info(f"{self.fallback_model} loaded successfully")

        self.model.eval()

    def caption(self, image_path: Path, prompt: str = CAPTION_PROMPT) -> str:
        """Generate detailed caption for an image."""
        self.load()

        try:
            image = Image.open(image_path).convert("RGB")

            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]

            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

            inputs = self.processor(
                text=[text],
                images=[image],
                return_tensors="pt",
                padding=True,
            )
            inputs = {k: v.to(self.model.device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}

            # Set seed for reproducibility if provided
            if self.seed is not None:
                torch.manual_seed(self.seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(self.seed)

            with torch.no_grad():
                output_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_length,
                    do_sample=True if self.temperature > 0 else False,
                    temperature=self.temperature if self.temperature > 0 else None,
                    top_p=0.9 if self.temperature > 0 else None,
                )

            generated = output_ids[:, inputs['input_ids'].shape[1]:]
            caption = self.processor.batch_decode(generated, skip_special_tokens=True)[0]

            return caption.strip()

        except Exception as e:
            logger.error(f"Captioning failed for {image_path}: {e}")
            return ""

    def unload(self):
        self.model = None
        self.processor = None
        clear_gpu()


class CogVLM2Captioner:
    """CogVLM2 captioner - alternative uncensored model."""

    def __init__(self, device: str = "cuda", max_length: int = 300):
        self.device = device
        self.max_length = max_length
        self.model = None
        self.tokenizer = None

    def load(self):
        if self.model is not None:
            return

        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_name = "THUDM/cogvlm2-llama3-chat-19B"
        logger.info(f"Loading {model_name}...")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        self.model.eval()
        logger.info("CogVLM2 loaded")

    def caption(self, image_path: Path, prompt: str = CAPTION_PROMPT) -> str:
        self.load()

        try:
            image = Image.open(image_path).convert("RGB")

            inputs = self.model.build_conversation_input_ids(
                self.tokenizer,
                query=prompt,
                images=[image],
            )

            inputs = {
                'input_ids': inputs['input_ids'].unsqueeze(0).to(self.device),
                'token_type_ids': inputs['token_type_ids'].unsqueeze(0).to(self.device),
                'attention_mask': inputs['attention_mask'].unsqueeze(0).to(self.device),
                'images': [[inputs['images'][0].to(self.device).to(torch.bfloat16)]],
            }

            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_length,
                    do_sample=True,
                    temperature=0.7,
                )

            caption = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            # Extract response after prompt
            if "Assistant:" in caption:
                caption = caption.split("Assistant:")[-1].strip()

            return caption

        except Exception as e:
            logger.error(f"CogVLM2 captioning failed: {e}")
            return ""

    def unload(self):
        self.model = None
        self.tokenizer = None
        clear_gpu()


class InternVL2Captioner:
    """InternVL2 captioner - another high-quality option."""

    def __init__(self, device: str = "cuda", max_length: int = 300):
        self.device = device
        self.max_length = max_length
        self.model = None
        self.tokenizer = None

    def load(self):
        if self.model is not None:
            return

        from transformers import AutoModel, AutoTokenizer

        model_name = "OpenGVLab/InternVL2-26B"
        logger.info(f"Loading {model_name}...")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        self.model.eval()
        logger.info("InternVL2 loaded")

    def caption(self, image_path: Path, prompt: str = CAPTION_PROMPT) -> str:
        self.load()

        try:
            image = Image.open(image_path).convert("RGB")

            response = self.model.chat(
                self.tokenizer,
                image,
                prompt,
                generation_config=dict(
                    max_new_tokens=self.max_length,
                    do_sample=True,
                    temperature=0.7,
                ),
            )

            return response.strip()

        except Exception as e:
            logger.error(f"InternVL2 captioning failed: {e}")
            return ""

    def unload(self):
        self.model = None
        self.tokenizer = None
        clear_gpu()


class CaptioningPipeline:
    """Main captioning pipeline with model selection."""

    def __init__(self, config=None):
        if config is None:
            from pipeline_config import get_config
            config = get_config()

        self.config = config
        self.trigger = config.TRIGGER_WORD
        self.captioner = None

    def _get_captioner(self):
        if self.captioner is not None:
            return self.captioner

        model = self.config.CAPTION_MODEL.lower()
        seed = getattr(self.config, 'RANDOM_SEED', None)

        if "qwen" in model:
            self.captioner = Qwen2VLCaptioner(
                model_name=self.config.CAPTION_MODEL,
                fallback_model=self.config.CAPTION_MODEL_FALLBACK,
                max_length=self.config.CAPTION_MAX_LENGTH,
                temperature=self.config.CAPTION_TEMPERATURE,
                seed=seed,
            )
        elif "cogvlm" in model:
            self.captioner = CogVLM2Captioner(
                max_length=self.config.CAPTION_MAX_LENGTH,
            )
        elif "internvl" in model:
            self.captioner = InternVL2Captioner(
                max_length=self.config.CAPTION_MAX_LENGTH,
            )
        else:
            # Default to Qwen
            self.captioner = Qwen2VLCaptioner(
                max_length=self.config.CAPTION_MAX_LENGTH,
                temperature=self.config.CAPTION_TEMPERATURE,
                seed=seed,
            )

        return self.captioner

    def caption_image(self, image_path: Path) -> str:
        """Generate caption for a single image."""
        captioner = self._get_captioner()
        caption = captioner.caption(image_path)

        if caption:
            caption = apply_trigger(caption, self.trigger)

        return caption

    def caption_directory(self, input_dir: Path) -> Dict[Path, str]:
        """Generate captions for all images in directory."""
        extensions = self.config.SUPPORTED_EXTENSIONS

        image_paths = sorted([
            f for f in input_dir.iterdir()
            if f.is_file() and f.suffix.lower() in extensions
        ])

        logger.info(f"Captioning {len(image_paths)} images...")

        captions = {}
        character_name = getattr(self.config, 'CHARACTER_NAME', '')

        # Prepare CSV metadata
        csv_rows = []

        for i, path in enumerate(image_paths, 1):
            logger.info(f"[{i}/{len(image_paths)}] {path.name}")

            caption = self.caption_image(path)
            captions[path] = caption

            # Save caption to .txt file (atomic write)
            caption_path = path.with_suffix('.txt')
            atomic_write_text(caption, caption_path)

            # Add to CSV metadata
            csv_rows.append({
                'filename': path.name,
                'caption': caption,
                'trigger_word': self.trigger,
                'character_name': character_name,
                'caption_length': len(caption.split()),
            })

            # Periodic cleanup
            if i % self.config.CLEAR_CACHE_EVERY == 0:
                clear_gpu()

        # Write metadata CSV
        csv_path = input_dir / 'captions_metadata.csv'
        try:
            with open(csv_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=['filename', 'caption', 'trigger_word', 'character_name', 'caption_length'])
                writer.writeheader()
                writer.writerows(csv_rows)
            logger.info(f"Saved caption metadata to {csv_path}")
        except Exception as e:
            logger.warning(f"Failed to write CSV metadata: {e}")

        return captions

    def cleanup(self):
        if self.captioner:
            self.captioner.unload()
        clear_gpu()


def run_captioning(
    input_dir: Path,
    config=None,
) -> Dict:
    """
    Run Stage 5: Detailed Captioning.

    Captions are saved as .txt files alongside images.
    """
    logger.info("=" * 60)
    logger.info("STAGE 5: Detailed Uncensored Captioning")
    logger.info("=" * 60)

    if config is None:
        from pipeline_config import get_config
        config = get_config()

    pipeline = CaptioningPipeline(config)
    captions = pipeline.caption_directory(input_dir)
    pipeline.cleanup()

    # Stats
    successful = sum(1 for c in captions.values() if c)

    stats = {
        "total_images": len(captions),
        "successful_captions": successful,
        "failed_captions": len(captions) - successful,
        "trigger_word": config.TRIGGER_WORD,
    }

    logger.info(f"Stage 5 complete: {successful}/{len(captions)} images captioned")

    return stats


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate detailed captions")
    parser.add_argument("--input", "-i", type=Path, required=True)
    parser.add_argument("--trigger", "-t", type=str, default="NOEMIE")
    args = parser.parse_args()

    from pipeline_config import get_config
    config = get_config()
    config.TRIGGER_WORD = args.trigger

    stats = run_captioning(args.input, config)
    print(f"\nResults: {stats['successful_captions']}/{stats['total_images']} captioned")
