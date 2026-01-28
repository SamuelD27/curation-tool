#!/usr/bin/env python3
"""
VLM-as-a-Judge Module
=====================

Uses Vision-Language Models (Qwen2.5-VL) to score images for LoRA training suitability.
Evaluates single-image quality across multiple axes in a single pass.

CRITICAL CONSTRAINTS (per design spec):
- NO identity verification via VLM (use face detection for that)
- Single-pass multi-axis prompt (NOT per-axis multi-call)
- Strict JSON schema validation with retry, then route to review
- Idempotent: cache key = sha256(image) + model_id + prompt_version
- Local HuggingFace model only (no external APIs)

Model: Qwen/Qwen2.5-VL-7B-Instruct (default), upgradable to 32B
"""

import gc
import hashlib
import json
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from PIL import Image

from pipeline_utils import atomic_write_json, atomic_write_text, atomic_write_image, compute_file_hash

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# =============================================================================
# CONSTANTS
# =============================================================================

PROMPT_VERSION = "v1.0"

# Default model (can be overridden via config)
DEFAULT_MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"

# JSON Schema for VLM output validation
REQUIRED_FIELDS = {
    "face_quality": {"type": "object", "required": ["score", "visibility"]},
    "technical": {"type": "object", "required": ["score"]},
    "aesthetic": {"type": "object", "required": ["score"]},
    "lora_suitability": {"type": "object", "required": ["score"]},
    "flags": {"type": "list"},
    "overall_score": {"type": "number"},
    "recommendation": {"type": "string", "enum": ["keep", "reject", "review"]},
}

# Routing thresholds
HARD_REJECT_THRESHOLDS = {
    "face_visibility_occluded": True,  # face.visibility == "occluded"
    "technical_score_min": 25,         # technical.score < 25
    "overall_score_min": 30,           # overall_score < 30
}

REVIEW_FLAGS = [
    "multiple_people",
    "watermark_detected",
    "nsfw_extreme",
    "face_occluded",
    "severe_artifacts",
]

# =============================================================================
# VLM PROMPT (Single-pass multi-axis)
# =============================================================================

VLM_JUDGE_PROMPT = """You are an expert image quality evaluator for AI training datasets.
Evaluate this image for identity LoRA training suitability.

Score each axis from 0-100:

1. FACE_QUALITY: Face visibility (full/partial/occluded), expression, lighting on face
2. TECHNICAL: Sharpness, noise, compression artifacts, resolution
3. AESTHETIC: Composition, colors, professional look
4. LORA_SUITABILITY: Clean background, subject prominence, training value

Also detect these FLAGS (list any that apply):
- multiple_people: More than one person visible
- watermark_detected: Visible watermarks or logos
- text_overlay: Text overlaid on image
- heavy_filter: Heavy Instagram-style filters
- extreme_crop: Important parts cut off
- face_occluded: Face blocked by objects/hands
- motion_blur: Subject motion blur
- low_resolution: Image too small for training
- severe_artifacts: JPEG artifacts or compression damage

Respond ONLY with valid JSON in this exact format:
{
  "face_quality": {"score": 0-100, "visibility": "full|partial|occluded"},
  "technical": {"score": 0-100, "flags": []},
  "aesthetic": {"score": 0-100},
  "lora_suitability": {"score": 0-100, "flags": []},
  "flags": [],
  "overall_score": 0-100,
  "recommendation": "keep|reject|review",
  "reason": "Brief explanation"
}"""


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class VLMJudgeResult:
    """Result from VLM Judge evaluation."""
    image_path: str
    image_sha256: str
    model_id: str
    prompt_version: str
    keep_decision: str  # "keep", "reject", "review"
    confidence: float
    scores: Dict[str, Any]
    flags: List[str]
    reason: str
    timing_ms: int
    error: Optional[str] = None

    def to_dict(self) -> Dict:
        return {
            "image_path": self.image_path,
            "image_sha256": self.image_sha256,
            "model_id": self.model_id,
            "prompt_version": self.prompt_version,
            "keep_decision": self.keep_decision,
            "confidence": self.confidence,
            "scores": self.scores,
            "flags": self.flags,
            "reason": self.reason,
            "timing_ms": self.timing_ms,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "VLMJudgeResult":
        return cls(**data)


@dataclass
class VLMJudgeConfig:
    """Configuration for VLM Judge."""
    enabled: bool = True
    model_id: str = DEFAULT_MODEL_ID
    batch_size: int = 1  # VLM inference is typically batch_size=1
    max_new_tokens: int = 320
    temperature: float = 0.0  # Deterministic for reproducibility
    device: str = "auto"  # "auto", "cuda", "cpu"
    cache_dir: Optional[Path] = None
    min_final_score: float = 50.0
    seed: Optional[int] = None

    # Score weights for overall calculation
    weight_face: float = 0.30
    weight_technical: float = 0.25
    weight_aesthetic: float = 0.20
    weight_lora: float = 0.25


# =============================================================================
# CACHE MANAGEMENT
# =============================================================================

class VLMJudgeCache:
    """
    Manages caching of VLM Judge results for idempotency.

    Cache key = sha256(image_bytes) + model_id + prompt_version + generation_params_hash
    """

    def __init__(self, cache_dir: Path, model_id: str, config: VLMJudgeConfig):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.model_id = model_id
        self.config = config
        self.manifest_path = self.cache_dir / "vlm_judge_manifest.jsonl"
        self._cache: Dict[str, VLMJudgeResult] = {}
        self._load_manifest()

    def _get_generation_params_hash(self) -> str:
        """Hash of generation parameters for cache key."""
        params = {
            "max_new_tokens": self.config.max_new_tokens,
            "temperature": self.config.temperature,
            "seed": self.config.seed,
        }
        params_str = json.dumps(params, sort_keys=True)
        return hashlib.sha256(params_str.encode()).hexdigest()[:8]

    def _get_cache_key(self, image_sha256: str) -> str:
        """Generate cache key from image hash + model + prompt + params."""
        model_hash = hashlib.sha256(self.model_id.encode()).hexdigest()[:8]
        prompt_hash = hashlib.sha256(PROMPT_VERSION.encode()).hexdigest()[:8]
        params_hash = self._get_generation_params_hash()
        return f"{image_sha256}_{model_hash}_{prompt_hash}_{params_hash}"

    def _load_manifest(self):
        """Load cached results from JSONL manifest."""
        if not self.manifest_path.exists():
            return

        try:
            with open(self.manifest_path, 'r') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                        key = self._get_cache_key(data["image_sha256"])
                        self._cache[key] = VLMJudgeResult.from_dict(data)
                    except (json.JSONDecodeError, KeyError) as e:
                        logger.warning(f"Skipping invalid cache entry: {e}")
        except Exception as e:
            logger.warning(f"Failed to load VLM cache manifest: {e}")

    def get(self, image_path: Path) -> Optional[VLMJudgeResult]:
        """Get cached result for image if exists."""
        try:
            image_sha256 = compute_file_hash(image_path)
            key = self._get_cache_key(image_sha256)
            return self._cache.get(key)
        except Exception:
            return None

    def put(self, result: VLMJudgeResult):
        """Store result in cache."""
        key = self._get_cache_key(result.image_sha256)
        self._cache[key] = result

        # Append to manifest (atomic append)
        try:
            with open(self.manifest_path, 'a') as f:
                f.write(json.dumps(result.to_dict()) + "\n")
        except Exception as e:
            logger.warning(f"Failed to write cache entry: {e}")

    def get_stats(self) -> Dict:
        """Get cache statistics."""
        return {
            "total_cached": len(self._cache),
            "cache_dir": str(self.cache_dir),
        }


# =============================================================================
# JSON VALIDATION
# =============================================================================

def validate_vlm_response(response: Dict) -> Tuple[bool, List[str]]:
    """
    Validate VLM response against required schema.

    Returns:
        (is_valid, list_of_errors)
    """
    errors = []

    # Check required top-level fields
    for field_name, field_spec in REQUIRED_FIELDS.items():
        if field_name not in response:
            errors.append(f"Missing required field: {field_name}")
            continue

        value = response[field_name]
        field_type = field_spec["type"]

        if field_type == "object":
            if not isinstance(value, dict):
                errors.append(f"Field {field_name} must be an object")
            else:
                for req_key in field_spec.get("required", []):
                    if req_key not in value:
                        errors.append(f"Field {field_name} missing required key: {req_key}")

        elif field_type == "list":
            if not isinstance(value, list):
                errors.append(f"Field {field_name} must be a list")

        elif field_type == "number":
            if not isinstance(value, (int, float)):
                errors.append(f"Field {field_name} must be a number")

        elif field_type == "string":
            if not isinstance(value, str):
                errors.append(f"Field {field_name} must be a string")
            if "enum" in field_spec and value not in field_spec["enum"]:
                errors.append(f"Field {field_name} must be one of {field_spec['enum']}")

    # Validate score ranges
    for score_field in ["face_quality", "technical", "aesthetic", "lora_suitability"]:
        if score_field in response and isinstance(response[score_field], dict):
            score = response[score_field].get("score")
            if score is not None:
                if not isinstance(score, (int, float)) or score < 0 or score > 100:
                    errors.append(f"{score_field}.score must be 0-100")

    if "overall_score" in response:
        score = response["overall_score"]
        if not isinstance(score, (int, float)) or score < 0 or score > 100:
            errors.append("overall_score must be 0-100")

    return len(errors) == 0, errors


def parse_json_from_text(text: str) -> Optional[Dict]:
    """
    Extract JSON from VLM text response.
    Handles markdown code blocks and extra text.
    """
    # Try direct parse first
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        pass

    # Try to extract JSON from markdown code block
    json_pattern = r'```(?:json)?\s*(\{[\s\S]*?\})\s*```'
    match = re.search(json_pattern, text)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass

    # Try to find JSON object in text
    brace_pattern = r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}'
    matches = re.findall(brace_pattern, text, re.DOTALL)
    for match in matches:
        try:
            parsed = json.loads(match)
            if isinstance(parsed, dict) and "overall_score" in parsed:
                return parsed
        except json.JSONDecodeError:
            continue

    return None


# =============================================================================
# ROUTING LOGIC
# =============================================================================

def determine_routing(response: Dict, flags: List[str]) -> Tuple[str, float, str]:
    """
    Determine routing decision based on scores and flags.

    Returns:
        (decision, confidence, reason)
        decision: "keep", "reject", "review"
    """
    # Check for hard reject conditions
    face_visibility = response.get("face_quality", {}).get("visibility", "full")
    if face_visibility == "occluded":
        return "reject", 0.95, "Face is occluded"

    technical_score = response.get("technical", {}).get("score", 50)
    if technical_score < HARD_REJECT_THRESHOLDS["technical_score_min"]:
        return "reject", 0.90, f"Technical quality too low ({technical_score}/100)"

    overall_score = response.get("overall_score", 50)
    if overall_score < HARD_REJECT_THRESHOLDS["overall_score_min"]:
        return "reject", 0.85, f"Overall score too low ({overall_score}/100)"

    # Check for review flags
    review_needed = [f for f in flags if f in REVIEW_FLAGS]
    if review_needed:
        return "review", 0.70, f"Flagged for review: {', '.join(review_needed)}"

    # Check recommendation from VLM
    vlm_recommendation = response.get("recommendation", "keep")
    if vlm_recommendation == "reject":
        return "reject", 0.80, response.get("reason", "VLM recommended rejection")
    elif vlm_recommendation == "review":
        return "review", 0.75, response.get("reason", "VLM recommended review")

    # Default to keep if passes all checks
    confidence = min(1.0, overall_score / 100 + 0.1)
    return "keep", confidence, f"Passed all checks (score: {overall_score}/100)"


# =============================================================================
# VLM INFERENCE
# =============================================================================

class VLMJudge:
    """
    VLM-based image judge using Qwen2.5-VL.

    Handles model loading, inference, and result parsing.
    """

    def __init__(self, config: VLMJudgeConfig):
        self.config = config
        self.model = None
        self.processor = None
        self.device = None
        self._loaded = False

    def _get_device(self) -> str:
        """Determine device to use."""
        if self.config.device != "auto":
            return self.config.device

        if torch.cuda.is_available():
            # Check if CUDA kernels are compatible
            try:
                x = torch.tensor([1.0], device='cuda')
                _ = x * 2
                return "cuda"
            except RuntimeError:
                logger.warning("CUDA available but kernels incompatible, using CPU")
                return "cpu"
        return "cpu"

    def load(self):
        """Load VLM model and processor with fallback support."""
        if self._loaded:
            return

        from transformers import AutoProcessor, AutoModelForVision2Seq

        self.device = self._get_device()

        # Model fallback chain: try primary, then fallback to 7B
        models_to_try = [self.config.model_id]
        if self.config.model_id != DEFAULT_MODEL_ID:
            models_to_try.append(DEFAULT_MODEL_ID)  # Fallback to 7B

        last_error = None
        for model_id in models_to_try:
            logger.info(f"VLM Judge: Loading {model_id} on {self.device}...")

            try:
                self.processor = AutoProcessor.from_pretrained(
                    model_id,
                    trust_remote_code=True,
                )

                # Load with appropriate dtype and device mapping
                if self.device == "cuda":
                    self.model = AutoModelForVision2Seq.from_pretrained(
                        model_id,
                        torch_dtype=torch.bfloat16,
                        device_map="auto",
                        trust_remote_code=True,
                    )
                else:
                    self.model = AutoModelForVision2Seq.from_pretrained(
                        model_id,
                        torch_dtype=torch.float32,
                        device_map="cpu",
                        trust_remote_code=True,
                    )

                self.model.eval()
                self._loaded = True
                self._loaded_model_id = model_id
                logger.info(f"VLM Judge loaded successfully: {model_id}")
                return

            except Exception as e:
                last_error = e
                logger.warning(f"Failed to load {model_id}: {e}")
                # Clean up partial state
                self.model = None
                self.processor = None
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                if model_id != models_to_try[-1]:
                    logger.info(f"Falling back to next model...")

        # All models failed
        error_msg = f"VLM Judge: All models failed to load. Last error: {last_error}"
        logger.error(error_msg)
        raise RuntimeError(error_msg)

    def unload(self):
        """Unload model to free memory."""
        self.model = None
        self.processor = None
        self._loaded = False
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

    def _generate(self, image: Image.Image, prompt: str) -> str:
        """Generate VLM response for image."""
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
        inputs = {
            k: v.to(self.model.device) if isinstance(v, torch.Tensor) else v
            for k, v in inputs.items()
        }

        # Set seed for reproducibility
        if self.config.seed is not None:
            torch.manual_seed(self.config.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(self.config.seed)

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.config.max_new_tokens,
                do_sample=self.config.temperature > 0,
                temperature=self.config.temperature if self.config.temperature > 0 else None,
                top_p=0.9 if self.config.temperature > 0 else None,
            )

        generated = output_ids[:, inputs['input_ids'].shape[1]:]
        response = self.processor.batch_decode(generated, skip_special_tokens=True)[0]
        return response.strip()

    def evaluate(self, image_path: Path, retry_on_fail: bool = True) -> VLMJudgeResult:
        """
        Evaluate a single image.

        Args:
            image_path: Path to image file
            retry_on_fail: If True, retry once on JSON parse/validation failure

        Returns:
            VLMJudgeResult with scores and routing decision
        """
        self.load()

        start_time = time.time()
        image_sha256 = compute_file_hash(image_path)

        try:
            image = Image.open(image_path).convert("RGB")
        except Exception as e:
            return VLMJudgeResult(
                image_path=str(image_path),
                image_sha256=image_sha256,
                model_id=self.config.model_id,
                prompt_version=PROMPT_VERSION,
                keep_decision="review",
                confidence=0.0,
                scores={},
                flags=["image_load_error"],
                reason=f"Failed to load image: {e}",
                timing_ms=int((time.time() - start_time) * 1000),
                error=str(e),
            )

        # Generate VLM response
        attempts = 2 if retry_on_fail else 1
        last_error = None

        for attempt in range(attempts):
            try:
                response_text = self._generate(image, VLM_JUDGE_PROMPT)
                logger.debug(f"VLM response (attempt {attempt + 1}): {response_text[:200]}...")

                # Parse JSON
                parsed = parse_json_from_text(response_text)
                if parsed is None:
                    raise ValueError("Failed to parse JSON from VLM response")

                # Validate schema
                is_valid, errors = validate_vlm_response(parsed)
                if not is_valid:
                    raise ValueError(f"Schema validation failed: {errors}")

                # Extract data and determine routing
                flags = parsed.get("flags", [])
                decision, confidence, reason = determine_routing(parsed, flags)

                scores = {
                    "face_quality": parsed.get("face_quality", {}),
                    "technical": parsed.get("technical", {}),
                    "aesthetic": parsed.get("aesthetic", {}),
                    "lora_suitability": parsed.get("lora_suitability", {}),
                    "overall_score": parsed.get("overall_score", 0),
                }

                return VLMJudgeResult(
                    image_path=str(image_path),
                    image_sha256=image_sha256,
                    model_id=self.config.model_id,
                    prompt_version=PROMPT_VERSION,
                    keep_decision=decision,
                    confidence=confidence,
                    scores=scores,
                    flags=flags,
                    reason=reason,
                    timing_ms=int((time.time() - start_time) * 1000),
                )

            except Exception as e:
                last_error = e
                logger.warning(f"VLM evaluation attempt {attempt + 1} failed: {e}")
                if attempt < attempts - 1:
                    logger.info("Retrying...")

        # All attempts failed - route to review
        return VLMJudgeResult(
            image_path=str(image_path),
            image_sha256=image_sha256,
            model_id=self.config.model_id,
            prompt_version=PROMPT_VERSION,
            keep_decision="review",
            confidence=0.0,
            scores={},
            flags=["vlm_parse_error"],
            reason=f"VLM evaluation failed after {attempts} attempts",
            timing_ms=int((time.time() - start_time) * 1000),
            error=str(last_error),
        )


# =============================================================================
# STAGE RUNNER
# =============================================================================

def run_vlm_judge(
    input_dir: Path,
    output_dir: Path,
    config=None,
) -> Dict:
    """
    Run VLM Judge stage on all images in input directory.

    Args:
        input_dir: Directory containing images to evaluate
        output_dir: Directory for VLM judge outputs (kept/rejected/review dirs)
        config: Pipeline configuration

    Returns:
        Statistics dictionary
    """
    logger.info("=" * 60)
    logger.info("VLM JUDGE: Semantic Quality Evaluation")
    logger.info("=" * 60)

    if config is None:
        from pipeline_config import get_config
        config = get_config()

    # Initialize VLM Judge config from pipeline config
    vlm_config = VLMJudgeConfig(
        enabled=getattr(config, 'VLM_JUDGE_ENABLED', True),
        model_id=getattr(config, 'VLM_JUDGE_MODEL', DEFAULT_MODEL_ID),
        batch_size=getattr(config, 'VLM_JUDGE_BATCH_SIZE', 1),
        max_new_tokens=getattr(config, 'VLM_JUDGE_MAX_TOKENS', 320),
        temperature=getattr(config, 'VLM_JUDGE_TEMPERATURE', 0.0),
        device=getattr(config, 'VLM_JUDGE_DEVICE', 'auto'),
        cache_dir=getattr(config, 'VLM_JUDGE_CACHE_DIR', output_dir / "vlm_cache"),
        min_final_score=getattr(config, 'VLM_JUDGE_MIN_SCORE', 50.0),
        seed=getattr(config, 'RANDOM_SEED', None),
    )

    # Create output directories
    output_dir = Path(output_dir)
    kept_dir = output_dir / "kept"
    rejected_dir = output_dir / "rejected"
    review_dir = output_dir / "review"

    for d in [kept_dir, rejected_dir, review_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # Initialize cache
    cache_dir = vlm_config.cache_dir or output_dir / "vlm_cache"
    cache = VLMJudgeCache(cache_dir, vlm_config.model_id, vlm_config)

    # Get images to process
    extensions = getattr(config, 'SUPPORTED_EXTENSIONS', {".jpg", ".jpeg", ".png", ".webp"})
    image_paths = sorted([
        f for f in Path(input_dir).iterdir()
        if f.is_file() and f.suffix.lower() in extensions
    ])

    logger.info(f"Found {len(image_paths)} images to evaluate")
    logger.info(f"Model: {vlm_config.model_id}")
    logger.info(f"Cache: {cache.get_stats()['total_cached']} cached results")

    # Initialize VLM
    judge = VLMJudge(vlm_config)

    # Process images
    stats = {
        "total": len(image_paths),
        "kept": 0,
        "rejected": 0,
        "review": 0,
        "cached": 0,
        "errors": 0,
    }

    results = []

    for i, image_path in enumerate(image_paths, 1):
        logger.info(f"[{i}/{len(image_paths)}] {image_path.name}")

        # Check cache first
        cached_result = cache.get(image_path)
        if cached_result:
            logger.info(f"  -> Cached: {cached_result.keep_decision}")
            result = cached_result
            stats["cached"] += 1
        else:
            # Evaluate with VLM
            result = judge.evaluate(image_path)
            cache.put(result)
            logger.info(f"  -> {result.keep_decision} (score: {result.scores.get('overall_score', 'N/A')}, {result.timing_ms}ms)")

        results.append(result)

        # Route image to appropriate directory
        if result.keep_decision == "keep":
            stats["kept"] += 1
            dest = kept_dir / image_path.name
        elif result.keep_decision == "reject":
            stats["rejected"] += 1
            dest = rejected_dir / image_path.name
        else:  # review
            stats["review"] += 1
            dest = review_dir / image_path.name

        if result.error:
            stats["errors"] += 1

        # Copy image to destination (atomic write for reliability)
        if not atomic_write_image(image_path, dest):
            logger.error(f"Failed to copy {image_path.name} to {dest}")

        # Periodic GPU cleanup
        if i % 10 == 0:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Unload VLM
    judge.unload()

    # Write results summary
    summary_path = output_dir / "vlm_judge_summary.json"
    summary = {
        "stats": stats,
        "config": {
            "model_id": vlm_config.model_id,
            "prompt_version": PROMPT_VERSION,
            "temperature": vlm_config.temperature,
            "min_final_score": vlm_config.min_final_score,
        },
        "results": [r.to_dict() for r in results],
    }
    atomic_write_json(summary, summary_path)

    logger.info("")
    logger.info("VLM Judge Results:")
    logger.info(f"  Total:    {stats['total']}")
    logger.info(f"  Kept:     {stats['kept']}")
    logger.info(f"  Rejected: {stats['rejected']}")
    logger.info(f"  Review:   {stats['review']}")
    logger.info(f"  Cached:   {stats['cached']}")
    logger.info(f"  Errors:   {stats['errors']}")

    return stats


# =============================================================================
# CLI
# =============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="VLM Judge for image quality")
    parser.add_argument("--input", "-i", type=Path, required=True, help="Input directory")
    parser.add_argument("--output", "-o", type=Path, required=True, help="Output directory")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_ID, help="Model ID")
    parser.add_argument("--temperature", type=float, default=0.0, help="Temperature")
    parser.add_argument("--device", type=str, default="auto", help="Device (auto/cuda/cpu)")
    args = parser.parse_args()

    # Create minimal config
    class MinimalConfig:
        VLM_JUDGE_MODEL = args.model
        VLM_JUDGE_TEMPERATURE = args.temperature
        VLM_JUDGE_DEVICE = args.device
        SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
        RANDOM_SEED = 42

    stats = run_vlm_judge(args.input, args.output, MinimalConfig())
    print(f"\nCompleted: {stats['kept']} kept, {stats['rejected']} rejected, {stats['review']} review")
