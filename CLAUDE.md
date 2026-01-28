# NeMo LoRA Image Curation Pipeline

A streamlined image curation pipeline for preparing high-quality training datasets for identity LoRA fine-tuning. Designed for RunPod with RTX 6000 Pro.

## Pipeline Stages

1. **Duplicate Removal** - pHash + CLIP embeddings to remove exact and semantic duplicates
2. **Initial Quality Scoring** - Aesthetic score, blur detection, brightness analysis
3. **Cropping & Enhancement** - Face/body/upper-body crops, Real-ESRGAN upscaling, GFPGAN face restoration
4. **Post-Enhancement Scoring** - Quality delta tracking
5. **VLM Judge** (Optional) - Semantic quality scoring using Qwen2.5-VL-7B
6. **Detailed Captioning** - Uncensored full-body descriptions using Qwen2.5-VL-72B

## File Structure

```
NeMo/
├── input/                    # Raw input images
├── output/
│   ├── 1_deduplicated/       # After duplicate removal
│   ├── 2_initial_scored/     # After quality scoring
│   ├── 3_enhanced/           # After cropping/enhancement
│   ├── 4_rescored/           # After post-enhancement scoring
│   ├── vlm_judge/            # VLM Judge results (kept/rejected/review)
│   └── final/                # Final images + captions
├── scripts/
│   ├── prefetch_vlm_model.py # Pre-download VLM models
│   └── smoke_test_vlm_judge.py # VLM Judge smoke test
├── pipeline_config.py        # Configuration
├── stage1_dedup.py           # Duplicate removal
├── stage2_scoring.py         # Quality scoring (used for stages 2 & 4)
├── stage3_enhance.py         # Cropping & enhancement
├── stage_vlm_judge.py        # VLM semantic scoring (optional)
├── stage5_caption.py         # Detailed captioning
├── run_pipeline.py           # Main orchestrator
├── sync_to_runpod.sh         # Sync local -> RunPod
├── sync_from_runpod.sh       # Sync RunPod -> local
└── requirements_runpod.txt   # RunPod dependencies
```

## Required Environment Variables

Copy `.env.example` to `.env` and fill in your credentials:

```bash
cp .env.example .env
```

| Variable | Purpose | Required For |
|----------|---------|--------------|
| `DOCKERHUB_USER` | Docker Hub username | Docker builds |
| `DOCKERHUB_TOKEN` | Docker Hub access token | Docker builds |
| `HF_TOKEN` | Hugging Face token | Model downloads |
| `R2_ACCESS_KEY` | Cloudflare R2 access key | Output sync |
| `R2_SECRET_KEY` | Cloudflare R2 secret key | Output sync |
| `R2_ENDPOINT` | Cloudflare R2 endpoint URL | Output sync |
| `R2_BUCKET` | R2 bucket name | Output sync |

**Note:** Never commit `.env` or any file containing real credentials.

## Quick Start (RunPod)

### 1. Upload to RunPod
```bash
./sync_to_runpod.sh root@<your-runpod-ip>
```

### 2. Install Dependencies
```bash
cd /workspace/nemo
pip install -r requirements_runpod.txt
pip install git+https://github.com/TencentARC/GFPGAN.git
```

### 3. Run Pipeline
```bash
python run_pipeline.py
```

### 4. Download Results
```bash
./sync_from_runpod.sh root@<your-runpod-ip>
```

## CLI Options

```bash
python run_pipeline.py --help
python run_pipeline.py --input ./my_images --output ./my_output
python run_pipeline.py --trigger CUSTOMTOK
```

## Models Used

| Model | Purpose | VRAM |
|-------|---------|------|
| CLIP ViT-L/14 | Embeddings for dedup | ~2GB |
| NeMo Aesthetic | Quality scoring | ~500MB |
| RetinaFace | Face detection | ~2GB |
| YOLOv8x | Body detection | ~1GB |
| Real-ESRGAN | Upscaling | ~1GB |
| GFPGAN | Face restoration | ~1GB |
| Qwen2.5-VL-7B | VLM Judge (optional) | ~16GB |
| Qwen2.5-VL-72B | Captioning | ~40GB |

Total peak VRAM: ~45GB (fits on RTX 6000 Pro 48GB)

## VLM Judge (Optional Stage)

The VLM Judge uses a Vision-Language Model to score images for LoRA training suitability.
It evaluates multiple quality axes in a single pass and routes images to keep/reject/review.

### Enabling VLM Judge

```bash
# Enable with default 7B model
python run_pipeline.py --enable-vlm-judge

# Use 32B model for better quality
python run_pipeline.py --enable-vlm-judge --vlm-model-id Qwen/Qwen2.5-VL-32B-Instruct

# Pre-download model for faster startup
python scripts/prefetch_vlm_model.py --fast
```

### VLM Judge CLI Options

| Option | Default | Description |
|--------|---------|-------------|
| `--enable-vlm-judge` | Off | Enable VLM Judge stage |
| `--vlm-model-id` | Qwen/Qwen2.5-VL-7B-Instruct | HuggingFace model ID |
| `--vlm-batch-size` | 1 | Batch size for inference |
| `--vlm-max-new-tokens` | 320 | Max tokens for JSON response |
| `--vlm-temperature` | 0.0 | Temperature (0 = deterministic) |
| `--vlm-device` | auto | Device: auto, cuda, cpu |
| `--vlm-cache` | output/vlm_cache | Cache directory |
| `--vlm-min-final-score` | 50 | Minimum score to keep (0-100) |

### Quality Axes Evaluated

1. **Face Quality** - Visibility (full/partial/occluded), lighting, expression
2. **Technical** - Sharpness, noise, artifacts, resolution
3. **Aesthetic** - Composition, colors, professional look
4. **LoRA Suitability** - Background cleanliness, subject prominence

### Routing Logic

Images are routed to one of three directories:
- **kept/** - Score >= threshold, passes all checks
- **rejected/** - Hard fails (occluded face, technical score < 25, overall < 30)
- **review/** - Flagged for human review (multiple people, watermarks, etc.)

### Caching

Results are cached based on: `sha256(image) + model_id + prompt_version + params`

This enables:
- Idempotent re-runs (same inputs = same outputs)
- Fast resumption after interruption
- Consistent results across runs

### Smoke Test

```bash
python scripts/smoke_test_vlm_judge.py
python scripts/smoke_test_vlm_judge.py --with-inference  # Full test with model
```
