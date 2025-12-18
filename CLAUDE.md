# NeMo LoRA Image Curation Pipeline

A streamlined image curation pipeline for preparing high-quality training datasets for identity LoRA fine-tuning. Designed for RunPod with RTX 6000 Pro.

## Pipeline Stages

1. **Duplicate Removal** - pHash + CLIP embeddings to remove exact and semantic duplicates
2. **Initial Quality Scoring** - Aesthetic score, blur detection, brightness analysis
3. **Cropping & Enhancement** - Face/body/upper-body crops, Real-ESRGAN upscaling, GFPGAN face restoration
4. **Post-Enhancement Scoring** - Quality delta tracking
5. **Detailed Captioning** - Uncensored full-body descriptions using Qwen2.5-VL-72B

## File Structure

```
NeMo/
├── input/                    # Raw input images
├── output/
│   ├── 1_deduplicated/       # After duplicate removal
│   ├── 2_initial_scored/     # After quality scoring
│   ├── 3_enhanced/           # After cropping/enhancement
│   ├── 4_rescored/           # After post-enhancement scoring
│   └── final/                # Final images + captions
├── pipeline_config.py        # Configuration
├── stage1_dedup.py           # Duplicate removal
├── stage2_scoring.py         # Quality scoring (used for stages 2 & 4)
├── stage3_enhance.py         # Cropping & enhancement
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
| Qwen2.5-VL-72B | Captioning | ~40GB |

Total peak VRAM: ~45GB (fits on RTX 6000 Pro 48GB)
