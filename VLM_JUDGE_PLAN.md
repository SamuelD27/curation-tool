# VLM-as-a-Judge Module Design Plan

**Status:** Design Document (NOT for implementation yet)
**Author:** NeMo Pipeline Team
**Date:** 2025-01-XX
**Target Pipeline Version:** v2.0 (post pre-vlm-hardening)

---

## 1. Executive Summary

This document outlines the design for a VLM-as-a-Judge module to be integrated into the NeMo LoRA Image Curation Pipeline. The module will use vision-language models to score, rank, and filter images based on quality criteria specific to identity LoRA training.

### Goals
1. Replace heuristic-only scoring (blur, brightness) with semantic quality assessment
2. Filter images with identity confusion (wrong person, occluded face)
3. Score aesthetic quality using VLM reasoning
4. Rank images for curriculum learning (easy-to-hard ordering)
5. Maintain deterministic, reproducible results

### Non-Goals (Phase 1)
- Multi-turn dialog for refinement
- Active learning loops
- Real-time inference during training
- Fine-tuning the judge model itself

---

## 2. Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                        VLM Judge Module                              │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  ┌─────────────┐    ┌──────────────┐    ┌─────────────────────┐     │
│  │   Image     │───▶│  VLM Judge   │───▶│   Structured        │     │
│  │   Batch     │    │   (Qwen2-VL) │    │   Scores + Reasons  │     │
│  └─────────────┘    └──────────────┘    └─────────────────────┘     │
│                            │                        │                │
│                            │                        ▼                │
│                     ┌──────┴──────┐        ┌───────────────┐        │
│                     │   Prompts   │        │   Aggregator  │        │
│                     │   Registry  │        │   + Ranker    │        │
│                     └─────────────┘        └───────────────┘        │
│                                                    │                 │
│                                                    ▼                 │
│                                           ┌───────────────┐         │
│                                           │  Filter/Sort  │         │
│                                           │    Output     │         │
│                                           └───────────────┘         │
└─────────────────────────────────────────────────────────────────────┘
```

### Components

1. **VLM Judge Core**: Single VLM model (Qwen2.5-VL-7B or 32B) with structured output
2. **Prompts Registry**: Collection of specialized prompts for different quality axes
3. **Aggregator**: Combines per-axis scores into final ranking
4. **Filter/Sort**: Applies thresholds and produces final dataset

---

## 3. Quality Axes (Scoring Dimensions)

The VLM Judge will evaluate images on multiple axes, each with its own prompt:

### 3.1 Identity Consistency (Critical)
- **Purpose**: Detect if the subject matches the target identity
- **Scoring**: Binary (0/1) + confidence (0-100)
- **Implementation**: Compare against reference images from the same batch

### 3.2 Face Quality
- **Criteria**:
  - Face visibility (fully visible, partial, occluded)
  - Expression naturalness
  - Eye contact/gaze direction
  - Lighting on face
- **Scoring**: 0-100 continuous

### 3.3 Pose Diversity (for LoRA training)
- **Criteria**:
  - Body pose category (frontal, 3/4, profile, back)
  - Hand visibility
  - Full body vs. crop type
- **Output**: Categorical + diversity score within batch

### 3.4 Technical Quality
- **Criteria**:
  - Focus/sharpness (VLM can detect motion blur, out-of-focus)
  - Compression artifacts
  - Noise level
  - Resolution adequacy
- **Scoring**: 0-100 continuous

### 3.5 Aesthetic Quality
- **Criteria**:
  - Composition
  - Color harmony
  - Professional look
  - Distracting elements
- **Scoring**: 0-100 continuous

### 3.6 LoRA Training Suitability
- **Criteria**:
  - Clean background vs. cluttered
  - Subject prominence (% of frame)
  - Other people in frame (confusion risk)
  - Text/watermarks present
- **Scoring**: 0-100 + categorical flags

---

## 4. Prompt Design

### 4.1 Prompt Structure

```
<system>
You are an expert image quality evaluator for AI training datasets.
Evaluate images for identity LoRA training with strict criteria.
Always respond in the exact JSON format specified.
</system>

<user>
[IMAGE]

Evaluate this image for {axis_name}.

Criteria:
{axis_criteria}

Respond in this exact JSON format:
{
  "score": <0-100>,
  "confidence": <0-100>,
  "flags": [<list of detected issues>],
  "reasoning": "<1-2 sentence explanation>"
}
</user>
```

### 4.2 Multi-Axis Single-Pass Prompt (Efficiency Option)

For production, a single prompt evaluating all axes reduces VLM calls by 6x:

```
Evaluate this image across ALL of these axes for LoRA training suitability:

1. IDENTITY: Does the subject appear to be a single consistent person?
2. FACE: Rate face quality (visibility, expression, lighting)
3. POSE: Categorize pose and rate diversity value
4. TECHNICAL: Rate sharpness, noise, artifacts
5. AESTHETIC: Rate composition, colors, professionalism
6. LORA_FIT: Rate overall suitability for identity LoRA training

Respond as JSON:
{
  "identity": {"score": 0-100, "is_single_person": bool, "flags": []},
  "face": {"score": 0-100, "visibility": "full|partial|occluded", "flags": []},
  "pose": {"category": "frontal|3-4|profile|back", "score": 0-100},
  "technical": {"score": 0-100, "flags": []},
  "aesthetic": {"score": 0-100},
  "lora_fit": {"score": 0-100, "exclude_reason": null|"string"}
}
```

### 4.3 Determinism Strategy

To ensure reproducible scores:
- **Temperature**: 0 (greedy decoding)
- **Seed**: Fixed per run (from config.RANDOM_SEED)
- **Top-p**: Disabled (top_p=1.0)
- **Single sample**: No majority voting (too expensive)

---

## 5. Aggregation and Ranking

### 5.1 Score Aggregation Formula

```python
final_score = (
    w_identity * identity_score +      # Weight: 0.30 (critical)
    w_face * face_score +              # Weight: 0.25
    w_technical * technical_score +    # Weight: 0.20
    w_aesthetic * aesthetic_score +    # Weight: 0.15
    w_lora_fit * lora_fit_score        # Weight: 0.10
) * diversity_multiplier               # 0.8-1.2 based on pose diversity
```

Weights are configurable via `pipeline_config.py`.

### 5.2 Hard Filters (Automatic Exclusion)

Images are excluded if:
- `identity.is_single_person == False`
- `face.visibility == "occluded"`
- `lora_fit.exclude_reason != null`
- `technical.score < 30`

### 5.3 Ranking Output

Final output is a CSV with:
```csv
filename,final_score,rank,identity,face,pose,technical,aesthetic,lora_fit,exclude_reason
img001.png,87.5,1,95,90,frontal,85,82,90,
img002.png,72.3,2,90,75,3-4,70,65,78,
img003.png,0,EXCLUDED,40,20,occluded,60,50,0,"Multiple people detected"
```

---

## 6. Integration with Existing Pipeline

### 6.1 New Stage: Stage 2B (VLM Quality)

Insert after Stage 2 (Initial Scoring) or replace Stage 2:

```
Stage 1: Dedup
Stage 2: Initial Scoring (blur, brightness - KEEP as fast pre-filter)
Stage 2B: VLM Judge (NEW) - detailed semantic scoring
Stage 3: Enhancement
Stage 4: Re-scoring
Stage 5: Captioning
```

### 6.2 Configuration Additions

```python
@dataclass
class PipelineConfig:
    # ... existing config ...

    # VLM Judge Settings
    ENABLE_VLM_JUDGE: bool = True
    VLM_JUDGE_MODEL: str = "Qwen/Qwen2.5-VL-7B-Instruct"
    VLM_JUDGE_TEMPERATURE: float = 0.0  # Deterministic
    VLM_JUDGE_BATCH_SIZE: int = 8

    # Score Weights
    VLM_WEIGHT_IDENTITY: float = 0.30
    VLM_WEIGHT_FACE: float = 0.25
    VLM_WEIGHT_TECHNICAL: float = 0.20
    VLM_WEIGHT_AESTHETIC: float = 0.15
    VLM_WEIGHT_LORA_FIT: float = 0.10

    # Thresholds
    VLM_MIN_SCORE: float = 50.0  # Minimum final score to keep
    VLM_HARD_EXCLUDE_MULTI_PERSON: bool = True
```

### 6.3 CLI Additions

```bash
python run_pipeline.py --enable-vlm-judge
python run_pipeline.py --vlm-judge-model "Qwen/Qwen2.5-VL-32B-Instruct"
python run_pipeline.py --vlm-min-score 60
```

---

## 7. Performance Considerations

### 7.1 Latency Estimates

| Model | Per-Image Latency | Batch of 100 |
|-------|------------------|--------------|
| Qwen2.5-VL-7B | ~3s | ~5 min |
| Qwen2.5-VL-32B | ~8s | ~13 min |
| Qwen2.5-VL-72B | ~15s | ~25 min |

### 7.2 Optimization Strategies

1. **Fast pre-filter**: Use Stage 2 heuristics to reject obvious failures before VLM
2. **Single-pass multi-axis**: One VLM call per image (not 6 separate calls)
3. **Batched inference**: Process multiple images per forward pass
4. **Quantization**: Use 4-bit or 8-bit for larger models
5. **Early termination**: Stop processing image if identity fails

### 7.3 Memory Management

```python
# Clear VLM after judge stage before enhancement
vlm_judge.unload()
torch.cuda.empty_cache()
```

---

## 8. Failure Modes and Mitigations

| Failure Mode | Detection | Mitigation |
|--------------|-----------|------------|
| VLM hallucinates scores | Score > 100 or < 0 | Clamp values, log anomaly |
| JSON parse error | Invalid JSON response | Retry with stricter prompt, fallback to 0 |
| Identity mismatch | Low identity score | Exclude from training set |
| OOM during inference | CUDA error | Reduce batch size, use quantization |
| Inconsistent scoring | Same image, different scores | Use temperature=0, fixed seed |

---

## 9. Testing Strategy

### 9.1 Unit Tests
- Prompt formatting correctness
- JSON parsing robustness
- Score aggregation math
- Threshold filtering logic

### 9.2 Integration Tests
- End-to-end with small image set (5 images)
- Verify determinism (same input = same output)
- Memory cleanup verification

### 9.3 Quality Validation
- Manual review of top-10 and bottom-10 ranked images
- Compare VLM rankings to human rankings on 50-image sample
- A/B test LoRA quality with/without VLM filtering

---

## 10. Rollout Plan

### Phase 1: Prototype (This Design)
- Design document review
- Prompt engineering on 20 test images
- Validate determinism

### Phase 2: Implementation
- Create `stage2b_vlm_judge.py`
- Add config options
- Integration tests

### Phase 3: Validation
- Test on 500-image dataset
- Compare to heuristic-only baseline
- Measure LoRA quality improvement

### Phase 4: Production
- Enable by default
- Documentation update
- Performance monitoring

---

## 11. Open Questions

1. **Reference images for identity**: Should we require user to provide 3-5 reference images of the target person for identity verification?

2. **Ensemble judging**: Worth using 2 different VLMs and averaging scores for robustness?

3. **Feedback loop**: Should rejected images be logged for human review to improve prompts?

4. **Cost vs. quality**: Is 7B model sufficient or does 32B provide significantly better rankings?

---

## 12. Appendix: Example VLM Outputs

### Good Image (Score: 92)
```json
{
  "identity": {"score": 98, "is_single_person": true, "flags": []},
  "face": {"score": 95, "visibility": "full", "flags": []},
  "pose": {"category": "3-4", "score": 88},
  "technical": {"score": 90, "flags": []},
  "aesthetic": {"score": 85},
  "lora_fit": {"score": 95, "exclude_reason": null}
}
```

### Bad Image (Excluded)
```json
{
  "identity": {"score": 30, "is_single_person": false, "flags": ["multiple_people"]},
  "face": {"score": 45, "visibility": "partial", "flags": ["face_occluded"]},
  "pose": {"category": "frontal", "score": 60},
  "technical": {"score": 70, "flags": ["slight_blur"]},
  "aesthetic": {"score": 55},
  "lora_fit": {"score": 0, "exclude_reason": "Multiple people detected, identity confusion risk"}
}
```

---

## Document History

| Version | Date | Changes |
|---------|------|---------|
| 0.1 | 2025-01-XX | Initial design document |
