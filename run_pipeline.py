#!/usr/bin/env python3
"""
NeMo LoRA Image Curation Pipeline
==================================

Streamlined pipeline for preparing training datasets for identity LoRA.
Designed for RunPod with RTX 6000 Pro.

Stages:
1. Duplicate Removal (pHash + CLIP)
2. Initial Quality Scoring
3. Cropping & Enhancement (face/body crops, upscaling, face restoration)
4. Post-Enhancement Scoring
5. Detailed Uncensored Captioning

Usage:
    python run_pipeline.py
    python run_pipeline.py --input ./my_images --output ./my_output
    python run_pipeline.py --trigger CUSTOMTOK --skip-dedup
    python run_pipeline.py --resume  # Resume from previous run
"""

import argparse
import shutil
import sys
import time
from datetime import timedelta
from pathlib import Path
import logging
import platform

from pipeline_utils import (
    generate_run_id,
    load_run_state,
    save_run_state,
    set_random_seeds,
    StageManifest,
    atomic_write_image,
    generate_dataset_toml,
    split_train_val,
)
from pipeline_logging import (
    setup_pipeline_logging,
    get_pipeline_logger,
    log_pipeline_start,
    log_pipeline_complete,
    log_gpu_status,
    StepLogger,
    log_decision,
    log_external_call,
    log_batch_progress,
)

# Basic logging until pipeline logging is initialized
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)


def run_pipeline(config, resume: bool = False) -> dict:
    """
    Run the complete image curation pipeline.

    Args:
        config: PipelineConfig object
        resume: If True, resume from previous incomplete run

    Returns:
        Dictionary with statistics from all stages
    """
    from stage1_dedup import run_dedup
    from stage2_scoring import run_scoring
    from stage3_enhance import run_enhancement
    from stage5_caption import run_captioning
    from stage_vlm_judge import run_vlm_judge

    start_time = time.time()

    # Create directories first (needed for run state)
    config.create_directories()

    # Initialize or load run state
    run_state = None
    if resume:
        run_state = load_run_state(config.OUTPUT_DIR)
        if run_state:
            config.RUN_ID = run_state.get('run_id')
            logger.info(f"Resuming run: {config.RUN_ID}")
        else:
            logger.warning("No previous run state found, starting fresh")

    if not config.RUN_ID:
        config.RUN_ID = generate_run_id()

    # Initialize comprehensive logging system
    pipeline_logger = setup_pipeline_logging(
        output_dir=config.OUTPUT_DIR,
        run_id=config.RUN_ID,
        console_level=logging.INFO,
        file_level=logging.DEBUG,
    )

    # Set random seeds for reproducibility
    set_random_seeds(config.RANDOM_SEED)

    # Log pipeline start with full configuration
    pipeline_config_dict = {
        'run_id': config.RUN_ID,
        'input_dir': str(config.INPUT_DIR),
        'output_dir': str(config.OUTPUT_DIR),
        'trigger_word': config.TRIGGER_WORD,
        'caption_model': config.CAPTION_MODEL,
        'vlm_judge_enabled': config.VLM_JUDGE_ENABLED,
        'vlm_judge_model': config.VLM_JUDGE_MODEL if config.VLM_JUDGE_ENABLED else None,
        'random_seed': config.RANDOM_SEED,
        'resume_mode': resume,
        'dedup_algo': getattr(config, 'DEDUP_ALGO', 'pairwise'),
        'min_aesthetic_score': config.MIN_AESTHETIC_SCORE,
        'enable_face_crop': config.ENABLE_FACE_CROP,
        'enable_body_crop': config.ENABLE_BODY_CROP,
        'enable_upscale': config.ENABLE_UPSCALE,
        'multi_person_policy': config.MULTI_PERSON_POLICY,
        'platform': platform.system(),
        'python_version': platform.python_version(),
    }

    # Log GPU status at startup
    log_gpu_status(pipeline_logger)

    pipeline_logger.info("=" * 70)
    pipeline_logger.info("NEMO LORA IMAGE CURATION PIPELINE")
    pipeline_logger.info("=" * 70)
    pipeline_logger.info("")
    pipeline_logger.info("Configuration:")
    pipeline_logger.info(f"  Run ID:        {config.RUN_ID}")
    pipeline_logger.info(f"  Input:         {config.INPUT_DIR}")
    pipeline_logger.info(f"  Output:        {config.OUTPUT_DIR}")
    pipeline_logger.info(f"  Trigger Word:  {config.TRIGGER_WORD}")
    pipeline_logger.info(f"  Caption Model: {config.CAPTION_MODEL}")
    pipeline_logger.info(f"  VLM Judge:     {'Enabled (' + config.VLM_JUDGE_MODEL + ')' if config.VLM_JUDGE_ENABLED else 'Disabled'}")
    pipeline_logger.info(f"  Random Seed:   {config.RANDOM_SEED}")
    pipeline_logger.info(f"  Resume Mode:   {resume}")
    pipeline_logger.info("")

    log_pipeline_start(config.RUN_ID, pipeline_config_dict, pipeline_logger)

    # Initialize run state
    if not run_state:
        run_state = {
            'run_id': config.RUN_ID,
            'started_at': time.strftime('%Y-%m-%dT%H:%M:%S'),
            'config': {
                'input_dir': str(config.INPUT_DIR),
                'output_dir': str(config.OUTPUT_DIR),
                'trigger_word': config.TRIGGER_WORD,
                'random_seed': config.RANDOM_SEED,
            },
            'stages_completed': [],
        }
    save_run_state(config.OUTPUT_DIR, run_state)

    results = {
        'run_id': config.RUN_ID,
        'stage1_dedup': {},
        'stage2_scoring': {},
        'stage3_enhance': {},
        'stage4_rescoring': {},
        'vlm_judge': {},
        'stage5_caption': {},
        'success': True,
    }

    completed_stages = set(run_state.get('stages_completed', []))

    # =========================================================================
    # STAGE 1: Duplicate Removal
    # =========================================================================
    if 'stage1' in completed_stages:
        pipeline_logger.info("")
        pipeline_logger.info("=" * 70)
        pipeline_logger.info("STAGE 1: Duplicate Removal (SKIPPED - already complete)")
        pipeline_logger.info("=" * 70)
        log_decision("stage1_skip", "skipped", "Already completed in previous run",
                     {"completed_stages": list(completed_stages)}, pipeline_logger)
    else:
        pipeline_logger.info("")
        pipeline_logger.info("=" * 70)
        pipeline_logger.info("STAGE 1: Duplicate Removal")
        pipeline_logger.info("=" * 70)

        try:
            with log_external_call("stage_execution", "stage1_dedup", pipeline_logger) as call:
                results['stage1_dedup'] = run_dedup(
                    input_dir=config.INPUT_DIR,
                    output_dir=config.stage1_dedup_dir,
                    config=config,
                )
                call.set_result(
                    total=results['stage1_dedup'].get('total', 0),
                    kept=results['stage1_dedup'].get('kept', 0),
                )

            run_state['stages_completed'].append('stage1')
            save_run_state(config.OUTPUT_DIR, run_state)
            log_gpu_status(pipeline_logger)

        except Exception as e:
            pipeline_logger.error(f"Stage 1 failed: {e}", exc_info=True)
            results['success'] = False
            log_pipeline_complete(config.RUN_ID, results, time.time() - start_time, success=False, logger=pipeline_logger)
            return results

    # =========================================================================
    # STAGE 2: Initial Quality Scoring
    # =========================================================================
    if 'stage2' in completed_stages:
        pipeline_logger.info("")
        pipeline_logger.info("=" * 70)
        pipeline_logger.info("STAGE 2: Initial Quality Scoring (SKIPPED - already complete)")
        pipeline_logger.info("=" * 70)
        log_decision("stage2_skip", "skipped", "Already completed in previous run",
                     {"completed_stages": list(completed_stages)}, pipeline_logger)
    else:
        pipeline_logger.info("")
        pipeline_logger.info("=" * 70)
        pipeline_logger.info("STAGE 2: Initial Quality Scoring")
        pipeline_logger.info("=" * 70)

        try:
            with log_external_call("stage_execution", "stage2_scoring", pipeline_logger) as call:
                results['stage2_scoring'] = run_scoring(
                    input_dir=config.stage1_dedup_dir,
                    output_dir=config.stage2_scored_dir,
                    config=config,
                    stage_name="Stage 2",
                    filter_images=True,
                )
                call.set_result(
                    total=results['stage2_scoring'].get('total', 0),
                    passed=results['stage2_scoring'].get('passed', 0),
                )

            run_state['stages_completed'].append('stage2')
            save_run_state(config.OUTPUT_DIR, run_state)
            log_gpu_status(pipeline_logger)

        except Exception as e:
            pipeline_logger.error(f"Stage 2 failed: {e}", exc_info=True)
            results['success'] = False
            log_pipeline_complete(config.RUN_ID, results, time.time() - start_time, success=False, logger=pipeline_logger)
            return results

    # =========================================================================
    # STAGE 3: Cropping & Enhancement
    # =========================================================================
    if 'stage3' in completed_stages:
        pipeline_logger.info("")
        pipeline_logger.info("=" * 70)
        pipeline_logger.info("STAGE 3: Cropping & Enhancement (SKIPPED - already complete)")
        pipeline_logger.info("=" * 70)
        log_decision("stage3_skip", "skipped", "Already completed in previous run",
                     {"completed_stages": list(completed_stages)}, pipeline_logger)
    else:
        pipeline_logger.info("")
        pipeline_logger.info("=" * 70)
        pipeline_logger.info("STAGE 3: Cropping & Enhancement")
        pipeline_logger.info("=" * 70)

        try:
            with log_external_call("stage_execution", "stage3_enhance", pipeline_logger) as call:
                results['stage3_enhance'] = run_enhancement(
                    input_dir=config.stage2_scored_dir,
                    output_dir=config.stage3_enhanced_dir,
                    config=config,
                )
                call.set_result(
                    input_images=results['stage3_enhance'].get('input_images', 0),
                    output_images=results['stage3_enhance'].get('output_images', 0),
                    faces_detected=results['stage3_enhance'].get('faces_detected', 0),
                )

            run_state['stages_completed'].append('stage3')
            save_run_state(config.OUTPUT_DIR, run_state)
            log_gpu_status(pipeline_logger)

        except Exception as e:
            pipeline_logger.error(f"Stage 3 failed: {e}", exc_info=True)
            results['success'] = False
            log_pipeline_complete(config.RUN_ID, results, time.time() - start_time, success=False, logger=pipeline_logger)
            return results

    # =========================================================================
    # STAGE 4: Post-Enhancement Scoring
    # =========================================================================
    if 'stage4' in completed_stages:
        pipeline_logger.info("")
        pipeline_logger.info("=" * 70)
        pipeline_logger.info("STAGE 4: Post-Enhancement Scoring (SKIPPED - already complete)")
        pipeline_logger.info("=" * 70)
        log_decision("stage4_skip", "skipped", "Already completed in previous run",
                     {"completed_stages": list(completed_stages)}, pipeline_logger)
    else:
        pipeline_logger.info("")
        pipeline_logger.info("=" * 70)
        pipeline_logger.info("STAGE 4: Post-Enhancement Scoring")
        pipeline_logger.info("=" * 70)

        try:
            with log_external_call("stage_execution", "stage4_rescoring", pipeline_logger) as call:
                results['stage4_rescoring'] = run_scoring(
                    input_dir=config.stage3_enhanced_dir,
                    output_dir=config.stage4_rescored_dir,
                    config=config,
                    stage_name="Stage 4",
                    filter_images=False,  # Don't filter, just score for comparison
                )
                call.set_result(
                    total=results['stage4_rescoring'].get('total', 0),
                    passed=results['stage4_rescoring'].get('passed', 0),
                )

            run_state['stages_completed'].append('stage4')
            save_run_state(config.OUTPUT_DIR, run_state)
            log_gpu_status(pipeline_logger)

        except Exception as e:
            pipeline_logger.warning(f"Stage 4 failed (non-critical): {e}")
            # Non-critical, continue

    # =========================================================================
    # VLM JUDGE: Semantic Quality Scoring (Optional)
    # =========================================================================
    if config.VLM_JUDGE_ENABLED:
        if 'vlm_judge' in completed_stages:
            pipeline_logger.info("")
            pipeline_logger.info("=" * 70)
            pipeline_logger.info("VLM JUDGE: Semantic Quality Scoring (SKIPPED - already complete)")
            pipeline_logger.info("=" * 70)
            log_decision("vlm_judge_skip", "skipped", "Already completed in previous run",
                         {"completed_stages": list(completed_stages)}, pipeline_logger)
        else:
            pipeline_logger.info("")
            pipeline_logger.info("=" * 70)
            pipeline_logger.info("VLM JUDGE: Semantic Quality Scoring")
            pipeline_logger.info("=" * 70)

            try:
                with log_external_call("stage_execution", "vlm_judge", pipeline_logger,
                                       model=config.VLM_JUDGE_MODEL) as call:
                    results['vlm_judge'] = run_vlm_judge(
                        input_dir=config.stage3_enhanced_dir,
                        output_dir=config.vlm_judge_dir,
                        config=config,
                    )
                    call.set_result(
                        total=results['vlm_judge'].get('total', 0),
                        kept=results['vlm_judge'].get('kept', 0),
                        rejected=results['vlm_judge'].get('rejected', 0),
                        review=results['vlm_judge'].get('review', 0),
                    )

                run_state['stages_completed'].append('vlm_judge')
                save_run_state(config.OUTPUT_DIR, run_state)
                log_gpu_status(pipeline_logger)

            except Exception as e:
                pipeline_logger.error(f"VLM Judge failed: {e}", exc_info=True)
                # Non-critical - continue without VLM filtering
                pipeline_logger.warning("Continuing without VLM filtering")
                log_decision("vlm_judge_fallback", "continue_without", f"VLM Judge failed: {e}",
                             {"error_type": type(e).__name__}, pipeline_logger)

    # =========================================================================
    # Copy to final directory (atomic writes)
    # =========================================================================
    if 'copy_final' not in completed_stages:
        pipeline_logger.info("")
        pipeline_logger.info("Copying images to final directory...")

        # Source directory depends on whether VLM Judge ran
        if config.VLM_JUDGE_ENABLED and 'vlm_judge' in run_state.get('stages_completed', []):
            # Use VLM Judge kept images
            source_dir = config.vlm_judge_dir / "kept"
            source_type = "vlm_judge_kept"
            pipeline_logger.info(f"  Source: VLM Judge kept images")
        else:
            # Use enhanced images directly
            source_dir = config.stage3_enhanced_dir
            source_type = "enhanced_images"
            pipeline_logger.info(f"  Source: Enhanced images")

        log_decision("final_source", source_type, f"Using {source_type} for final output",
                     {"vlm_judge_enabled": config.VLM_JUDGE_ENABLED,
                      "vlm_judge_completed": 'vlm_judge' in run_state.get('stages_completed', [])},
                     pipeline_logger)

        copied = 0
        failed = 0
        if source_dir.exists():
            source_files = [f for f in source_dir.iterdir() if f.suffix.lower() in config.SUPPORTED_EXTENSIONS]
            for f in source_files:
                dst = config.final_dir / f.name
                if atomic_write_image(f, dst):
                    copied += 1
                else:
                    failed += 1

        pipeline_logger.info(f"Copied {copied} images to final directory" + (f" ({failed} failed)" if failed else ""))
        pipeline_logger.debug("Copy to final complete", extra={'extra_data': {
            'action': 'copy_final',
            'source': str(source_dir),
            'source_type': source_type,
            'copied': copied,
            'failed': failed,
        }})

        run_state['stages_completed'].append('copy_final')
        save_run_state(config.OUTPUT_DIR, run_state)

    # =========================================================================
    # STAGE 5: Detailed Captioning
    # =========================================================================
    if 'stage5' in completed_stages:
        pipeline_logger.info("")
        pipeline_logger.info("=" * 70)
        pipeline_logger.info("STAGE 5: Detailed Captioning (SKIPPED - already complete)")
        pipeline_logger.info("=" * 70)
        log_decision("stage5_skip", "skipped", "Already completed in previous run",
                     {"completed_stages": list(completed_stages)}, pipeline_logger)
    else:
        pipeline_logger.info("")
        pipeline_logger.info("=" * 70)
        pipeline_logger.info("STAGE 5: Detailed Uncensored Captioning")
        pipeline_logger.info("=" * 70)

        try:
            with log_external_call("stage_execution", "stage5_caption", pipeline_logger,
                                   model=config.CAPTION_MODEL) as call:
                results['stage5_caption'] = run_captioning(
                    input_dir=config.final_dir,
                    config=config,
                )
                call.set_result(
                    total_images=results['stage5_caption'].get('total_images', 0),
                    successful_captions=results['stage5_caption'].get('successful_captions', 0),
                )

            run_state['stages_completed'].append('stage5')
            save_run_state(config.OUTPUT_DIR, run_state)
            log_gpu_status(pipeline_logger)

        except Exception as e:
            pipeline_logger.error(f"Stage 5 failed: {e}", exc_info=True)
            results['success'] = False
            log_pipeline_complete(config.RUN_ID, results, time.time() - start_time, success=False, logger=pipeline_logger)
            return results

    # =========================================================================
    # TRAINING PACKAGING
    # =========================================================================
    if 'packaging' not in completed_stages:
        pipeline_logger.info("")
        pipeline_logger.info("=" * 70)
        pipeline_logger.info("Training Packaging")
        pipeline_logger.info("=" * 70)

        # Generate dataset.toml for Kohya/FLUX training
        toml_path = generate_dataset_toml(
            output_dir=config.OUTPUT_DIR,
            image_dir=config.final_dir,
            trigger_word=config.TRIGGER_WORD,
            resolution=512,
        )
        pipeline_logger.debug("Generated dataset.toml", extra={'extra_data': {
            'action': 'generate_toml',
            'path': str(toml_path) if toml_path else None,
            'trigger_word': config.TRIGGER_WORD,
        }})

        # Split into train/val if enough images
        train_dir = config.OUTPUT_DIR / "train"
        val_dir = config.OUTPUT_DIR / "val"
        split_stats = split_train_val(
            source_dir=config.final_dir,
            train_dir=train_dir,
            val_dir=val_dir,
            val_ratio=0.1,
            min_images_for_split=20,
            extensions=config.SUPPORTED_EXTENSIONS,
            seed=config.RANDOM_SEED,
        )
        results['split_stats'] = split_stats

        pipeline_logger.debug("Train/val split complete", extra={'extra_data': {
            'action': 'train_val_split',
            'total_images': split_stats.get('total_images', 0),
            'split_performed': split_stats.get('split_performed', False),
            'train_count': split_stats.get('train_count', 0),
            'val_count': split_stats.get('val_count', 0),
        }})

        run_state['stages_completed'].append('packaging')
        save_run_state(config.OUTPUT_DIR, run_state)

    # =========================================================================
    # SUMMARY
    # =========================================================================
    elapsed = time.time() - start_time
    results['total_time'] = elapsed

    # Mark run as complete
    run_state['completed_at'] = time.strftime('%Y-%m-%dT%H:%M:%S')
    run_state['success'] = True
    save_run_state(config.OUTPUT_DIR, run_state)

    # Build final statistics
    final_stats = {
        'input_images': results['stage1_dedup'].get('total', 0),
        'after_dedup': results['stage1_dedup'].get('kept', 0),
        'after_scoring': results['stage2_scoring'].get('passed', 0),
        'enhanced_outputs': results['stage3_enhance'].get('output_images', 0),
        'captions': results['stage5_caption'].get('successful_captions', 0),
    }
    if results.get('vlm_judge'):
        final_stats['vlm_kept'] = results['vlm_judge'].get('kept', 0)
        final_stats['vlm_rejected'] = results['vlm_judge'].get('rejected', 0)
        final_stats['vlm_review'] = results['vlm_judge'].get('review', 0)

    pipeline_logger.info("")
    pipeline_logger.info("=" * 70)
    pipeline_logger.info("PIPELINE COMPLETE")
    pipeline_logger.info("=" * 70)
    pipeline_logger.info(f"Run ID: {config.RUN_ID}")
    pipeline_logger.info(f"Total time: {str(timedelta(seconds=int(elapsed)))}")
    pipeline_logger.info("")
    pipeline_logger.info("Statistics:")
    pipeline_logger.info(f"  Input images:      {final_stats['input_images']}")
    pipeline_logger.info(f"  After dedup:       {final_stats['after_dedup']}")
    pipeline_logger.info(f"  After scoring:     {final_stats['after_scoring']}")
    pipeline_logger.info(f"  Enhanced outputs:  {final_stats['enhanced_outputs']}")
    if results.get('vlm_judge'):
        pipeline_logger.info(f"  VLM Judge kept:    {final_stats['vlm_kept']}")
        pipeline_logger.info(f"  VLM Judge reject:  {final_stats['vlm_rejected']}")
        pipeline_logger.info(f"  VLM Judge review:  {final_stats['vlm_review']}")
    pipeline_logger.info(f"  Captions:          {final_stats['captions']}")
    pipeline_logger.info("")
    pipeline_logger.info(f"Final dataset: {config.final_dir}")
    pipeline_logger.info(f"Training config: {config.OUTPUT_DIR / 'dataset.toml'}")
    pipeline_logger.info(f"  Images + captions ready for LoRA training")
    pipeline_logger.info("")

    # Log file location for easy access
    from pipeline_logging import get_log_file_path
    log_path = get_log_file_path()
    if log_path:
        pipeline_logger.info(f"Detailed logs: {log_path}")
        pipeline_logger.info(f"Human-readable: {log_path.with_suffix('.log')}")

    # Log pipeline completion
    log_pipeline_complete(config.RUN_ID, final_stats, elapsed, success=True, logger=pipeline_logger)

    return results


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="NeMo LoRA Image Curation Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run with defaults
  python run_pipeline.py

  # Custom paths
  python run_pipeline.py --input ./my_images --output ./my_output

  # Custom trigger word
  python run_pipeline.py --trigger MYTRIGGER

  # Skip stages
  python run_pipeline.py --skip-dedup --skip-scoring
        """
    )

    parser.add_argument('--input', '-i', type=Path, default=Path('input'),
                        help='Input directory (default: input/)')
    parser.add_argument('--output', '-o', type=Path, default=Path('output'),
                        help='Output directory (default: output/)')
    parser.add_argument('--trigger', '-t', type=str, default=None,
                        help='Trigger word for captions (default: from config)')
    parser.add_argument('--caption-model', type=str, default=None,
                        help='Override caption model')
    parser.add_argument('--skip-dedup', action='store_true',
                        help='Skip duplicate removal')
    parser.add_argument('--skip-scoring', action='store_true',
                        help='Skip quality scoring')
    parser.add_argument('--skip-enhance', action='store_true',
                        help='Skip enhancement')
    parser.add_argument('--skip-caption', action='store_true',
                        help='Skip captioning')
    parser.add_argument('--resume', '-r', action='store_true',
                        help='Resume from previous incomplete run')
    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed for reproducibility (default: from config)')

    # VLM Judge options
    parser.add_argument('--enable-vlm-judge', action='store_true',
                        help='Enable VLM Judge for semantic quality scoring')
    parser.add_argument('--vlm-model-id', type=str, default=None,
                        help='VLM model ID (default: Qwen/Qwen2.5-VL-7B-Instruct)')
    parser.add_argument('--vlm-batch-size', type=int, default=None,
                        help='VLM batch size (default: 1)')
    parser.add_argument('--vlm-max-new-tokens', type=int, default=None,
                        help='VLM max new tokens (default: 320)')
    parser.add_argument('--vlm-temperature', type=float, default=None,
                        help='VLM temperature (default: 0.0 for deterministic)')
    parser.add_argument('--vlm-device', type=str, default=None,
                        help='VLM device: auto, cuda, cpu (default: auto)')
    parser.add_argument('--vlm-cache', type=Path, default=None,
                        help='VLM cache directory for idempotent results')
    parser.add_argument('--vlm-min-final-score', type=float, default=None,
                        help='VLM minimum score to keep (0-100, default: 50)')

    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_args()

    # Load config
    from pipeline_config import get_config
    config = get_config()

    # Apply CLI overrides
    config.INPUT_DIR = args.input
    config.OUTPUT_DIR = args.output
    if args.trigger:
        config.TRIGGER_WORD = args.trigger

    if args.caption_model:
        config.CAPTION_MODEL = args.caption_model

    if args.seed is not None:
        config.RANDOM_SEED = args.seed

    # VLM Judge options
    if args.enable_vlm_judge:
        config.VLM_JUDGE_ENABLED = True
    if args.vlm_model_id:
        config.VLM_JUDGE_MODEL = args.vlm_model_id
    if args.vlm_batch_size is not None:
        config.VLM_JUDGE_BATCH_SIZE = args.vlm_batch_size
    if args.vlm_max_new_tokens is not None:
        config.VLM_JUDGE_MAX_TOKENS = args.vlm_max_new_tokens
    if args.vlm_temperature is not None:
        config.VLM_JUDGE_TEMPERATURE = args.vlm_temperature
    if args.vlm_device:
        config.VLM_JUDGE_DEVICE = args.vlm_device
    if args.vlm_cache:
        config.VLM_JUDGE_CACHE_DIR = args.vlm_cache
    if args.vlm_min_final_score is not None:
        config.VLM_JUDGE_MIN_SCORE = args.vlm_min_final_score

    # Validate input (skip if resuming - input may have been processed already)
    if not args.resume and not config.INPUT_DIR.exists():
        logger.error(f"Input directory does not exist: {config.INPUT_DIR}")
        sys.exit(1)

    # Run pipeline
    try:
        results = run_pipeline(config, resume=args.resume)

        if results['success']:
            logger.info("")
            logger.info("Pipeline completed successfully!")
            sys.exit(0)
        else:
            logger.error("Pipeline completed with errors.")
            sys.exit(1)

    except KeyboardInterrupt:
        logger.warning("\nPipeline interrupted by user.")
        sys.exit(130)

    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
