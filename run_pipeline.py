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
"""

import argparse
import shutil
import sys
import time
from datetime import timedelta
from pathlib import Path
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)


def run_pipeline(config) -> dict:
    """
    Run the complete image curation pipeline.

    Returns:
        Dictionary with statistics from all stages
    """
    from stage1_dedup import run_dedup
    from stage2_scoring import run_scoring
    from stage3_enhance import run_enhancement
    from stage5_caption import run_captioning

    start_time = time.time()

    logger.info("=" * 70)
    logger.info("NEMO LORA IMAGE CURATION PIPELINE")
    logger.info("=" * 70)
    logger.info("")
    logger.info("Configuration:")
    logger.info(f"  Input:         {config.INPUT_DIR}")
    logger.info(f"  Output:        {config.OUTPUT_DIR}")
    logger.info(f"  Trigger Word:  {config.TRIGGER_WORD}")
    logger.info(f"  Caption Model: {config.CAPTION_MODEL}")
    logger.info("")

    # Create directories
    config.create_directories()

    results = {
        'stage1_dedup': {},
        'stage2_scoring': {},
        'stage3_enhance': {},
        'stage4_rescoring': {},
        'stage5_caption': {},
        'success': True,
    }

    # =========================================================================
    # STAGE 1: Duplicate Removal
    # =========================================================================
    logger.info("")
    logger.info("=" * 70)
    logger.info("STAGE 1: Duplicate Removal")
    logger.info("=" * 70)

    try:
        results['stage1_dedup'] = run_dedup(
            input_dir=config.INPUT_DIR,
            output_dir=config.stage1_dedup_dir,
            config=config,
        )
    except Exception as e:
        logger.error(f"Stage 1 failed: {e}")
        results['success'] = False
        return results

    # =========================================================================
    # STAGE 2: Initial Quality Scoring
    # =========================================================================
    logger.info("")
    logger.info("=" * 70)
    logger.info("STAGE 2: Initial Quality Scoring")
    logger.info("=" * 70)

    try:
        results['stage2_scoring'] = run_scoring(
            input_dir=config.stage1_dedup_dir,
            output_dir=config.stage2_scored_dir,
            config=config,
            stage_name="Stage 2",
            filter_images=True,
        )
    except Exception as e:
        logger.error(f"Stage 2 failed: {e}")
        results['success'] = False
        return results

    # =========================================================================
    # STAGE 3: Cropping & Enhancement
    # =========================================================================
    logger.info("")
    logger.info("=" * 70)
    logger.info("STAGE 3: Cropping & Enhancement")
    logger.info("=" * 70)

    try:
        results['stage3_enhance'] = run_enhancement(
            input_dir=config.stage2_scored_dir,
            output_dir=config.stage3_enhanced_dir,
            config=config,
        )
    except Exception as e:
        logger.error(f"Stage 3 failed: {e}")
        results['success'] = False
        return results

    # =========================================================================
    # STAGE 4: Post-Enhancement Scoring
    # =========================================================================
    logger.info("")
    logger.info("=" * 70)
    logger.info("STAGE 4: Post-Enhancement Scoring")
    logger.info("=" * 70)

    try:
        results['stage4_rescoring'] = run_scoring(
            input_dir=config.stage3_enhanced_dir,
            output_dir=config.stage4_rescored_dir,
            config=config,
            stage_name="Stage 4",
            filter_images=False,  # Don't filter, just score for comparison
        )
    except Exception as e:
        logger.error(f"Stage 4 failed: {e}")
        # Non-critical, continue

    # =========================================================================
    # Copy to final directory
    # =========================================================================
    logger.info("")
    logger.info("Copying enhanced images to final directory...")

    for f in config.stage3_enhanced_dir.iterdir():
        if f.suffix.lower() in config.SUPPORTED_EXTENSIONS:
            shutil.copy2(f, config.final_dir / f.name)

    # =========================================================================
    # STAGE 5: Detailed Captioning
    # =========================================================================
    logger.info("")
    logger.info("=" * 70)
    logger.info("STAGE 5: Detailed Uncensored Captioning")
    logger.info("=" * 70)

    try:
        results['stage5_caption'] = run_captioning(
            input_dir=config.final_dir,
            config=config,
        )
    except Exception as e:
        logger.error(f"Stage 5 failed: {e}")
        results['success'] = False
        return results

    # =========================================================================
    # SUMMARY
    # =========================================================================
    elapsed = time.time() - start_time
    results['total_time'] = elapsed

    logger.info("")
    logger.info("=" * 70)
    logger.info("PIPELINE COMPLETE")
    logger.info("=" * 70)
    logger.info(f"Total time: {str(timedelta(seconds=int(elapsed)))}")
    logger.info("")
    logger.info("Statistics:")
    logger.info(f"  Input images:      {results['stage1_dedup'].get('total', 0)}")
    logger.info(f"  After dedup:       {results['stage1_dedup'].get('kept', 0)}")
    logger.info(f"  After scoring:     {results['stage2_scoring'].get('passed', 0)}")
    logger.info(f"  Enhanced outputs:  {results['stage3_enhance'].get('output_images', 0)}")
    logger.info(f"  Captions:          {results['stage5_caption'].get('successful_captions', 0)}")
    logger.info("")
    logger.info(f"Final dataset: {config.final_dir}")
    logger.info(f"  Images + captions ready for LoRA training")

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

    # Validate input
    if not config.INPUT_DIR.exists():
        logger.error(f"Input directory does not exist: {config.INPUT_DIR}")
        sys.exit(1)

    # Run pipeline
    try:
        results = run_pipeline(config)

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
