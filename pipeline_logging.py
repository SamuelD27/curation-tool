#!/usr/bin/env python3
"""
Pipeline Logging System
========================

Comprehensive logging infrastructure for the NeMo pipeline.
Provides structured logging with both console and file outputs for debugging.

Features:
- Structured JSON logging for machine parsing
- Human-readable console output
- Separate log files per pipeline run
- Step-by-step processing logs with timing
- Decision point logging (why branches were taken)
- External call logging (model loads, API calls)
- Error context with full stack traces
"""

import json
import logging
import os
import sys
import time
import traceback
from datetime import datetime
from functools import wraps
from pathlib import Path
from typing import Any, Callable, Dict, Optional


# =============================================================================
# STRUCTURED FORMATTER
# =============================================================================

class StructuredFormatter(logging.Formatter):
    """JSON formatter for structured log output."""

    def format(self, record: logging.LogRecord) -> str:
        log_data = {
            'timestamp': datetime.utcnow().isoformat() + 'Z',
            'level': record.levelname,
            'logger': record.name,
            'module': record.module,
            'function': record.funcName,
            'line': record.lineno,
            'message': record.getMessage(),
        }

        # Add extra data if present
        if hasattr(record, 'extra_data') and record.extra_data:
            log_data['data'] = record.extra_data

        # Add exception info if present
        if record.exc_info:
            log_data['exception'] = {
                'type': record.exc_info[0].__name__ if record.exc_info[0] else None,
                'message': str(record.exc_info[1]) if record.exc_info[1] else None,
                'traceback': traceback.format_exception(*record.exc_info) if all(record.exc_info) else None,
            }

        return json.dumps(log_data, default=str)


class HumanFormatter(logging.Formatter):
    """Human-readable formatter for console output."""

    COLORS = {
        'DEBUG': '\033[36m',     # Cyan
        'INFO': '\033[32m',      # Green
        'WARNING': '\033[33m',   # Yellow
        'ERROR': '\033[31m',     # Red
        'CRITICAL': '\033[35m',  # Magenta
        'RESET': '\033[0m',
    }

    def __init__(self, use_colors: bool = True):
        super().__init__()
        self.use_colors = use_colors and sys.stdout.isatty()

    def format(self, record: logging.LogRecord) -> str:
        timestamp = datetime.now().strftime('%H:%M:%S')
        level = record.levelname[:4]

        if self.use_colors:
            color = self.COLORS.get(record.levelname, '')
            reset = self.COLORS['RESET']
            level_str = f"{color}{level}{reset}"
        else:
            level_str = level

        msg = record.getMessage()

        # Add extra data preview for debug
        if hasattr(record, 'extra_data') and record.extra_data and record.levelname == 'DEBUG':
            # Show abbreviated data
            data_preview = _safe_repr(record.extra_data, max_len=80)
            msg = f"{msg} | {data_preview}"

        return f"[{timestamp}] {level_str} {msg}"


# =============================================================================
# LOGGING SETUP
# =============================================================================

_pipeline_logger: Optional[logging.Logger] = None
_log_file_path: Optional[Path] = None


def setup_pipeline_logging(
    output_dir: Path,
    run_id: str,
    console_level: int = logging.INFO,
    file_level: int = logging.DEBUG,
) -> logging.Logger:
    """
    Set up comprehensive logging for a pipeline run.

    Args:
        output_dir: Directory to store log files
        run_id: Unique run ID for this pipeline execution
        console_level: Log level for console output
        file_level: Log level for file output (usually DEBUG)

    Returns:
        Configured logger instance
    """
    global _pipeline_logger, _log_file_path

    # Create logs directory
    logs_dir = output_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    # Log file paths
    _log_file_path = logs_dir / f"pipeline_{run_id}.jsonl"
    human_log_path = logs_dir / f"pipeline_{run_id}.log"

    # Get or create the root pipeline logger
    logger = logging.getLogger("nemo_pipeline")
    logger.setLevel(logging.DEBUG)  # Capture everything

    # Remove existing handlers to avoid duplicates
    logger.handlers.clear()

    # Console handler (human-readable)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(console_level)
    console_handler.setFormatter(HumanFormatter(use_colors=True))
    logger.addHandler(console_handler)

    # JSON file handler (structured, for machine parsing)
    json_handler = logging.FileHandler(_log_file_path, mode='a', encoding='utf-8')
    json_handler.setLevel(file_level)
    json_handler.setFormatter(StructuredFormatter())
    logger.addHandler(json_handler)

    # Human-readable file handler
    human_handler = logging.FileHandler(human_log_path, mode='a', encoding='utf-8')
    human_handler.setLevel(file_level)
    human_handler.setFormatter(HumanFormatter(use_colors=False))
    logger.addHandler(human_handler)

    # Don't propagate to root logger
    logger.propagate = False

    _pipeline_logger = logger

    # Log initialization
    logger.info(f"Pipeline logging initialized", extra={'extra_data': {
        'action': 'logging_init',
        'run_id': run_id,
        'log_file_json': str(_log_file_path),
        'log_file_human': str(human_log_path),
        'console_level': logging.getLevelName(console_level),
        'file_level': logging.getLevelName(file_level),
    }})

    return logger


def get_pipeline_logger() -> logging.Logger:
    """Get the pipeline logger, creating a basic one if not initialized."""
    global _pipeline_logger
    if _pipeline_logger is None:
        # Return a basic logger if not yet initialized
        logger = logging.getLogger("nemo_pipeline")
        if not logger.handlers:
            handler = logging.StreamHandler(sys.stdout)
            handler.setFormatter(HumanFormatter())
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)
        return logger
    return _pipeline_logger


def get_stage_logger(stage_name: str) -> logging.Logger:
    """Get a logger for a specific pipeline stage."""
    return logging.getLogger(f"nemo_pipeline.{stage_name}")


def get_log_file_path() -> Optional[Path]:
    """Get the current JSON log file path."""
    return _log_file_path


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def _safe_repr(obj: Any, max_len: int = 100) -> str:
    """Safely represent object for logging (truncated, no sensitive data)."""
    try:
        if isinstance(obj, dict):
            items = [f"{k}={_safe_repr(v, 30)}" for k, v in list(obj.items())[:5]]
            repr_str = "{" + ", ".join(items) + ("..." if len(obj) > 5 else "") + "}"
        elif isinstance(obj, (list, tuple)):
            items = [_safe_repr(v, 20) for v in obj[:3]]
            repr_str = "[" + ", ".join(items) + ("..." if len(obj) > 3 else "") + "]"
        elif isinstance(obj, Path):
            repr_str = str(obj)
        else:
            repr_str = repr(obj)

        if len(repr_str) > max_len:
            return repr_str[:max_len-3] + '...'
        return repr_str
    except Exception:
        return f"<{type(obj).__name__}>"


# =============================================================================
# DECORATORS
# =============================================================================

def log_function(logger: Optional[logging.Logger] = None):
    """
    Decorator to log function entry, exit, and timing.

    Usage:
        @log_function()
        def my_function(arg1, arg2):
            ...
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            _logger = logger or get_pipeline_logger()
            func_name = f"{func.__module__}.{func.__name__}"

            # Log entry
            _logger.debug(f"ENTER: {func_name}", extra={'extra_data': {
                'action': 'function_entry',
                'function': func_name,
                'args_count': len(args),
                'kwargs_keys': list(kwargs.keys()),
            }})

            start_time = time.perf_counter()
            try:
                result = func(*args, **kwargs)
                elapsed_ms = (time.perf_counter() - start_time) * 1000

                _logger.debug(f"EXIT: {func_name} ({elapsed_ms:.1f}ms)", extra={'extra_data': {
                    'action': 'function_exit',
                    'function': func_name,
                    'elapsed_ms': round(elapsed_ms, 1),
                    'result_type': type(result).__name__,
                }})
                return result

            except Exception as e:
                elapsed_ms = (time.perf_counter() - start_time) * 1000
                _logger.error(f"ERROR: {func_name} failed after {elapsed_ms:.1f}ms", extra={'extra_data': {
                    'action': 'function_error',
                    'function': func_name,
                    'elapsed_ms': round(elapsed_ms, 1),
                    'error_type': type(e).__name__,
                    'error_message': str(e),
                }}, exc_info=True)
                raise

        return wrapper
    return decorator


def log_stage(stage_name: str, stage_num: Optional[int] = None, total_stages: Optional[int] = None):
    """
    Decorator to log pipeline stage execution.

    Usage:
        @log_stage("Duplicate Removal", 1, 5)
        def run_dedup(...):
            ...
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            logger = get_pipeline_logger()

            stage_label = f"Stage {stage_num}/{total_stages}" if stage_num else stage_name

            logger.info(f"{'='*60}")
            logger.info(f"{stage_label}: {stage_name}")
            logger.info(f"{'='*60}")

            logger.debug(f"Stage started: {stage_name}", extra={'extra_data': {
                'action': 'stage_start',
                'stage_name': stage_name,
                'stage_num': stage_num,
                'total_stages': total_stages,
            }})

            start_time = time.perf_counter()
            try:
                result = func(*args, **kwargs)
                elapsed = time.perf_counter() - start_time

                logger.info(f"{stage_name} complete ({elapsed:.1f}s)")
                logger.debug(f"Stage complete: {stage_name}", extra={'extra_data': {
                    'action': 'stage_complete',
                    'stage_name': stage_name,
                    'elapsed_seconds': round(elapsed, 2),
                    'result_type': type(result).__name__,
                    'result_preview': _safe_repr(result) if isinstance(result, dict) else None,
                }})

                return result

            except Exception as e:
                elapsed = time.perf_counter() - start_time
                logger.error(f"{stage_name} FAILED after {elapsed:.1f}s: {e}", extra={'extra_data': {
                    'action': 'stage_error',
                    'stage_name': stage_name,
                    'elapsed_seconds': round(elapsed, 2),
                    'error_type': type(e).__name__,
                    'error_message': str(e),
                }}, exc_info=True)
                raise

        return wrapper
    return decorator


# =============================================================================
# LOGGING HELPERS
# =============================================================================

class StepLogger:
    """
    Context manager for logging multi-step processing.

    Usage:
        with StepLogger("Processing order", total_steps=5) as step:
            step.log(1, "Validating input")
            # do work
            step.complete(1, "Validated 5 fields")

            step.log(2, "Processing items")
            # do work
            step.complete(2, "Processed 10 items", items_count=10)
    """

    def __init__(self, operation: str, total_steps: int, logger: Optional[logging.Logger] = None):
        self.operation = operation
        self.total_steps = total_steps
        self.logger = logger or get_pipeline_logger()
        self.start_time = None
        self.step_times: Dict[int, float] = {}

    def __enter__(self):
        self.start_time = time.perf_counter()
        self.logger.info(f"Starting: {self.operation}")
        self.logger.debug(f"Operation started: {self.operation}", extra={'extra_data': {
            'action': 'operation_start',
            'operation': self.operation,
            'total_steps': self.total_steps,
        }})
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        elapsed = time.perf_counter() - self.start_time
        if exc_type is None:
            self.logger.info(f"Completed: {self.operation} ({elapsed:.1f}s)")
            self.logger.debug(f"Operation complete: {self.operation}", extra={'extra_data': {
                'action': 'operation_complete',
                'operation': self.operation,
                'elapsed_seconds': round(elapsed, 2),
            }})
        else:
            self.logger.error(f"Failed: {self.operation} after {elapsed:.1f}s", extra={'extra_data': {
                'action': 'operation_error',
                'operation': self.operation,
                'elapsed_seconds': round(elapsed, 2),
                'error_type': exc_type.__name__,
                'error_message': str(exc_val),
            }})
        return False  # Don't suppress exceptions

    def log(self, step: int, description: str, **extra):
        """Log start of a step."""
        self.step_times[step] = time.perf_counter()
        self.logger.info(f"  STEP {step}/{self.total_steps}: {description}")
        self.logger.debug(f"Step started", extra={'extra_data': {
            'action': 'step_start',
            'operation': self.operation,
            'step': step,
            'total_steps': self.total_steps,
            'description': description,
            **extra,
        }})

    def complete(self, step: int, message: str, **extra):
        """Log completion of a step."""
        elapsed = time.perf_counter() - self.step_times.get(step, self.start_time)
        self.logger.debug(f"Step complete: {message}", extra={'extra_data': {
            'action': 'step_complete',
            'operation': self.operation,
            'step': step,
            'elapsed_ms': round(elapsed * 1000, 1),
            'message': message,
            **extra,
        }})


def log_decision(
    decision_name: str,
    selected: str,
    reason: str,
    inputs: Dict[str, Any],
    logger: Optional[logging.Logger] = None,
):
    """
    Log a decision point with inputs and reasoning.

    Usage:
        log_decision(
            "shipping_method",
            selected="air_express",
            reason="International + heavy package",
            inputs={"weight_kg": 25, "destination": "UK", "priority": "express"}
        )
    """
    _logger = logger or get_pipeline_logger()
    _logger.debug(f"DECISION: {decision_name} = {selected}", extra={'extra_data': {
        'action': 'decision',
        'decision': decision_name,
        'selected': selected,
        'reason': reason,
        'inputs': inputs,
    }})


def log_external_call(
    call_type: str,
    target: str,
    logger: Optional[logging.Logger] = None,
    **extra,
):
    """
    Log an external call (API, model load, file operation, etc.).

    Returns a context manager for timing.

    Usage:
        with log_external_call("model_load", "Qwen/Qwen2.5-VL-7B") as call:
            model = load_model()
            call.set_result(success=True, vram_gb=16.5)
    """
    return ExternalCallLogger(call_type, target, logger, **extra)


class ExternalCallLogger:
    """Context manager for logging external calls with timing."""

    def __init__(self, call_type: str, target: str, logger: Optional[logging.Logger] = None, **extra):
        self.call_type = call_type
        self.target = target
        self.logger = logger or get_pipeline_logger()
        self.extra = extra
        self.start_time = None
        self.result_data = {}

    def __enter__(self):
        self.start_time = time.perf_counter()
        self.logger.debug(f"CALL: {self.call_type} -> {self.target}", extra={'extra_data': {
            'action': 'external_call_start',
            'call_type': self.call_type,
            'target': self.target,
            **self.extra,
        }})
        return self

    def set_result(self, **data):
        """Set result data to be logged on exit."""
        self.result_data = data

    def __exit__(self, exc_type, exc_val, exc_tb):
        elapsed_ms = (time.perf_counter() - self.start_time) * 1000

        if exc_type is None:
            self.logger.debug(f"CALL COMPLETE: {self.call_type} ({elapsed_ms:.1f}ms)", extra={'extra_data': {
                'action': 'external_call_complete',
                'call_type': self.call_type,
                'target': self.target,
                'elapsed_ms': round(elapsed_ms, 1),
                **self.result_data,
            }})
        else:
            self.logger.error(f"CALL FAILED: {self.call_type} after {elapsed_ms:.1f}ms", extra={'extra_data': {
                'action': 'external_call_error',
                'call_type': self.call_type,
                'target': self.target,
                'elapsed_ms': round(elapsed_ms, 1),
                'error_type': exc_type.__name__,
                'error_message': str(exc_val),
            }})
        return False


def log_image_processing(
    image_path: Path,
    stage: str,
    result: str,
    logger: Optional[logging.Logger] = None,
    **extra,
):
    """Log image processing with consistent format."""
    _logger = logger or get_pipeline_logger()
    _logger.debug(f"IMAGE: {image_path.name} | {stage} | {result}", extra={'extra_data': {
        'action': 'image_processing',
        'image': image_path.name,
        'stage': stage,
        'result': result,
        **extra,
    }})


def log_batch_progress(
    current: int,
    total: int,
    item_name: str = "items",
    logger: Optional[logging.Logger] = None,
    **extra,
):
    """Log batch processing progress."""
    _logger = logger or get_pipeline_logger()
    pct = (current / total * 100) if total > 0 else 0
    _logger.info(f"  Progress: {current}/{total} {item_name} ({pct:.0f}%)")
    _logger.debug(f"Batch progress", extra={'extra_data': {
        'action': 'batch_progress',
        'current': current,
        'total': total,
        'percent': round(pct, 1),
        **extra,
    }})


# =============================================================================
# PIPELINE EVENT LOGGING
# =============================================================================

def log_pipeline_start(
    run_id: str,
    config: Dict[str, Any],
    logger: Optional[logging.Logger] = None,
):
    """Log pipeline start with full configuration."""
    _logger = logger or get_pipeline_logger()
    _logger.info(f"Pipeline started: {run_id}")
    _logger.debug("Pipeline configuration", extra={'extra_data': {
        'action': 'pipeline_start',
        'run_id': run_id,
        'config': config,
    }})


def log_pipeline_complete(
    run_id: str,
    stats: Dict[str, Any],
    elapsed_seconds: float,
    success: bool = True,
    logger: Optional[logging.Logger] = None,
):
    """Log pipeline completion with statistics."""
    _logger = logger or get_pipeline_logger()
    status = "SUCCESS" if success else "FAILED"
    _logger.info(f"Pipeline {status}: {run_id} ({elapsed_seconds:.1f}s)")
    _logger.debug("Pipeline complete", extra={'extra_data': {
        'action': 'pipeline_complete',
        'run_id': run_id,
        'success': success,
        'elapsed_seconds': round(elapsed_seconds, 2),
        'stats': stats,
    }})


def log_gpu_status(
    logger: Optional[logging.Logger] = None,
):
    """Log current GPU memory status."""
    _logger = logger or get_pipeline_logger()

    try:
        import torch
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / 1024**3
            reserved = torch.cuda.memory_reserved() / 1024**3
            total = torch.cuda.get_device_properties(0).total_memory / 1024**3

            _logger.debug(f"GPU Memory: {allocated:.1f}GB allocated, {reserved:.1f}GB reserved, {total:.1f}GB total",
                extra={'extra_data': {
                    'action': 'gpu_status',
                    'allocated_gb': round(allocated, 2),
                    'reserved_gb': round(reserved, 2),
                    'total_gb': round(total, 2),
                    'utilization_pct': round(allocated / total * 100, 1) if total > 0 else 0,
                }})
        else:
            _logger.debug("GPU not available")
    except Exception as e:
        _logger.debug(f"Could not get GPU status: {e}")


# =============================================================================
# EXPORTS
# =============================================================================

__all__ = [
    'setup_pipeline_logging',
    'get_pipeline_logger',
    'get_stage_logger',
    'get_log_file_path',
    'log_function',
    'log_stage',
    'StepLogger',
    'log_decision',
    'log_external_call',
    'log_image_processing',
    'log_batch_progress',
    'log_pipeline_start',
    'log_pipeline_complete',
    'log_gpu_status',
]
