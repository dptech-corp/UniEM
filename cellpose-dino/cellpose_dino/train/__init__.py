from .checkpoint import load_checkpoint, save_checkpoint
from .dist import cleanup_distributed, is_main_process, setup_distributed, unwrap_model
from .scheduler import build_warmup_cosine_scheduler

__all__ = [
    "build_warmup_cosine_scheduler",
    "setup_distributed",
    "cleanup_distributed",
    "is_main_process",
    "unwrap_model",
    "save_checkpoint",
    "load_checkpoint",
]


def __getattr__(name: str):
    if name == "Trainer":
        from .engine import Trainer

        return Trainer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
