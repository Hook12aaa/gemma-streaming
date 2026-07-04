"""macOS/arm64 gate: MLX requires Apple Silicon; fail with one clear line."""
import platform
import sys


def require_apple_silicon() -> None:
    if sys.platform != "darwin" or platform.machine() != "arm64":
        raise SystemExit(
            "gemma-streaming requires macOS on Apple Silicon (MLX backend).")
