#!/usr/bin/env python
"""Quick test to verify model weights are detectable and CUDA is available."""

from ai_engine import _ensure_models_exist, _device

try:
    _ensure_models_exist()
    print("✓ All model files found")
except FileNotFoundError as e:
    print(f"✗ {e}")
    exit(1)

device = _device()
print(f"✓ Device: {device}")
if device == "cuda":
    print("✓ CUDA is available - RTX 4050 will be used for inference")
else:
    print("⚠ CPU only - inference will be slower")
