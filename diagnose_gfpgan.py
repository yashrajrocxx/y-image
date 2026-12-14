#!/usr/bin/env python
"""Diagnostic script to test GFPGAN loading."""

import sys
import traceback

print("=" * 60)
print("GFPGAN Diagnostic Test")
print("=" * 60)

# Step 1: Test imports
print("\n1. Testing imports...")
try:
    import torch
    print(f"   ✓ torch: {torch.__version__}")
except Exception as e:
    print(f"   ✗ torch: {e}")
    sys.exit(1)

try:
    import torchvision
    print(f"   ✓ torchvision: {torchvision.__version__}")
except Exception as e:
    print(f"   ✗ torchvision: {e}")
    sys.exit(1)

try:
    from gfpgan import GFPGANer
    print(f"   ✓ GFPGANer imported")
except Exception as e:
    print(f"   ✗ GFPGANer import failed:")
    traceback.print_exc()
    sys.exit(1)

# Step 2: Test GFPGAN initialization
print("\n2. Testing GFPGAN initialization...")
from pathlib import Path
model_path = Path("models/GFPGANv1.4.pth")
print(f"   Model file exists: {model_path.exists()}")

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"   Using device: {device}")

try:
    print(f"   Initializing GFPGANer with arch='clean'...")
    face = GFPGANer(
        model_path=str(model_path),
        upscale=4,
        arch="clean",
        channel_multiplier=2,
        bg_upsampler=None,
        device=device,
    )
    print(f"   ✓ GFPGANer initialized successfully")
except Exception as e:
    print(f"   ✗ GFPGANer initialization failed:")
    traceback.print_exc()
    print(f"\n   This is expected behavior. The app will work without GFPGAN.")
