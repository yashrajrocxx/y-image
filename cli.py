#!/home/dexy/.envs/pyweb/.venv/bin/python
"""
Y-Image CLI - Command-line interface for image upscaling and face restoration.

Note: This script uses the specific venv '/home/dexy/.envs/pyweb/.venv/bin/python' Python interpreter path.
It can be executed directly: ./cli.py input.jpg output.jpg

Usage:
    python cli.py <input_image> <output_image> [--mode MODE] [--device DEVICE]

Example:
    python cli.py input.jpg output.jpg --mode portrait
    python cli.py anime.png anime_upscaled.png --mode anime
    python cli.py photo.jpg photo_upscaled.jpg
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ai_engine import ProjectMode, UpscaleMode, is_supported_image, process_image


def main() -> int:
    """Parse CLI arguments and process image."""
    parser = argparse.ArgumentParser(
        prog="y-image",
        description="CUDA-accelerated image upscaling and face restoration.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Upscale a portrait image with face restoration (4x)
  python cli.py photo.jpg photo_4x.jpg --mode portrait

  # Upscale an anime image (4x)
  python cli.py anime.png anime_4x.png --mode anime

  # General upscaling (4x)
  python cli.py image.jpg image_4x.jpg

Modes:
  general    General upscaling (default)
  portrait   Upscaling + GFPGAN face restoration
  anime      Anime-specialized upscaling

All images upscaled at 4x (default and only option)
        """,
    )

    parser.add_argument(
        "input",
        type=str,
        help="Path to input image file (PNG, JPG, JPEG, WebP, BMP, TIF, TIFF)",
    )
    parser.add_argument(
        "output",
        type=str,
        help="Path to output image file",
    )
    parser.add_argument(
        "-m",
        "--mode",
        type=str,
        choices=["general", "portrait", "anime"],
        default="general",
        help="Processing mode (default: general)",
    )
    parser.add_argument(
        "-d",
        "--device",
        type=str,
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="Device to use for inference (default: auto-detect)",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable verbose output",
    )

    args = parser.parse_args()

    # Validate input file
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input file not found: {args.input}", file=sys.stderr)
        return 1

    if not input_path.is_file():
        print(f"Error: Input path is not a file: {args.input}", file=sys.stderr)
        return 1

    if not is_supported_image(input_path.name):
        print(
            f"Error: Unsupported image format: {input_path.suffix}\n"
            f"Supported formats: .png, .jpg, .jpeg, .webp, .bmp, .tif, .tiff",
            file=sys.stderr,
        )
        return 1

    # Validate output path
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if args.verbose:
        print(
            f"Processing image with Y-Image CLI\n"
            f"  Input:  {input_path.resolve()}\n"
            f"  Output: {output_path.resolve()}\n"
            f"  Mode:   {args.mode}\n"
            f"  Scale:  4x (fixed)\n"
            f"  Device: {args.device}"
        )

    try:
        if args.verbose:
            print("\n[1/2] Loading models...")

        result_path = process_image(
            input_path,
            output_path,
            mode=args.mode,  # type: ignore
            scale=4,  # Fixed to 4x
        )

        if args.verbose:
            print(f"[2/2] Processing complete\n")
            print(f"✓ Image successfully processed")
            print(f"✓ Output saved to: {result_path.resolve()}")
        else:
            print(f"✓ {result_path.resolve()}")

        return 0

    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        print(
            "Error: Model files not found. Place these files in the models/ directory:",
            file=sys.stderr,
        )
        print(
            "  - RealESRGAN_x4plus.pth\n"
            "  - RealESRGAN_x4plus_anime_6B.pth\n"
            "  - GFPGANv1.4.pth",
            file=sys.stderr,
        )
        return 1

    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    except IOError as e:
        print(f"Error: Failed to write output image: {e}", file=sys.stderr)
        return 1

    except Exception as e:
        print(f"Error: Unexpected error during processing: {e}", file=sys.stderr)
        if args.verbose:
            import traceback

            traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
