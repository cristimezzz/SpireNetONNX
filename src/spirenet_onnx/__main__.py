import argparse
import logging
from pathlib import Path

from .pipeline import convert, run


def main():
    parser = argparse.ArgumentParser(description="Convert SpireNet EMA weights to ONNX")
    parser.add_argument("--input", type=Path, help="Local SpireNet .pt checkpoint")
    parser.add_argument("--output", type=Path, help="Destination .onnx file")
    args = parser.parse_args()
    if (args.input is None) != (args.output is None):
        parser.error(
            "provide both --input and --output, or neither for the latest release"
        )
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.input is not None:
        convert(args.input, args.output)
    else:
        run(Path.cwd())


if __name__ == "__main__":
    main()
