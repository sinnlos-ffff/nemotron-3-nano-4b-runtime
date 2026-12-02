"""Download pinned weights and tokenizer; never downloads executable model code."""

import argparse

from nemotron.checkpoint import download_checkpoint


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/nano4b")
    args = parser.parse_args()
    print(download_checkpoint(args.checkpoint))
