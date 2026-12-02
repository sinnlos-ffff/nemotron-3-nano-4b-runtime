"""Generate text using our PyTorch Nemotron implementation on Metal or CPU."""

import argparse
from pathlib import Path
import sys
import time

import torch
from transformers import AutoTokenizer

from nemotron.checkpoint import download_checkpoint, load_checkpoint
from nemotron.generation import generate_ids


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--checkpoint", default="checkpoints/nano4b", help="Local Hugging Face checkpoint directory")
    parser.add_argument("--download", action="store_true", help="Download the pinned NVIDIA BF16 checkpoint first (about 8 GB)")
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--prefill-chunk-size", type=int, default=32)
    parser.add_argument("--max-prompt-tokens", type=int, default=256)
    parser.add_argument("--raw", action="store_true", help="Use literal completion instead of the checkpoint chat template")
    args = parser.parse_args()
    if args.max_new_tokens < 0 or args.prefill_chunk_size <= 0 or args.max_prompt_tokens <= 0:
        parser.error("Token limits must be positive (max-new-tokens may be zero)")
    checkpoint = Path(args.checkpoint)
    try:
        if args.download:
            download_checkpoint(checkpoint)
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
        if args.raw:
            tokens = tokenizer(args.prompt, return_tensors="pt")["input_ids"]
        else:
            tokens = tokenizer.apply_chat_template(
                [{"role": "user", "content": args.prompt}], tokenize=True,
                add_generation_prompt=True, enable_thinking=False, return_tensors="pt",
            )
        if not 0 < tokens.shape[1] <= args.max_prompt_tokens:
            parser.error(f"Prompt has {tokens.shape[1]} tokens; limit is {args.max_prompt_tokens}")
        print(f"Loading {checkpoint} on {args.device} ({args.dtype})…", file=sys.stderr)
        model = load_checkpoint(checkpoint, device=args.device, dtype=getattr(torch, args.dtype),
                                context_tokens=tokens.shape[1] + args.max_new_tokens)
        tokens = tokens.to(args.device)
        generated = []
        started = time.perf_counter()
        for token in generate_ids(model, tokens, args.max_new_tokens, tokenizer.eos_token_id,
                                  args.prefill_chunk_size):
            generated.append(token)
        print(tokenizer.decode(generated, skip_special_tokens=True))
        elapsed = time.perf_counter() - started
        print(f"{len(generated)} tokens in {elapsed:.2f}s (including prefill)", file=sys.stderr)
        if args.device == "mps":
            print(f"Metal tensors: {torch.mps.current_allocated_memory() / 2**30:.2f} GiB; "
                  f"driver: {torch.mps.driver_allocated_memory() / 2**30:.2f} GiB", file=sys.stderr)
    except (OSError, ValueError, RuntimeError, MemoryError, FloatingPointError) as error:
        parser.exit(1, f"Generation failed: {error}\n")


if __name__ == "__main__":
    main()
