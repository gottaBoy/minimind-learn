"""Benchmark MiniMind prefill, decoding latency and throughput.

The script measures the same causal-LM path used by ``generate`` while keeping
the timing boundaries visible:

* ``prefill_ms``: one forward pass over the prompt;
* ``time_to_first_token_ms``: time until the first generated token is chosen;
* ``decode_ms``: all remaining one-token forward passes;
* ``tokens_per_second``: generated tokens divided by total elapsed seconds.

``use_cache`` uses the model's ``past_key_values`` implementation.  The
uncached mode intentionally recomputes the complete sequence on every step so
that the KV-cache trade-off can be observed on a small teaching model.
"""

import argparse
import json
import time
from pathlib import Path
import sys

import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.evaluate_model import checkpoint_path, load_model
from trainer.train_utils import setup_seed


def _sync(device):
    """Make wall-clock measurements include queued CUDA kernels."""
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _clock(device):
    _sync(device)
    return time.perf_counter()


def _prompt_text(tokenizer, prompt, task):
    if task == "pretrain":
        return tokenizer.bos_token + prompt
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )


def tokenize_prompts(tokenizer, prompts, task, device, max_seq_len=None):
    texts = [_prompt_text(tokenizer, prompt, task) for prompt in prompts]
    kwargs = {
        "return_tensors": "pt",
        "padding": True,
        "truncation": True,
    }
    if max_seq_len is not None:
        kwargs["max_length"] = max_seq_len
    batch = tokenizer(texts, **kwargs)
    return batch["input_ids"].to(device), batch["attention_mask"].to(device), texts


@torch.inference_mode()
def run_generation(model, input_ids, attention_mask, max_new_tokens, use_cache, device):
    """Greedy generation with explicit timing for prefill and decode."""
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be at least 1 for a latency benchmark")

    generated = input_ids
    mask = attention_mask
    past_key_values = None

    # The first model call produces the first token from the prompt.  With a
    # cache, later calls receive one token and the previous key/value tensors.
    prefill_start = _clock(device)
    first = model(
        input_ids=generated,
        attention_mask=mask,
        past_key_values=None,
        use_cache=use_cache,
        logits_to_keep=1,
    )
    prefill_ms = (_clock(device) - prefill_start) * 1000.0
    logits = first.logits[:, -1, :]
    next_token = torch.argmax(logits, dim=-1, keepdim=True)
    generated = torch.cat([generated, next_token], dim=1)
    mask = torch.cat([mask, torch.ones_like(next_token)], dim=1)
    if use_cache:
        past_key_values = first.past_key_values

    decode_ms = 0.0
    decode_steps = max_new_tokens - 1
    for _ in range(decode_steps):
        step_ids = next_token if use_cache else generated
        step_start = _clock(device)
        output = model(
            input_ids=step_ids,
            attention_mask=mask,
            past_key_values=past_key_values if use_cache else None,
            use_cache=use_cache,
            logits_to_keep=1,
        )
        decode_ms += (_clock(device) - step_start) * 1000.0
        next_token = torch.argmax(output.logits[:, -1, :], dim=-1, keepdim=True)
        generated = torch.cat([generated, next_token], dim=1)
        mask = torch.cat([mask, torch.ones_like(next_token)], dim=1)
        if use_cache:
            past_key_values = output.past_key_values

    total_ms = prefill_ms + decode_ms
    generated_tokens = max_new_tokens * input_ids.size(0)
    return {
        "prefill_ms": prefill_ms,
        "time_to_first_token_ms": prefill_ms,
        "decode_ms": decode_ms,
        "total_ms": total_ms,
        "decode_steps": decode_steps,
        "generated_tokens": generated_tokens,
        "tokens_per_second": generated_tokens / max(total_ms / 1000.0, 1e-12),
        "output_ids": generated[:, input_ids.size(1):].detach().cpu(),
    }


def _memory_stats(device):
    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        return {}
    return {
        "peak_memory_allocated_mb": torch.cuda.max_memory_allocated(device) / (1024 ** 2),
        "peak_memory_reserved_mb": torch.cuda.max_memory_reserved(device) / (1024 ** 2),
    }


def benchmark_one(
    model,
    tokenizer,
    prompts,
    task,
    device,
    max_seq_len,
    max_new_tokens,
    use_cache,
    warmup,
    repeats,
):
    input_ids, attention_mask, texts = tokenize_prompts(
        tokenizer, prompts, task, device, max_seq_len=max_seq_len
    )
    prompt_lengths = attention_mask.sum(dim=1).tolist()
    if len(set(prompt_lengths)) > 1:
        raise ValueError(
            "all prompts must have the same token length for a batched benchmark; "
            "use one prompt repeatedly or run separate benchmarks"
        )
    for _ in range(warmup):
        run_generation(
            model,
            input_ids,
            attention_mask,
            max_new_tokens,
            use_cache,
            device,
        )
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    measurements = []
    last_output = None
    for _ in range(repeats):
        measurement = run_generation(
            model,
            input_ids,
            attention_mask,
            max_new_tokens,
            use_cache,
            device,
        )
        last_output = measurement.pop("output_ids")
        measurements.append(measurement)

    keys = (
        "prefill_ms",
        "time_to_first_token_ms",
        "decode_ms",
        "total_ms",
        "tokens_per_second",
    )
    report = {
        "use_cache": use_cache,
        "batch_size": input_ids.size(0),
        "prompt_tokens_per_sample": [
            int(length) for length in prompt_lengths
        ],
        "prompt_tokens_total": int(attention_mask.sum().item()),
        "max_new_tokens": max_new_tokens,
        "warmup": warmup,
        "repeats": repeats,
        "metrics": {
            key: sum(item[key] for item in measurements) / len(measurements)
            for key in keys
        },
        "memory": _memory_stats(device),
        "prompts": prompts,
        "formatted_prompts": texts,
        "responses": [
            tokenizer.decode(row, skip_special_tokens=True)
            for row in last_output
        ],
    }
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save_dir", default="out")
    parser.add_argument("--weight", default="full_sft")
    parser.add_argument("--task", choices=["pretrain", "sft"], default="sft")
    parser.add_argument("--hidden_size", type=int, default=128)
    parser.add_argument("--num_hidden_layers", type=int, default=2)
    parser.add_argument("--use_moe", action="store_true")
    parser.add_argument("--max_seq_len", type=int, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=16)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--prompt", action="append", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--use_cache", dest="use_cache", action="store_true")
    parser.add_argument("--no_cache", dest="use_cache", action="store_false")
    parser.set_defaults(use_cache=True)
    parser.add_argument("--output_json", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.batch_size < 1 or args.max_new_tokens < 1:
        parser.error("batch_size and max_new_tokens must be positive")
    if args.warmup < 0 or args.repeats < 1:
        parser.error("warmup cannot be negative and repeats must be positive")
    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        parser.error(f"CUDA device requested but unavailable: {args.device}")

    torch.set_num_threads(2)
    setup_seed(2026)
    tokenizer = AutoTokenizer.from_pretrained(ROOT / "model")
    path = checkpoint_path(args.save_dir, args.weight, args.hidden_size, args.use_moe)
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint does not exist: {path}")
    model = load_model(
        path,
        hidden_size=args.hidden_size,
        num_hidden_layers=args.num_hidden_layers,
        use_moe=args.use_moe,
        device=args.device,
    )
    prompts = args.prompt or ["What is MiniMind?"]
    if len(prompts) == 1:
        prompts *= args.batch_size
    elif len(prompts) != args.batch_size:
        parser.error("provide exactly batch_size prompts, or provide one prompt to repeat")

    report = {
        "checkpoint": str(path),
        "task": args.task,
        "model": {
            "hidden_size": args.hidden_size,
            "num_hidden_layers": args.num_hidden_layers,
            "use_moe": args.use_moe,
            "device": args.device,
        },
        "benchmark": benchmark_one(
            model=model,
            tokenizer=tokenizer,
            prompts=prompts,
            task=args.task,
            device=args.device,
            max_seq_len=args.max_seq_len,
            max_new_tokens=args.max_new_tokens,
            use_cache=args.use_cache,
            warmup=args.warmup,
            repeats=args.repeats,
        ),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.output_json:
        output = args.output_json if args.output_json.is_absolute() else ROOT / args.output_json
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"saved benchmark report: {output}")
    return report


if __name__ == "__main__":
    main()
