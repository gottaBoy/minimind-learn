"""Evaluate MiniMind checkpoints with masked loss, perplexity and fixed prompts."""

import argparse
import json
import math
from pathlib import Path
import sys

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dataset.lm_dataset import PretrainDataset, SFTDataset
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from trainer.train_utils import project_path, setup_seed, torch_load


DEFAULT_DATA_PATHS = {
    "pretrain": {
        "demo": "dataset/demo_pretrain.jsonl",
        "validation": "dataset/demo_pretrain_valid.jsonl",
    },
    "sft": {
        "demo": "dataset/demo_sft.jsonl",
        "validation": "dataset/demo_sft_valid.jsonl",
    },
}


def checkpoint_path(save_dir, weight, hidden_size, use_moe=False):
    suffix = "_moe" if use_moe else ""
    return Path(project_path(save_dir)) / f"{weight}_{hidden_size}{suffix}.pth"


def load_model(path, hidden_size, num_hidden_layers, use_moe, device):
    config = MiniMindConfig(
        hidden_size=hidden_size,
        num_hidden_layers=num_hidden_layers,
        use_moe=use_moe,
    )
    model = MiniMindForCausalLM(config)
    state_dict = torch_load(path, map_location=device)
    model.load_state_dict(state_dict, strict=True)
    return model.eval().to(device)


def build_dataset(task, data_path, tokenizer, max_seq_len):
    dataset_type = PretrainDataset if task == "pretrain" else SFTDataset
    return dataset_type(data_path, tokenizer, max_length=max_seq_len)


@torch.inference_mode()
def evaluate_loss(model, dataset, batch_size, max_batches, device):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    total_nll = 0.0
    total_tokens = 0
    batches = 0
    for X, Y, loss_mask in loader:
        if max_batches and batches >= max_batches:
            break
        X, Y, loss_mask = (
            tensor.to(device) for tensor in (X, Y, loss_mask)
        )
        logits = model(X).logits
        per_token = F.cross_entropy(
            logits.flatten(0, 1),
            Y.flatten(),
            reduction="none",
        ).view_as(Y)
        total_nll += (per_token * loss_mask).sum().item()
        total_tokens += int(loss_mask.sum().item())
        batches += 1
    if total_tokens == 0:
        raise ValueError("evaluation dataset has no supervised target tokens")
    loss = total_nll / total_tokens
    return {
        "batches": batches,
        "supervised_tokens": total_tokens,
        "masked_loss": loss,
        "perplexity": math.exp(min(loss, 80.0)),
    }


@torch.inference_mode()
def generate_fixed(model, tokenizer, prompts, task, max_new_tokens, device):
    results = []
    for prompt in prompts:
        if task == "pretrain":
            text = tokenizer.bos_token + prompt
        else:
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        inputs = tokenizer(text, return_tensors="pt", truncation=True).to(device)
        generated = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        new_ids = generated[0, inputs["input_ids"].size(1):]
        results.append({
            "prompt": prompt,
            "response": tokenizer.decode(new_ids, skip_special_tokens=True),
            "generated_tokens": int(new_ids.numel()),
        })
    return results


def evaluate_one(args, tokenizer, dataset, weight):
    path = checkpoint_path(args.save_dir, weight, args.hidden_size, args.use_moe)
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint does not exist: {path}")
    model = load_model(
        path,
        hidden_size=args.hidden_size,
        num_hidden_layers=args.num_hidden_layers,
        use_moe=args.use_moe,
        device=args.device,
    )
    metrics = evaluate_loss(
        model,
        dataset,
        batch_size=args.batch_size,
        max_batches=args.max_batches,
        device=args.device,
    )
    metrics.update({
        "weight": weight,
        "checkpoint": str(path),
        "fixed_prompts": generate_fixed(
            model,
            tokenizer,
            args.prompt,
            task=args.task,
            max_new_tokens=args.max_new_tokens,
            device=args.device,
        ),
    })
    return metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save_dir", default="out")
    parser.add_argument("--weight", action="append",
                        help="checkpoint prefix; repeat to compare several")
    parser.add_argument("--task", choices=["pretrain", "sft"], default="sft")
    parser.add_argument(
        "--data_path",
        default=None,
        help="custom evaluation JSONL; overrides --split",
    )
    parser.add_argument(
        "--split",
        choices=["validation", "demo"],
        default="validation",
        help="built-in evaluation set when --data_path is omitted",
    )
    parser.add_argument("--hidden_size", type=int, default=128)
    parser.add_argument("--num_hidden_layers", type=int, default=2)
    parser.add_argument("--use_moe", action="store_true")
    parser.add_argument("--max_seq_len", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--max_batches", type=int, default=0,
                        help="0 evaluates all batches")
    parser.add_argument("--max_new_tokens", type=int, default=16)
    parser.add_argument("--prompt", action="append",
                        default=None,
                        help="fixed prompt; repeat to evaluate several")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output_json", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.max_batches < 0 or args.max_new_tokens < 0:
        parser.error("batch_size must be positive; max_batches/max_new_tokens cannot be negative")

    torch.set_num_threads(2)
    setup_seed(2026)
    tokenizer = AutoTokenizer.from_pretrained(ROOT / "model")
    data_path = args.data_path or DEFAULT_DATA_PATHS[args.task][args.split]
    split = "custom" if args.data_path else args.split
    max_seq_len = args.max_seq_len or (128 if args.task == "sft" else 64)
    dataset = build_dataset(
        args.task,
        project_path(data_path),
        tokenizer,
        max_seq_len,
    )
    args.prompt = args.prompt or ["What is MiniMind?"]
    weights = args.weight or (["full_sft"] if args.task == "sft" else ["pretrain"])
    reports = [
        evaluate_one(args, tokenizer, dataset, weight)
        for weight in weights
    ]
    result = {
        "task": args.task,
        "split": split,
        "data_path": str(project_path(data_path)),
        "examples": len(dataset),
        "max_seq_len": max_seq_len,
        "model": {
            "hidden_size": args.hidden_size,
            "num_hidden_layers": args.num_hidden_layers,
            "use_moe": args.use_moe,
            "device": args.device,
        },
        "reports": reports,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.output_json:
        output = args.output_json if args.output_json.is_absolute() else ROOT / args.output_json
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                          encoding="utf-8")
        print(f"saved evaluation report: {output}")
    return result


if __name__ == "__main__":
    main()
