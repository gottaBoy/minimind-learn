"""Probe local prerequisites for GGUF, vLLM and TensorRT-LLM experiments.

This is an environment check, not an installation script. It deliberately
does not download model weights or start a server.
"""

import argparse
import importlib.util
import json
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def command_path(name):
    path = shutil.which(name)
    return {"available": path is not None, "path": path}


def package_available(name):
    return importlib.util.find_spec(name) is not None


def inspect_model_dirs(model_dirs):
    reports = []
    for raw_path in model_dirs:
        path = Path(raw_path).expanduser().resolve()
        reports.append({
            "path": str(path),
            "exists": path.exists(),
            "gguf_files": sorted(
                item.name for item in path.glob("*.gguf")
            ) if path.is_dir() else [],
            "transformers_markers": sorted(
                item.name for item in path.glob(
                    "config.json"
                )
            ) if path.is_dir() else [],
        })
    return reports


def cuda_report():
    try:
        import torch
    except ImportError:
        return {"torch_available": False, "cuda_available": False}
    report = {
        "torch_available": True,
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": torch.version.cuda,
        "device_count": torch.cuda.device_count(),
        "devices": [],
    }
    for index in range(torch.cuda.device_count()):
        report["devices"].append({
            "index": index,
            "name": torch.cuda.get_device_name(index),
            "capability": list(torch.cuda.get_device_capability(index)),
        })
    return report


def build_report(model_dirs):
    commands = {
        name: command_path(name)
        for name in ("llama-server", "llama-cli", "vllm", "trtllm-serve", "docker")
    }
    packages = {
        name: package_available(name)
        for name in ("vllm", "tensorrt", "tensorrt_llm")
    }
    models = inspect_model_dirs(model_dirs)
    cuda = cuda_report()
    has_gguf = any(item["gguf_files"] for item in models)
    has_transformers = any(item["transformers_markers"] for item in models)
    return {
        "repository": str(ROOT),
        "commands": commands,
        "python_packages": packages,
        "cuda": cuda,
        "model_dirs": models,
        "readiness": {
            "gguf_local": commands["llama-server"]["available"] and has_gguf,
            "vllm_single_gpu": (
                commands["vllm"]["available"]
                and packages["vllm"]
                and has_transformers
            ),
            "tensorrt_llm": (
                commands["trtllm-serve"]["available"]
                and packages["tensorrt_llm"]
                and bool(cuda["cuda_available"])
            ),
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model_dir",
        action="append",
        default=[],
        help="directory to inspect for *.gguf or config.json; repeatable",
    )
    parser.add_argument("--output_json", type=Path, default=None)
    args = parser.parse_args(argv)
    report = build_report(args.model_dir)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.output_json:
        output = args.output_json if args.output_json.is_absolute() else ROOT / args.output_json
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"saved deployment environment report: {output}")
    return report


if __name__ == "__main__":
    main()
