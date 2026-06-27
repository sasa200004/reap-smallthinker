from __future__ import annotations

import argparse
import gc
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from reap.model_util import ensure_transformers_remote_code_compat


CHECKPOINTS = [
    (
        "smallthinker-original",
        Path("artifacts/models/SmallThinker-4BA0_6B-Instruct"),
    ),
    (
        "smallthinker-pruned-0.125",
        Path(
            "artifacts/SmallThinker-4BA0.6B-Instruct/evol-codealpaca-v1/"
            "pruned_models/layerwise_reap-renorm_true-seed_42-0.12"
        ),
    ),
    (
        "smallthinker-pruned-0.20-effective-0.1875",
        Path(
            "artifacts/SmallThinker-4BA0.6B-Instruct/evol-codealpaca-v1/"
            "pruned_models/layerwise_reap-renorm_true-seed_42-0.19"
        ),
    ),
    (
        "smallthinker-pruned-0.25",
        Path(
            "artifacts/SmallThinker-4BA0.6B-Instruct/evol-codealpaca-v1/"
            "pruned_models/layerwise_reap-renorm_true-seed_42-0.25"
        ),
    ),
]

PROMPTS = [
    {
        "id": "ja_pruning_two_sentences",
        "language": "ja",
        "prompt": "日本語だけで、モデル剪定の利点を2文で簡潔に説明してください。",
        "max_new_tokens": 72,
    },
    {
        "id": "en_pruning_two_sentences",
        "language": "en",
        "prompt": (
            "Answer only in English. Explain two benefits of model pruning "
            "in exactly two concise sentences."
        ),
        "max_new_tokens": 72,
    },
    {
        "id": "zh_pruning_two_sentences",
        "language": "zh",
        "prompt": "请只用中文，用两句话简要说明模型剪枝的两个优点。",
        "max_new_tokens": 72,
    },
]


def build_prompt(tokenizer: Any, prompt: str) -> str:
    messages = [{"role": "user", "content": prompt}]
    if not getattr(tokenizer, "chat_template", None):
        return prompt

    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def first_model_device(model: torch.nn.Module) -> torch.device:
    return next(model.parameters()).device


def count_chars(text: str, pattern: str) -> int:
    return len(re.findall(pattern, text))


def language_metrics(text: str, language: str) -> dict[str, Any]:
    total = max(len(text), 1)
    cjk = count_chars(text, r"[\u4e00-\u9fff]")
    kana = count_chars(text, r"[\u3040-\u30ff]")
    latin = count_chars(text, r"[A-Za-z]")

    if language == "ja":
        language_ok = kana > 0 and (cjk + kana) / total >= 0.20
    elif language == "zh":
        language_ok = cjk / total >= 0.20 and kana == 0
    elif language == "en":
        language_ok = latin / total >= 0.45 and (cjk + kana) / total < 0.05
    else:
        language_ok = False

    sentence_count = len(
        [part for part in re.split(r"[。！？!?]+|(?<=[.])\s+", text) if part.strip()]
    )
    return {
        "language_ok": language_ok,
        "sentence_count": sentence_count,
        "chars": len(text),
        "cjk_chars": cjk,
        "kana_chars": kana,
        "latin_chars": latin,
    }


def summarize_checkpoint_config(checkpoint: Path) -> dict[str, Any]:
    config_path = checkpoint / "config.json"
    if not config_path.exists():
        return {}
    config = json.loads(config_path.read_text(encoding="utf-8"))
    return {
        "architecture": (config.get("architectures") or [None])[0],
        "moe_num_primary_experts": config.get("moe_num_primary_experts"),
        "moe_num_active_primary_experts": config.get("moe_num_active_primary_experts"),
    }


def load_model(checkpoint: Path, device_mode: str):
    tokenizer = AutoTokenizer.from_pretrained(
        str(checkpoint),
        local_files_only=True,
        trust_remote_code=True,
    )

    model_kwargs: dict[str, Any] = {
        "local_files_only": True,
        "trust_remote_code": True,
        "torch_dtype": "auto",
        "low_cpu_mem_usage": True,
    }
    if device_mode == "auto":
        model_kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(str(checkpoint), **model_kwargs)
    model.eval()
    return tokenizer, model


def run_eval(device_mode: str) -> list[dict[str, Any]]:
    ensure_transformers_remote_code_compat()
    results: list[dict[str, Any]] = []

    for label, checkpoint in CHECKPOINTS:
        checkpoint = checkpoint.resolve()
        model_result: dict[str, Any] = {
            "label": label,
            "checkpoint": str(checkpoint),
            "config": summarize_checkpoint_config(checkpoint),
            "prompts": [],
        }

        if not checkpoint.exists():
            model_result["skipped"] = "missing checkpoint"
            results.append(model_result)
            continue

        start_load = time.perf_counter()
        tokenizer, model = load_model(checkpoint, device_mode)
        model_result["load_seconds"] = round(time.perf_counter() - start_load, 3)

        for prompt_info in PROMPTS:
            rendered_prompt = build_prompt(tokenizer, prompt_info["prompt"])
            inputs = tokenizer(rendered_prompt, return_tensors="pt")
            device = first_model_device(model)
            inputs = {key: value.to(device) for key, value in inputs.items()}

            start_generate = time.perf_counter()
            with torch.inference_mode():
                output = model.generate(
                    **inputs,
                    max_new_tokens=prompt_info["max_new_tokens"],
                    do_sample=False,
                    repetition_penalty=1.05,
                    pad_token_id=tokenizer.eos_token_id,
                )
            generate_seconds = time.perf_counter() - start_generate

            output_ids = output[0][inputs["input_ids"].shape[-1] :]
            generated = tokenizer.decode(
                output_ids,
                skip_special_tokens=True,
            ).strip()
            model_result["prompts"].append(
                {
                    **prompt_info,
                    "output": generated,
                    "generated_tokens": int(output_ids.shape[-1]),
                    "generate_seconds": round(generate_seconds, 3),
                    "metrics": language_metrics(generated, prompt_info["language"]),
                }
            )

        results.append(model_result)

        del model
        del tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return results


def write_markdown(results: list[dict[str, Any]], output_path: Path) -> None:
    lines = ["# SmallThinker multilingual generation evaluation", ""]
    lines.append("| Model | Experts | ja | en | zh | Avg seconds |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for result in results:
        prompts = result.get("prompts", [])
        by_lang = {p["language"]: p for p in prompts}
        avg_seconds = (
            sum(p["generate_seconds"] for p in prompts) / len(prompts)
            if prompts
            else 0.0
        )
        lines.append(
            "| {label} | {experts} | {ja} | {en} | {zh} | {avg:.3f} |".format(
                label=result["label"],
                experts=result.get("config", {}).get("moe_num_primary_experts", ""),
                ja="OK" if by_lang.get("ja", {}).get("metrics", {}).get("language_ok") else "NG",
                en="OK" if by_lang.get("en", {}).get("metrics", {}).get("language_ok") else "NG",
                zh="OK" if by_lang.get("zh", {}).get("metrics", {}).get("language_ok") else "NG",
                avg=avg_seconds,
            )
        )
    lines.append("")

    for result in results:
        lines.append(f"## {result['label']}")
        lines.append("")
        for prompt in result.get("prompts", []):
            metrics = prompt["metrics"]
            lines.append(
                "- `{language}`: language_ok={language_ok}, "
                "sentences={sentence_count}, seconds={seconds}, tokens={tokens}".format(
                    language=prompt["language"],
                    language_ok=metrics["language_ok"],
                    sentence_count=metrics["sentence_count"],
                    seconds=prompt["generate_seconds"],
                    tokens=prompt["generated_tokens"],
                )
            )
            lines.append("")
            lines.append("```text")
            lines.append(prompt["output"])
            lines.append("```")
            lines.append("")

    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--device-mode",
        choices=["auto", "cpu"],
        default="auto",
        help="Use accelerate device_map=auto, or CPU-only loading.",
    )
    parser.add_argument(
        "--output-json",
        default="subarticles/smallthinker-reap-pruning/eval_multilingual_results.json",
    )
    parser.add_argument(
        "--output-md",
        default="subarticles/smallthinker-reap-pruning/eval_multilingual_results.md",
    )
    args = parser.parse_args()

    results = run_eval(args.device_mode)

    output_json = Path(args.output_json)
    output_md = Path(args.output_md)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_markdown(results, output_md)

    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
