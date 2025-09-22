import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Any

import hydra
from hydra.core.config_store import ConfigStore
from hydra.utils import get_original_cwd

from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest


def _compute_correct_bools(comps: List[str], answers: List[str]) -> tuple[List[bool], List[bool]]:
    from reward import accuracy_strict_reward, accuracy_flexible_reward
    r_answer = list(accuracy_strict_reward(comps, answers))
    r_numbers = list(accuracy_flexible_reward(comps, answers))
    strict = [(ra >= 3.0) for ra in r_answer]       # strict = answers full credit
    flexible = [(rn >= 1.5) for rn in r_numbers]
    return strict, flexible


def print_report(result: dict, base_model: Optional[str] = None) -> None:
    ckpt = result.get("checkpoint")
    split = result.get("split")
    acc_strict = float(result.get("accuracy_strict", 0.0) or 0.0)
    acc_flexible = float(result.get("accuracy_flexible", 0.0) or 0.0)
    successes: List[dict] = list(result.get("success_samples") or [])
    failures: List[dict] = list(result.get("failure_samples") or [])

    print("\n=== Evaluation Report ===")
    if base_model:
        print(f"Model: {base_model}")
    print(f"Checkpoint: {ckpt}")
    print(f"Split: {split}")
    print(f"Accuracy (strict): {acc_strict:.3f}")
    print(f"Accuracy (flexible): {acc_flexible:.3f}")

    def _print_samples(title: str, items: List[dict]):
        print(f"\n=== {title} ===")
        for idx, item in enumerate(items, 1):
            print(f"[{idx}] Q: {item.get('question','')}")
            print(f"    Target: {item.get('target','')}")
            print(f"    Pred: {item.get('completion','').strip()}")

    if successes:
        _print_samples("Successful samples", successes)
    if failures:
        _print_samples("Unsuccessful samples", failures) # Includes correct answers with incorrect formatting


def _extract_question(messages: List[dict]) -> str:
    for msg in reversed(messages):
        try:
            if msg.get("role") == "user":
                return str(msg.get("content", ""))
        except Exception:
            continue
    return ""


def evaluate(
    *,
    checkpoint_dir: Optional[Path],
    base_model_id: str,
    ds: Optional[Any] = None,
    split: str = "test",
    max_prompt_len: int = 1024,
    max_new_tokens: int = 256,
    max_char_length: Optional[int] = None,
    samples_per_category: int = 5,
) -> tuple[float, float, List[dict], List[dict]]:
    llm = LLM(
        model=base_model_id,
        enable_lora=checkpoint_dir is not None,
        max_model_len=max_prompt_len + max_new_tokens,
        gpu_memory_utilization=0.6, # Required to co-locate training and eval models on my GPU
    )

    lora_req = None
    if checkpoint_dir is not None:
        lora_req = LoRARequest(lora_name="adapter", lora_int_id=1, lora_path=str(checkpoint_dir))

    # Build dataset if not provided
    if ds is None:
        from dataset import build_dataset
        ds = build_dataset(split=split, max_length=max_char_length)

    completions: List[str] = []
    sampling_params = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)

    messages = ds["prompt"]
    targets = ds["answer"]
    if lora_req is not None:
        outputs = llm.chat(messages, sampling_params, lora_request=lora_req)
    else:
        outputs = llm.chat(messages, sampling_params)

    # Collect texts and references in order
    for output in outputs:
        text = output.outputs[0].text if (output and getattr(output, "outputs", None)) else ""
        completions.append(text)
    # Compute correctness booleans and accuracies
    strict_bools, flexible_bools = _compute_correct_bools(completions, targets)
    denom = float(len(targets) if len(targets) > 0 else 1)
    acc_strict = float(sum(1 for b in strict_bools if b)) / denom
    acc_flexible = float(sum(1 for b in flexible_bools if b)) / denom

    success_indices = [i for i, ok in enumerate(strict_bools) if ok][:samples_per_category]
    fail_indices = [i for i, ok in enumerate(strict_bools) if not ok][:samples_per_category]

    # Build sample dicts
    successes: List[dict] = []
    failures: List[dict] = []
    for i in success_indices:
        successes.append({
            "question": _extract_question(messages[i]) if isinstance(messages[i], list) else str(messages[i]),
            "target": targets[i],
            "completion": completions[i],
        })
    for i in fail_indices:
        failures.append({
            "question": _extract_question(messages[i]) if isinstance(messages[i], list) else str(messages[i]),
            "target": targets[i],
            "completion": completions[i],
        })
    try:
        del llm
    except Exception:
        pass
    return acc_strict, acc_flexible, successes, failures


@dataclass
class EvalConfig:
    checkpoint: Optional[str] = None
    base_model: str = "meta-llama/Llama-3.2-1B-Instruct"
    split: str = "test"
    max_prompt_len: int = 1024
    max_new_tokens: int = 512
    results_json: Optional[str] = None
    # Optional dataset controls
    max_char_length: Optional[int] = None


cs = ConfigStore.instance()
cs.store(name="config", node=EvalConfig)


@hydra.main(version_base="1.3", config_name="config")
def main(cfg: EvalConfig) -> None:
    # Resolve paths relative to the original working directory (since Hydra changes CWD)
    orig_cwd = Path(get_original_cwd())
    ckpt_dir_opt: Optional[Path] = None
    if cfg.checkpoint and cfg.checkpoint.strip() != "":
        cand = Path(cfg.checkpoint)
        if not cand.is_absolute():
            cand = (orig_cwd / cand).resolve()
        ckpt_dir_opt = cand

    # Build dataset
    from dataset import build_dataset
    ds = build_dataset(split=cfg.split, max_length=cfg.max_char_length)

    acc_strict, acc_flexible, successes, failures = evaluate(
        checkpoint_dir=ckpt_dir_opt,
        base_model_id=cfg.base_model,
        ds=ds,
        split=cfg.split,
        max_prompt_len=cfg.max_prompt_len,
        max_new_tokens=cfg.max_new_tokens,
        max_char_length=cfg.max_char_length,
    )
    result = {
        "checkpoint": (str(ckpt_dir_opt) if ckpt_dir_opt is not None else None),
        "split": cfg.split,
        "accuracy_strict": acc_strict,
        "accuracy_flexible": acc_flexible,
        "success_samples": successes,
        "failure_samples": failures,
    }
    print_report(result, base_model=cfg.base_model)
    if cfg.results_json:
        out_path = Path(cfg.results_json)
        if not out_path.is_absolute():
            out_path = (orig_cwd / out_path).resolve()
        out_path.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()


