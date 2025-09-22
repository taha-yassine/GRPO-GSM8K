import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Any, Optional

import hydra
from hydra.core.config_store import ConfigStore
from hydra.utils import get_original_cwd

import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.nn.utils import clip_grad_norm_
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
import logging
from tqdm.contrib.logging import logging_redirect_tqdm

from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.optimization import get_scheduler
from peft import LoraConfig, get_peft_model, PeftModel

from dataset import build_dataset
from reward import exact_format_reward, approx_format_reward, accuracy_strict_reward, accuracy_flexible_reward
from objectives import (
    compute_logprobs,
    compute_loss,
)
from utils import make_input_require_grads

# Optional evaluation utilities
from eval import evaluate


logger = logging.getLogger(__name__)

def set_seed(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class PromptCollator:
    def __call__(self, batch: List[Dict[str, object]]):
        prompts = [example["prompt"] for example in batch]
        answers = [example.get("answer", "") for example in batch]
        return {"prompts": prompts, "answers": answers}


##########################################
# Config
##########################################
@dataclass
class TrainConfig:
    # model_id: str = "microsoft/Phi-tiny-MoE-instruct"
    # model_id: str = "Qwen/Qwen3-4B-Instruct-2507"
    # model_id: str = "google/gemma-3-4b-it"
    model_id: str = "meta-llama/Llama-3.2-1B-Instruct"
    output_dir: str = "${hydra:run.dir}"
    # Optim
    max_steps: int = 1000
    lr: float = 1e-6
    lr_scheduler_type: str = "linear"
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    weight_decay: float = 0.0
    warmup_steps: int = 50
    train_batch_size: int = 4
    # Generation
    num_generations: int = 4 # Size of the group; G in the paper
    # TODO: not satisfied with the typing here
    steps_per_generation: Any = "${hydra:train_batch_size}" # Number of rollouts to accumulate before weight update
    num_iterations: int = 4 # Number of iterations per batch; μ in the paper
    max_char_length: int = 500
    max_prompt_len: int = 1024
    max_new_tokens: int = 512
    temperature: float = 1.0
    top_p: float = 1.0
    min_p: float = 0.1
    # LoRA
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0
    # RL
    eps: float = 0.2
    # Evaluation
    eval_every: Any = "${save_interval}"
    eval_proportion: float = 0.05
    # Misc
    seed: int = 42
    bf16: bool = True
    fp16: bool = False
    # attn_implem: str = "flash_attention_2"
    log_interval: int = 1
    # Checkpointing
    save_interval: int = 50
    resume_from: Optional[str] = None


cs = ConfigStore.instance()
cs.store(name="config", node=TrainConfig)


@hydra.main(version_base="1.3", config_name="config")
def main(cfg: TrainConfig) -> None:
    ##########################################
    # Setup
    ##########################################
    logger.info("Starting RL training run")
    torch.backends.cuda.matmul.allow_tf32 = True
    set_seed(cfg.seed)

    orig_cwd = Path(get_original_cwd())
    output_dir = Path(cfg.output_dir)
    if not output_dir.is_absolute():
        output_dir = (orig_cwd / cfg.output_dir).resolve()
    (output_dir / "tb").mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(str(output_dir / "tb"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device.type == "cuda":
        logger.info("Running on GPU")
    else:
        logger.info("Running on CPU")

    # Determine resume checkpoint directory if requested
    resume_ckpt_dir: Optional[Path] = None
    if getattr(cfg, "resume_from", None):
        resume_arg = str(cfg.resume_from)
        cand_path = Path(resume_arg)
        if not cand_path.is_absolute():
            cand_path = (orig_cwd / cand_path).resolve()
        if cand_path.exists() and cand_path.is_dir():
            resume_ckpt_dir = cand_path
        if resume_ckpt_dir is None:
            logger.warning(f"resume requested but no checkpoint found from '{cfg.resume_from}'")
        else:
            logger.info(f"Resuming from checkpoint: {resume_ckpt_dir}")

    ##########################################
    # Tokenizer / Model / Adapters
    ##########################################
    logger.info("Preparing policy/tokenizer")
    # Determine if the resume directory contains a saved PEFT adapter
    resume_has_adapter = (
        (resume_ckpt_dir is not None) and ((resume_ckpt_dir / "adapter_config.json").exists())
    )

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        cfg.model_id,
        use_fast=True,
        padding_side="left",
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Policy model
    logger.info("Loading policy model")
    policy = AutoModelForCausalLM.from_pretrained(
        cfg.model_id,
        dtype="auto",
        # attn_implementation=cfg.attn_implem, # FA2 causes issues and slows down the training
        trust_remote_code=True,
        device_map=device,
    )
    if hasattr(policy, "gradient_checkpointing_enable"):
        try:
            policy.gradient_checkpointing_enable()
        except Exception:
            pass

    # Attach LoRA if not resuming an existing adapter
    if not resume_has_adapter:
        logger.info("Applying LoRA")
        lora_targets = [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
            "w1", "w2", "w3",
            "router", "gate",
        ]
        peft_config = LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=lora_targets,
        )
        policy = get_peft_model(policy, peft_config)
        logger.debug(f"LoRA parameters: {policy.print_trainable_parameters()}")
    else:
        logger.info("Skipping LoRA init (will load from checkpoint)")

    policy.generation_config.cache_implementation = "static"
    # policy.forward = torch.compile(policy.forward, mode="reduce-overhead", fullgraph=True)

    policy.to(device)

    ##########################################
    # Resume from checkpoint: tokenizer & adapter
    ##########################################
    if resume_ckpt_dir is not None:
        try:
            tokenizer = AutoTokenizer.from_pretrained(str(resume_ckpt_dir), use_fast=True, padding_side="left")
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
        except Exception as e:
            logger.warning(f"failed to load tokenizer from checkpoint, keeping base tokenizer: {e}")
        if resume_has_adapter:
            try:
                policy = PeftModel.from_pretrained(policy, str(resume_ckpt_dir), is_trainable=True)
                try:
                    policy.set_adapter("default")
                except Exception:
                    pass
                policy.to(device)
                logger.info("Loaded LoRA adapter from checkpoint via PEFT")
            except Exception as e:
                logger.warning(f"failed to load LoRA adapter via PEFT: {e}")
        else:
            logger.warning("adapter_config.json not found in checkpoint; skipping adapter load")

    ##########################################
    # Dataset
    ##########################################
    logger.info("Building train dataset")
    train_ds = build_dataset("train", max_length=cfg.max_char_length)
    try:
        split_dict = train_ds.train_test_split(test_size=cfg.eval_proportion, seed=cfg.seed, shuffle=True)
        eval_ds = split_dict["test"]
        train_ds = split_dict["train"]
        logger.info(f"Train/Eval split sizes: train={len(train_ds)} eval={len(eval_ds)}")
    except Exception as e:
        logger.warning(f"Failed to split train dataset for holdout eval: {e}")
    loader = DataLoader(
        train_ds,
        batch_size=cfg.train_batch_size,
        shuffle=True,
        collate_fn=PromptCollator(),
        drop_last=True,
        num_workers=4,
        pin_memory=True,
    )

    ##########################################
    # Optimizer & Scheduler & AMP
    ##########################################
    optimizer = AdamW(policy.parameters(),
        lr=cfg.lr, weight_decay=cfg.weight_decay,
        betas=(cfg.adam_beta1, cfg.adam_beta2),
    )

    total_steps = cfg.max_steps*cfg.num_iterations
    total_warmup_steps = cfg.warmup_steps*cfg.num_iterations
    scheduler = get_scheduler(
        cfg.lr_scheduler_type,
        optimizer,
        num_warmup_steps=total_warmup_steps,
        num_training_steps=total_steps,
    )

    # Enable fp16 only on CUDA devices; bf16 may be used on supported backends
    fp16_enabled = bool(cfg.fp16 and device.type == "cuda")
    scaler = torch.GradScaler(device=device.type, enabled=fp16_enabled)
    amp_dtype = torch.bfloat16 if cfg.bf16 else (torch.float16 if fp16_enabled else torch.float32)

    policy.train()
    global_step = 0
    running = {"loss": 0.0, "reward": 0.0}
    total_num_tokens = 0

    ##########################################
    # Resume from checkpoint: trainer state
    ##########################################
    if resume_ckpt_dir is not None:
        trainer_state_path = resume_ckpt_dir / "trainer_state.pt"
        if trainer_state_path.exists():
            try:
                trainer_state = torch.load(str(trainer_state_path), map_location=device)
                global_step = int(trainer_state.get("global_step", 0))
                total_num_tokens = int(trainer_state.get("total_num_tokens", 0))
                if "optimizer" in trainer_state:
                    optimizer.load_state_dict(trainer_state["optimizer"])
                if "scheduler" in trainer_state:
                    scheduler.load_state_dict(trainer_state["scheduler"])
                if trainer_state.get("scaler") and scaler.is_enabled():
                    scaler.load_state_dict(trainer_state["scaler"])
                # RNG states
                rng = trainer_state.get("rng", {})
                try:
                    py_state = rng.get("python")
                    if py_state is not None:
                        random.setstate(py_state)
                except Exception:
                    pass
                try:
                    torch_state = rng.get("torch")
                    if torch_state is not None:
                        torch.set_rng_state(torch_state)
                except Exception:
                    pass
                try:
                    cuda_states = rng.get("cuda")
                    if cuda_states is not None and torch.cuda.is_available():
                        torch.cuda.set_rng_state_all(cuda_states)
                except Exception:
                    pass
                logger.info(f"Restored trainer state from step {global_step}")
            except Exception as e:
                logger.warning(f"failed to restore trainer state: {e}")
        else:
            logger.warning("trainer_state.pt not found in checkpoint; starting with fresh optimizer state")

    ##########################################
    # Training loop
    ##########################################
    with logging_redirect_tqdm():
        progress = tqdm(total=cfg.max_steps, desc="RL train steps", initial=global_step)
        logger.info(f"Starting training loop: total_steps={cfg.max_steps}, batch_size={cfg.train_batch_size}")

        while global_step < cfg.max_steps:
            for batch in loader:
                prompts: List[List[Dict[str, str]]] = batch["prompts"]
                answers: List[str] = batch["answers"]

                ##########################################
                # Generate completions
                ##########################################
                logger.debug(f"[global_step={global_step+1}/{cfg.max_steps}] Generating B={len(answers)}*G={cfg.num_generations}={len(answers)*cfg.num_generations} completions; max_new={cfg.max_new_tokens}")
                # Disable gradient checkpointing for generation
                policy.gradient_checkpointing_disable()
                policy = make_input_require_grads(policy, requires_grad=False)
                with torch.inference_mode():
                    prompt_texts = [
                        tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, reasoning_effort="low")
                        for messages in prompts
                    ]

                    inputs = tokenizer(
                        prompt_texts,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=cfg.max_prompt_len,
                        return_attention_mask=True,
                    ).to(device)

                    # Logging: Non-pad input tokens in this batch
                    total_num_tokens += int(inputs["attention_mask"].sum().item())

                    # With left padding, generated tokens start after padded input length
                    padded_input_len = inputs["input_ids"].shape[1]

                    with torch.autocast(device_type=device.type, enabled=(fp16_enabled or cfg.bf16), dtype=amp_dtype):
                        sequences = policy.generate(
                            **inputs,
                            max_new_tokens=cfg.max_new_tokens,
                            do_sample=True,
                            temperature=cfg.temperature,
                            top_p=cfg.top_p,
                            min_p=cfg.min_p,
                            num_return_sequences=cfg.num_generations,
                            eos_token_id=tokenizer.eos_token_id,
                            pad_token_id=tokenizer.pad_token_id,
                        )

                    completions = tokenizer.batch_decode(sequences[:, padded_input_len:], skip_special_tokens=True)

                    # Trimmed completion mask (no prompt columns); pad-aware and aligns to token_logprobs
                    completion_mask = (sequences[:, padded_input_len:] != tokenizer.pad_token_id)

                # Logging: Completion lengths and clipping stats
                gen_lens_tokens = completion_mask.sum(dim=1) # [B*G]
                comp_len_mean = gen_lens_tokens.float().mean().item()
                comp_len_min = gen_lens_tokens.min().item()
                comp_len_max = gen_lens_tokens.max().item()
                clipped_ratio = (gen_lens_tokens == cfg.max_new_tokens).float().mean().item()

                ##########################################
                # Rewards
                ##########################################
                logger.debug(f"[global_step={global_step+1}/{cfg.max_steps}] Computing rewards")
                answers_rep: List[str] = []
                for a in answers:
                    answers_rep.extend([a] * cfg.num_generations)

                exact_format_rewards = torch.tensor(exact_format_reward(completions), device=device, dtype=torch.float)
                approx_format_rewards = torch.tensor(approx_format_reward(completions), device=device, dtype=torch.float)
                strict_answer_rewards = torch.tensor(accuracy_strict_reward(completions, answers_rep), device=device, dtype=torch.float)
                flexible_answer_rewards = torch.tensor(accuracy_flexible_reward(completions, answers_rep), device=device, dtype=torch.float)

                rewards = exact_format_rewards + approx_format_rewards + strict_answer_rewards + flexible_answer_rewards
                rewards = rewards.view(len(answers), -1) # [B, G]

                ##########################################
                # Sequence logprobs
                ##########################################
                logger.debug(f"[global_step={global_step+1}/{cfg.max_steps}] Computing sequence logprobs")
                with torch.inference_mode():
                    logprobs, token_entropies = compute_logprobs(
                        policy,
                        tokenizer,
                        sequences,
                        use_amp=(fp16_enabled or cfg.bf16),
                        amp_dtype=amp_dtype,
                        require_grad=False,
                        device=device,
                        prefix_len=padded_input_len,
                    )
                    # Logging: Entropy over completion tokens only
                    valid_tokens_mask = completion_mask[:, :-1]
                    # entropy_mean = (
                    #     token_entropies.masked_select(valid_tokens_mask).mean().item()
                    #     if valid_tokens_mask.any()
                    #     else 0.0
                    # )
                    del valid_tokens_mask, token_entropies

                ##########################################
                # Grouping and losses
                ##########################################
                # Re-enable gradient checkpointing for backprop
                policy.gradient_checkpointing_enable()
                policy = make_input_require_grads(policy, requires_grad=True)

                logger.debug(f"[global_step={global_step+1}/{cfg.max_steps}] Computing loss")
                logprobs_old = logprobs.detach()
                completion_mask = completion_mask.clone()
                clip_stats = None
                for _ in range(cfg.num_iterations):
                    B = len(answers)
                    G = cfg.num_generations
                    logprobs, _ = compute_logprobs(
                        policy,
                        tokenizer,
                        sequences,
                        use_amp=(fp16_enabled or cfg.bf16),
                        amp_dtype=amp_dtype,
                        require_grad=True,
                        device=device,
                        prefix_len=padded_input_len,
                    )

                    loss, clip_stats = compute_loss(
                        logprobs,
                        logprobs_old,
                        rewards,
                        cfg.eps,
                        completion_mask,
                        cfg.max_new_tokens,
                    )

                    # Reward averages for logging
                    with torch.inference_mode():
                        avg_reward = rewards.mean().item()

                    ##########################################
                    # Backprop
                    ##########################################
                    logger.debug(f"[global_step={global_step+1}/{cfg.max_steps}] Backpropagate")
                    if scaler.is_enabled():
                        scaler.scale(loss).backward()
                    else:
                        loss.backward()

                    if scaler.is_enabled():
                        scaler.unscale_(optimizer)
                        clip_grad_norm_(policy.parameters(), max_norm=1.0)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        clip_grad_norm_(policy.parameters(), max_norm=1.0)
                        optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()

                    loss_value = float(loss.detach().item())
                    # Free per-iteration tensors early
                    del loss, logprobs

                global_step += 1
                progress.update(1)


                running["loss"] += loss_value
                running["reward"] += avg_reward

                if global_step % cfg.log_interval == 0:
                    denom = float(cfg.log_interval)
                    avg_loss = running['loss'] / denom
                    avg_reward = running['reward'] / denom
                    current_lr = scheduler.get_last_lr()[0]
                    logger.info(
                        f"global_step={global_step+1}/{cfg.max_steps}, loss={avg_loss:.4f} reward={avg_reward:.3f} lr={current_lr:.6f}"
                    )
                    # TensorBoard logging
                    writer.add_scalar("train/loss", avg_loss, global_step)
                    writer.add_scalar("train/reward", avg_reward, global_step)
                    
                    writer.add_scalar("train/lr", current_lr, global_step)
                    writer.add_scalar("train/num_tokens", total_num_tokens, global_step)
                    # writer.add_scalar("train/entropy", entropy_mean, global_step)
                    writer.add_scalar("train/rewards/match_format_exactly/mean", exact_format_rewards.mean().item(), global_step)
                    writer.add_scalar("train/rewards/match_format_approximately/mean", approx_format_rewards.mean().item(), global_step)
                    writer.add_scalar("train/rewards/check_answer/mean", strict_answer_rewards.mean().item(), global_step)
                    writer.add_scalar("train/rewards/check_numbers/mean", flexible_answer_rewards.mean().item(), global_step)
                    writer.add_scalar("train/rewards/mean", rewards.mean().item(), global_step)
                    writer.add_scalar("train/completions/mean_length", float(comp_len_mean), global_step)
                    writer.add_scalar("train/completions/min_length", float(comp_len_min), global_step)
                    writer.add_scalar("train/completions/max_length", float(comp_len_max), global_step)
                    writer.add_scalar("train/completions/clipped_ratio", float(clipped_ratio), global_step)
                    if clip_stats is not None:
                        writer.add_scalar("train/clip_ratio/low_mean", float(clip_stats["low_mean"]), global_step)
                        writer.add_scalar("train/clip_ratio/low_min", float(clip_stats["low_min"]), global_step)
                        writer.add_scalar("train/clip_ratio/high_mean", float(clip_stats["high_mean"]), global_step)
                        writer.add_scalar("train/clip_ratio/high_max", float(clip_stats["high_max"]), global_step)
                        writer.add_scalar("train/clip_ratio/region_mean", float(clip_stats["region_mean"]), global_step)
                    running = {"loss": 0.0, "reward": 0.0}

                del logprobs_old, sequences, completion_mask
                if device.type == "cuda":
                    torch.cuda.empty_cache()

                ##########################################
                # Checkpointing
                ##########################################
                if global_step % cfg.save_interval == 0:
                    ckpt_dir = output_dir / f"step-{global_step}"
                    ckpt_dir.mkdir(parents=True, exist_ok=True)
                    # Save adapter and tokenizer
                    policy.save_pretrained(str(ckpt_dir))
                    tokenizer.save_pretrained(str(ckpt_dir))
                    # Save trainer state
                    trainer_state = {
                        "global_step": global_step,
                        "total_num_tokens": total_num_tokens,
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "scaler": scaler.state_dict() if scaler.is_enabled() else None,
                        "rng": {
                            "python": random.getstate(),
                            "torch": torch.get_rng_state(),
                            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                        },
                    }
                    torch.save(trainer_state, str(ckpt_dir / "trainer_state.pt"))
                    logger.info(f"Checkpoint saved at {ckpt_dir}")

                ##########################################
                # Evaluation
                ##########################################
                if (cfg.eval_every > 0) and (global_step % cfg.eval_every == 0 or global_step == 1):
                    # Reuse the just-saved checkpoint for evaluation
                    logger.info(f"Running evaluation at step {global_step} with vLLM Python API")
                    ckpt_dir = None if global_step == 1 else output_dir / f"step-{global_step}" # Evaluate with base model at the first step, LoRA otherwise
                    acc_strict, acc_flexible, _, _ = evaluate(
                        checkpoint_dir=ckpt_dir,
                        base_model_id=cfg.model_id,
                        ds=eval_ds,
                        max_prompt_len=cfg.max_prompt_len,
                        max_new_tokens=cfg.max_new_tokens,
                    )
                    writer.add_scalar("eval/gsm8k_acc_strict", float(acc_strict), global_step)
                    writer.add_scalar("eval/gsm8k_acc_flexible", float(acc_flexible), global_step)
                    logger.info(f"eval step={global_step} gsm8k/eval acc_strict={acc_strict*100:.2f}% acc_flexible={acc_flexible*100:.2f}% (vLLM)")

                    if global_step >= cfg.max_steps:
                        break


                if global_step >= cfg.max_steps:
                    break

    ##########################################
    # Finalization
    ##########################################
    logger.info("Training complete. Saving final artifacts")
    final_dir = output_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    writer.close()


if __name__ == "__main__":
    main()
