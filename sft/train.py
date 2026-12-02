"""Supervised fine-tuning for Sage-Interaction."""

import argparse
import json
import math
import os
import random
import shutil
import tempfile
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
from data import MixedBatchSampler, TrainingCollator, TrainingData
from model import (
    _ensure_delegate_special_token,
    _resize_and_initialize_delegate_embedding,
    _stream_focal_special_token_ids,
    _wrap_model_fsdp,
    wrap_frozen_encoder_no_grad,
)
from objectives import _stream_focal_loss, _three_action_aux_loss, _weighted_ce_loss
from torch.distributed.fsdp import FullStateDictConfig, StateDictType
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.utils.data import DataLoader
from tts import (
    enable_tts_training,
    install_voice_forward,
    load_tts_weights,
    suppress_empty_voice_step,
)


def to_device(value, device):
    if torch.is_tensor(value):
        return value.to(device, non_blocking=True)
    if isinstance(value, dict):
        return {key: to_device(item, device) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(to_device(item, device) for item in value)
    return value


def load_model(path, recipe, device):
    from transformers import AutoModel, AutoProcessor, AutoTokenizer

    local = {"trust_remote_code": True, "local_files_only": True}
    tokenizer = AutoTokenizer.from_pretrained(path, **local)
    delegate, added = _ensure_delegate_special_token(tokenizer)
    processor = AutoProcessor.from_pretrained(path, **local)
    processor.tokenizer = tokenizer
    actions = _stream_focal_special_token_ids(tokenizer)
    model = AutoModel.from_pretrained(
        path,
        **local,
        torch_dtype=torch.bfloat16,
        init_vision=True,
        init_audio=True,
        init_tts=True,
        attn_implementation=recipe["attention_implementation"],
    )
    _resize_and_initialize_delegate_embedding(
        model,
        tokenizer,
        delegate_token_id=delegate,
        speak_token_id=actions[1],
        reference_token_id=tokenizer.convert_tokens_to_ids("<|chunk_eos|>"),
        orthogonal_scale=recipe["delegate_input_orthogonal_scale"],
        initialize_delegate_token=added,
    )
    load_tts_weights(model, path, path)
    model.requires_grad_(False)
    model.llm.requires_grad_(True)
    model.resampler.requires_grad_(True)
    model.llm.gradient_checkpointing_enable()
    model.llm.config.use_cache = False
    enable_tts_training(model, gradient_checkpointing=True)
    install_voice_forward(model)
    wrap_frozen_encoder_no_grad(model.vpm, "vision encoder")
    wrap_frozen_encoder_no_grad(model.apm, "audio encoder")
    return _wrap_model_fsdp(model.to(device), device), processor, actions


def checkpoint(model, processor, source, output, step):
    config = FullStateDictConfig(offload_to_cpu=next(model.parameters()).is_cuda, rank0_only=True)
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, config):
        weights = model.state_dict()
    if dist.get_rank() == 0:
        output.mkdir(parents=True, exist_ok=True)
        target = output / f"ckpt-{step}"
        if target.exists():
            raise FileExistsError(target)
        with tempfile.TemporaryDirectory(dir=output, prefix=".saving-") as directory:
            dest = Path(directory) / "model"
            model.module.save_pretrained(dest, state_dict=weights)
            processor.save_pretrained(dest)
            processor.tokenizer.save_pretrained(dest)
            for name in ("modeling_minicpmo.py", "utils.py"):
                shutil.copyfile(source / name, dest / name)
            shutil.copytree(source / "assets" / "token2wav", dest / "assets" / "token2wav")
            dest.rename(target)
    dist.barrier()


def train(args, device):
    recipe = json.loads(args.config.read_text())
    for key in ("batch_size", "grad_accum_steps", "epochs", "max_length"):
        if type(recipe[key]) is not int or recipe[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    interval = recipe["save_every_steps"]
    if type(interval) is not int or interval < 0:
        raise ValueError(
            "save_every_steps must be a nonnegative integer (0 saves only at completion)"
        )
    if not (args.model / "assets" / "token2wav").is_dir():
        raise FileNotFoundError("The model directory must include assets/token2wav")
    rank, world = dist.get_rank(), dist.get_world_size()
    random.seed(recipe["seed"] + rank)
    torch.manual_seed(recipe["seed"] + rank)
    dataset = TrainingData(args.data)
    accum = recipe["grad_accum_steps"]
    sampler = MixedBatchSampler(dataset, recipe["batch_size"], accum, recipe["seed"], rank, world)
    model, processor, actions = load_model(args.model, recipe, device)
    prompt = (args.config.parent / recipe["system_prompt_file"]).read_text().strip()
    collate = TrainingCollator(processor, recipe, prompt, dataset, rank)
    loader = DataLoader(
        dataset, batch_sampler=sampler, collate_fn=collate, num_workers=args.workers
    )
    model.train()
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=recipe["learning_rate"],
        weight_decay=recipe["weight_decay"],
    )
    steps = len(sampler) // accum * recipe["epochs"]
    warmup = math.ceil(steps * recipe["warmup_ratio"])
    step = 0
    tokens = torch.zeros((), device=device, dtype=torch.float64)
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(1, recipe["epochs"] + 1):
        sampler.epoch = epoch
        for microstep, (route, batch) in enumerate(loader, 1):
            batch = to_device(batch, device)
            labels = batch.pop("labels")
            weights = batch.pop("loss_weights")
            batch.pop("delegate_payload_mask", None)
            update = microstep % accum == 0
            with nullcontext() if update else model.no_sync():
                outputs = model(data=batch, use_cache=False)
                if route == "voice":
                    loss = _weighted_ce_loss(outputs.logits, labels, weights)
                    loss = loss + recipe["action_aux_weight"] * _three_action_aux_loss(
                        outputs.logits,
                        labels,
                        listen_token_id=actions[0],
                        speak_token_id=actions[1],
                        delegate_token_id=actions[2],
                        class_weights=(1.0, 1.0, 1.0),
                    )
                else:
                    loss = _stream_focal_loss(
                        outputs.logits, labels, actions, gamma=recipe["focal_gamma"]
                    )
                stats = outputs.voice_stats.clone()
                dist.all_reduce(stats)
                tokens += stats[1]
                denominator = stats[1].clamp_min(1).to(outputs.voice_ce_sum.dtype)
                loss += recipe["tts_loss_weight"] * outputs.voice_ce_sum * world / denominator
                (loss / accum).backward()
            if update:
                step += 1
                suppress_empty_voice_step(model.module, tokens.item())
                tokens.zero_()
                model.clip_grad_norm_(1.0)
                lr = scheduled_lr(step, steps, warmup, recipe)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if rank == 0:
                    print(
                        f"step={step}/{steps} lr={lr:.6g} local_loss={loss.item():.4f}", flush=True
                    )
                if step == steps or (interval and step % interval == 0):
                    checkpoint(model, processor, args.model, args.output, step)


def scheduled_lr(step, total, warmup, recipe):
    if step <= warmup:
        scale = step / warmup
    else:
        start = max(1, warmup)
        progress = (step - start) / max(1, total - start)
        minimum = recipe["min_learning_rate_ratio"]
        scale = minimum + (1 - minimum) * 0.5 * (1 + math.cos(math.pi * progress))
    return recipe["learning_rate"] * scale


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Local MiniCPM-o 4.5 or Sage-Interaction checkpoint",
    )
    parser.add_argument("--data", type=Path, required=True, help="Prepared JSONL manifest")
    parser.add_argument("--output", type=Path, required=True, help="Checkpoint output directory")
    parser.add_argument(
        "--workers", type=int, default=0, help="DataLoader worker processes per rank"
    )
    args = parser.parse_args()
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    try:
        train(args, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
