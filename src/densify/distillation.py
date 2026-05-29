"""Knowledge distillation from MoE teacher to dense student via forward KL.

The paper finds forward KL on logits is the best loss function, outperforming
reverse KL (-6.24 pp) and intermediate hidden-state MSE (-1.91 pp).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader
from tqdm import tqdm


@dataclass
class DistillConfig:
    """Distillation hyperparameters (Table 9 from the paper)."""
    learning_rate: float = 1e-4
    min_lr: float = 1e-5
    warmup_steps: int = 20
    total_steps: int = 200
    weight_decay: float = 0.01
    betas: tuple[float, float] = (0.9, 0.95)
    max_grad_norm: float = 1.0
    temperature: float = 1.0
    loss_type: str = "forward_kl"  # "forward_kl", "reverse_kl"


def forward_kl_loss(
    student_logits: Tensor,
    teacher_logits: Tensor,
    temperature: float = 1.0,
) -> Tensor:
    """D_KL(teacher || student) on token-level distributions.

    Args:
        student_logits: (B, T, V) student model logits.
        teacher_logits: (B, T, V) teacher model logits.
        temperature: softmax temperature.

    Returns:
        Scalar loss.
    """
    t_probs = F.softmax(teacher_logits / temperature, dim=-1)
    s_log_probs = F.log_softmax(student_logits / temperature, dim=-1)
    kl = F.kl_div(s_log_probs, t_probs, reduction="batchmean")
    return kl * (temperature ** 2)


def reverse_kl_loss(
    student_logits: Tensor,
    teacher_logits: Tensor,
    temperature: float = 1.0,
) -> Tensor:
    """D_KL(student || teacher)."""
    s_probs = F.softmax(student_logits / temperature, dim=-1)
    t_log_probs = F.log_softmax(teacher_logits / temperature, dim=-1)
    kl = F.kl_div(t_log_probs, s_probs, reduction="batchmean")
    return kl * (temperature ** 2)


def _cosine_lr(step: int, warmup: int, total: int, peak: float, min_lr: float) -> float:
    if step < warmup:
        return peak * step / max(warmup, 1)
    progress = (step - warmup) / max(total - warmup, 1)
    return min_lr + 0.5 * (peak - min_lr) * (1 + math.cos(math.pi * progress))


@torch.no_grad()
def _get_teacher_logits(
    teacher: Any,
    input_ids: Tensor,
    attention_mask: Tensor,
) -> Tensor:
    """Run teacher forward pass and return logits."""
    outputs = teacher(input_ids=input_ids, attention_mask=attention_mask)
    return outputs.logits


def distill(
    teacher: Any,
    student: Any,
    train_dataloader: DataLoader,
    cfg: DistillConfig,
    device: torch.device | str = "cuda",
    log_interval: int = 10,
) -> list[dict[str, float]]:
    """Run forward KL distillation from MoE teacher to dense student.

    Args:
        teacher: frozen MoE teacher model.
        student: dense student model (trainable).
        train_dataloader: yields dicts with 'input_ids' and 'attention_mask'.
        cfg: distillation hyperparameters.
        device: training device.
        log_interval: steps between logging.

    Returns:
        List of per-step log dicts.
    """
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    student.train()
    trainable = [p for p in student.parameters() if p.requires_grad]

    optimizer = torch.optim.AdamW(
        trainable,
        lr=cfg.learning_rate,
        betas=cfg.betas,
        weight_decay=cfg.weight_decay,
    )

    loss_fn = forward_kl_loss if cfg.loss_type == "forward_kl" else reverse_kl_loss

    logs: list[dict[str, float]] = []
    data_iter = iter(train_dataloader)
    pbar = tqdm(range(cfg.total_steps), desc="Distillation")

    for step in pbar:
        lr = _cosine_lr(step, cfg.warmup_steps, cfg.total_steps, cfg.learning_rate, cfg.min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(train_dataloader)
            batch = next(data_iter)

        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        teacher_logits = _get_teacher_logits(teacher, input_ids, attention_mask)
        student_outputs = student(input_ids=input_ids, attention_mask=attention_mask)
        student_logits = student_outputs.logits

        loss = loss_fn(student_logits, teacher_logits.detach(), cfg.temperature)

        optimizer.zero_grad()
        loss.backward()
        if cfg.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(trainable, cfg.max_grad_norm)
        optimizer.step()

        log_entry = {"step": step, "loss": loss.item(), "lr": lr}
        logs.append(log_entry)

        if step % log_interval == 0:
            pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{lr:.2e}")

    return logs
