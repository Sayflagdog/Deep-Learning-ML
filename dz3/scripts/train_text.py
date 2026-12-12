"""Классификация сценария голосового ассистента (MASSIVE, русская часть) тремя способами:"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from functools import partial
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset, RandomSampler
from transformers import AutoModel, AutoTokenizer

from modules.embeddings import collate_fn
from modules.text_classifier import TextClassifier, masked_mean_pooling

# Константы

DATASET_NAME = "mteb/amazon_massive_scenario"
DATASET_CONFIG = "ru"
PRETRAINED_NAME = "cointegrated/rubert-tiny2"

# 18 сценариев, порядок id = сортировка по алфавиту
SCENARIOS = [
    "alarm",
    "audio",
    "calendar",
    "cooking",
    "datetime",
    "email",
    "general",
    "iot",
    "lists",
    "music",
    "news",
    "play",
    "qa",
    "recommendation",
    "social",
    "takeaway",
    "transport",
    "weather",
]
NUM_CLASSES = len(SCENARIOS)
LABEL2ID = {name: i for i, name in enumerate(SCENARIOS)}

# Размеры сплитов в режиме --fast
FAST_SUBSET = {"train": 512, "validation": 256, "test": 256}

# lr по умолчанию для трех запусков
DEFAULT_LR = {"scratch": 1e-3, "frozen": 1e-3, "finetune": 5e-5}

RESULTS_DIR = Path("results") / "nlp"


def _in_notebook() -> bool:
    try:
        from IPython import get_ipython
        return get_ipython().__class__.__name__ in ("ZMQInteractiveShell", "Shell")
    except Exception:
        return False

if _in_notebook():
    from tqdm.notebook import tqdm
else:
    from tqdm import tqdm

# Адаптер HuggingFace Dataset -> PyTorch Dataset


class HFTextDataset(Dataset):
    """Обертка вокруг сплита HuggingFace для использования с PyTorch DataLoader"""

    def __init__(self, hf_split, tokenizer, max_len: int = 64):
        texts = [str(text) for text in hf_split["text"]]
        self.ids = [str(i) for i in hf_split["id"]]
        self.input_ids = tokenizer(texts, truncation=True, max_length=max_len)["input_ids"]
        self.labels = [LABEL2ID[name] for name in hf_split["label"]]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[list[int], int]:
        return self.input_ids[idx], self.labels[idx]


def _subset(split, n: int):
    """Первые ``n`` примеров сплита после перемешивания с фиксированным seed"""
    n = min(n, len(split))
    return split.shuffle(seed=0).select(range(n))


# Данные


def batch_collate(batch: list[tuple[list[int], int]], pad_id: int) -> dict[str, torch.Tensor]:
    """Собирает батч из пар ``(input_ids, label)`` для DataLoader"""
    sequences = [ids for ids, _ in batch]
    input_ids, attention_mask = collate_fn(sequences, pad_id=pad_id)
    labels = torch.tensor([label for _, label in batch], dtype=torch.long)
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def get_dataloaders(
    tokenizer,
    batch_size: int = 64,
    max_len: int = 64,
    num_workers: int = 2,
    fast: bool = False,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Загружает MASSIVE (русская часть) и создает DataLoader-ы"""
    hf_dataset = load_dataset(DATASET_NAME, DATASET_CONFIG)
    collate = partial(batch_collate, pad_id=tokenizer.pad_token_id)
    loaders = []
    for split_name in ("train", "validation", "test"):
        split = hf_dataset[split_name]
        if fast:
            split = _subset(split, FAST_SUBSET[split_name])
        dataset = HFTextDataset(split, tokenizer, max_len)
        loaders.append(DataLoader(
            dataset, batch_size=batch_size, num_workers=num_workers,
            collate_fn=collate, pin_memory=torch.cuda.is_available(),
            shuffle=split_name == "train", drop_last=split_name == "train",
        ))
    return tuple(loaders)


# Модель


class PretrainedTextClassifier(nn.Module):
    """Классификатор текста поверх предобученного энкодера из ``transformers``"""

    def __init__(
        self,
        backbone: nn.Module,
        num_classes: int,
        pooling: str = "mean",
        dropout: float = 0.1,
    ) -> None:
        """Сохраняет энкодер и создает голову"""
        super().__init__()
        if pooling not in {"mean", "cls"}:
            raise ValueError(f"Неизвестный pooling {pooling}")
        self.backbone = backbone
        self.pooling = pooling
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(backbone.config.hidden_size, num_classes)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Считает логиты"""
        hidden = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        pooled = hidden[:, 0] if self.pooling == "cls" else masked_mean_pooling(hidden, attention_mask)
        return self.head(self.dropout(pooled))


def get_pretrained_encoder(
    num_classes: int,
    freeze_backbone: bool = True,
    pooling: str = "mean",
) -> nn.Module:
    """Загружает предобученный rubert-tiny2 и ставит сверху голову под задачу"""
    backbone = AutoModel.from_pretrained(PRETRAINED_NAME)
    model = PretrainedTextClassifier(backbone, num_classes, pooling=pooling)
    if freeze_backbone:
        for name, parameter in model.named_parameters():
            if not name.startswith("head."):
                parameter.requires_grad = False
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters:     {total:,}")
    print(f"Trainable parameters: {trainable:,} ({100 * trainable / total:.3f}%)")
    return model


# Воспроизводимость


def set_seed(seed: int) -> None:
    """Фиксирует seed для воспроизводимости"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# Оценка


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: str,
) -> tuple[float, float]:
    """Возвращает (avg_loss, accuracy) на loader"""
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        logits = model(input_ids, attention_mask)
        loss = criterion(logits, labels)

        total_loss += loss.item() * labels.size(0)
        preds = logits.argmax(dim=1)
        total_correct += (preds == labels).sum().item()
        total_samples += labels.size(0)

    avg_loss = total_loss / total_samples
    accuracy = total_correct / total_samples
    return avg_loss, accuracy


@torch.no_grad()
def collect_predictions(
    model: nn.Module,
    loader: DataLoader,
    device: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Собирает все предсказания и истинные метки с loader"""
    model.eval()
    all_preds = []
    all_labels = []

    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        logits = model(input_ids, attention_mask)
        preds = logits.argmax(dim=1).cpu().numpy()
        all_preds.append(preds)
        all_labels.append(batch["labels"].numpy())

    return np.concatenate(all_preds), np.concatenate(all_labels)


# Цикл обучения


def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 10,
    lr: float = 1e-3,
    device: str = "cuda",
    seed: int = 42,
) -> dict:
    """Цикл обучения с валидацией после каждой эпохи"""
    set_seed(seed)
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW((p for p in model.parameters() if p.requires_grad), lr=lr, weight_decay=0.01)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    history = {"train_loss": [], "val_loss": [], "val_acc": []}
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        samples = 0
        for batch in tqdm(train_loader, desc=f"Эпоха {epoch}/{epochs}", leave=False):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            optimizer.zero_grad()
            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * labels.size(0)
            samples += labels.size(0)
        scheduler.step()
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        history["train_loss"].append(float(running_loss / samples))
        history["val_loss"].append(float(val_loss))
        history["val_acc"].append(float(val_acc))
        print(f"Эпоха {epoch:2d}  train loss {running_loss / samples:.4f}  val loss {val_loss:.4f}  val accuracy {val_acc:.4f}", flush=True)
    return history


# Артефакты


def save_loss_curve(history: dict, path: Path) -> None:
    """Сохраняет график train/val loss и val accuracy"""
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(epochs, history["train_loss"], marker="o", label="Train loss")
    ax1.plot(epochs, history["val_loss"], marker="s", label="Val loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Training / Validation Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, history["val_acc"], marker="o", color="green", label="Val accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Validation Accuracy")
    ax2.set_ylim(0, 1)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)


def save_confusion_matrix(
    preds: np.ndarray,
    labels: np.ndarray,
    class_names: list[str],
    path: Path,
) -> None:
    """Сохраняет confusion matrix на тестовом наборе (все классы, даже без примеров)"""
    cm = confusion_matrix(labels, preds, labels=list(range(len(class_names))))
    fig, ax = plt.subplots(figsize=(12, 10))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(cmap="Blues", xticks_rotation="vertical", ax=ax, colorbar=True)
    ax.set_title("Confusion Matrix (Test Set)")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)


def save_predictions(
    ids: list[str],
    labels: np.ndarray,
    preds: np.ndarray,
    path: Path,
) -> None:
    """Сохраняет ``id,label,pred`` по каждому примеру test (имена сценариев)"""
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "label", "pred"])
        for example_id, label, pred in zip(ids, labels, preds):
            writer.writerow([example_id, SCENARIOS[int(label)], SCENARIOS[int(pred)]])


# CLI

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scenario classification on MASSIVE (ru): scratch / frozen / finetune."
    )
    parser.add_argument("--model", type=str, choices=["scratch", "pretrained"],
                        default="pretrained")
    parser.add_argument("--unfreeze-backbone", action="store_true", default=False,
                        help="Train full encoder instead of head only (--model pretrained).")
    parser.add_argument("--pooling", type=str, choices=["mean", "cls"], default="mean")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Default: 10 (1 with --fast).")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=None,
                        help="Default: scratch 1e-3, frozen 1e-3, finetune 5e-5.")
    parser.add_argument("--max-len", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--fast", action="store_true", default=False,
                        help="Smoke test: 512 / 256 / 256 examples, 1 epoch. Not for submission.")
    parser.add_argument("--run-name", type=str, default=None,
                        help="Default: scratch / frozen / finetune (+ _cls for --pooling cls).")
    args = parser.parse_args()

    if args.model == "scratch" and args.unfreeze_backbone:
        parser.error("--unfreeze-backbone works only with --model pretrained")
    if args.epochs is None:
        args.epochs = 1 if args.fast else 10
    return args


def _run_kind(args: argparse.Namespace) -> str:
    """scratch / frozen / finetune"""
    if args.model == "scratch":
        return "scratch"
    return "finetune" if args.unfreeze_backbone else "frozen"


def main() -> None:
    args = parse_args()
    kind = _run_kind(args)
    lr = args.lr if args.lr is not None else DEFAULT_LR[kind]
    run_name = args.run_name or (kind if args.pooling == "mean" else f"{kind}_{args.pooling}")
    run_dir = RESULTS_DIR / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"Device: {args.device}")
    print(f"Seed:   {args.seed}")
    print(f"Run:    {run_name} (model: {args.model}, pooling: {args.pooling})")
    print(f"Epochs: {args.epochs}, batch_size: {args.batch_size}, lr: {lr}, max_len: {args.max_len}")
    if args.fast:
        print("FAST mode: 512 / 256 / 256 examples, artifacts are NOT valid for submission")
    print("-" * 60)

    # ----- токенизатор и данные -----
    tokenizer = AutoTokenizer.from_pretrained(PRETRAINED_NAME)
    train_loader, val_loader, test_loader = get_dataloaders(
        tokenizer,
        batch_size=args.batch_size,
        max_len=args.max_len,
        num_workers=args.num_workers,
        fast=args.fast,
    )
    if isinstance(test_loader.sampler, RandomSampler):
        raise RuntimeError(
            "test_loader должен быть с shuffle=False: иначе predictions.csv не совпадет с id"
        )
    print(f"Train / val / test: {len(train_loader.dataset)} / "
          f"{len(val_loader.dataset)} / {len(test_loader.dataset)}")

    # ----- модель -----
    set_seed(args.seed)
    if args.model == "scratch":
        model = TextClassifier(
            vocab_size=len(tokenizer),
            num_classes=NUM_CLASSES,
            max_len=args.max_len,
            pad_idx=tokenizer.pad_token_id,
            pooling=args.pooling,
        )
    else:
        model = get_pretrained_encoder(
            num_classes=NUM_CLASSES,
            freeze_backbone=not args.unfreeze_backbone,
            pooling=args.pooling,
        )

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if args.model == "scratch":
        print(f"Total parameters:     {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,} "
              f"({100 * trainable_params / total_params:.3f}%)")

    # ----- обучение -----
    print("-" * 60)
    print("Starting training...")
    start_time = time.time()

    history = train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=args.epochs,
        lr=lr,
        device=args.device,
        seed=args.seed,
    )

    training_time_sec = time.time() - start_time
    print(f"Training finished in {training_time_sec:.1f} sec.")

    # ----- тест -----
    print("-" * 60)
    print("Evaluating on test set...")
    criterion = nn.CrossEntropyLoss()
    test_loss, test_acc = evaluate(model, test_loader, criterion, args.device)
    print(f"Test loss: {test_loss:.4f} | Test accuracy: {test_acc:.4f}")

    # ----- confusion matrix и предсказания -----
    print("Building confusion matrix...")
    preds, labels = collect_predictions(model, test_loader, args.device)
    save_confusion_matrix(preds, labels, SCENARIOS, run_dir / "confusion_matrix.png")
    save_predictions(test_loader.dataset.ids, labels, preds, run_dir / "predictions.csv")

    # ----- артефакты -----
    print("Saving artifacts...")

    metrics = {
        "train_loss": history["train_loss"],
        "val_loss": history["val_loss"],
        "val_acc": history["val_acc"],
        "test_acc": test_acc,
        "test_loss": test_loss,
        "num_trainable_params": trainable_params,
        "total_params": total_params,
        "training_time_sec": round(training_time_sec, 1),
        "config": {
            "model": args.model,
            "run_name": run_name,
            "pretrained_name": PRETRAINED_NAME if args.model == "pretrained" else "scratch",
            "tokenizer": PRETRAINED_NAME,
            "pooling": args.pooling,
            "freeze_backbone": args.model == "pretrained" and not args.unfreeze_backbone,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": lr,
            "max_len": args.max_len,
            "seed": args.seed,
            "fast": args.fast,
            "dataset": f"{DATASET_NAME}/{DATASET_CONFIG}",
        },
    }

    with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    save_loss_curve(history, run_dir / "loss_curve.png")

    print("-" * 60)
    print(f"Done. Artifacts saved to {run_dir.resolve()}/")
    print(f"  - metrics.json         (test_acc = {test_acc:.4f})")
    print(f"  - loss_curve.png")
    print(f"  - confusion_matrix.png")
    print(f"  - predictions.csv      ({len(preds)} rows)")
    print("  Model weights are not saved (rubert-tiny2 ~117 MB, GitHub limit 100 MB).")


if __name__ == "__main__":
    main()
