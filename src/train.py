import os
import json
from typing import Any, Sequence

import torch
import torch.nn as nn

from src.dataset import get_dataloaders
from src.model import FoodAttributeClassifier
from src.attribute_map import CUISINES, FLAVOURS


def compute_topk_accuracy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    topk: tuple[int, ...] = (1, 5),
) -> dict[str, float]:
    maxk = min(max(topk), logits.size(1))
    _, pred = logits.topk(maxk, dim=1, largest=True, sorted=True)
    pred = pred.t()
    correct = pred.eq(targets.view(1, -1).expand_as(pred))
    res: dict[str, float] = {}
    for k in topk:
        k_eff = min(k, logits.size(1))
        correct_k = correct[:k_eff].reshape(-1).float().sum(0)
        res[f"top{k}"] = (correct_k / targets.size(0)).item() * 100.0
    return res


def compute_f1_metrics(
    preds: torch.Tensor,
    targets: torch.Tensor,
    class_names: Sequence[str],
) -> tuple[float, dict[str, dict[str, float | int]]]:
    num_classes = len(class_names)
    per_class: dict[str, dict[str, float | int]] = {}
    f1_list: list[float] = []

    for c in range(num_classes):
        tp = ((preds == c) & (targets == c)).sum().item()
        fp = ((preds == c) & (targets != c)).sum().item()
        fn = ((preds != c) & (targets == c)).sum().item()
        support = (targets == c).sum().item()

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        per_class[class_names[c]] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": int(support),
        }
        f1_list.append(f1)

    macro_f1 = sum(f1_list) / num_classes if num_classes > 0 else 0.0
    return round(macro_f1, 4), per_class


def format_f1_table(per_class: dict[str, dict[str, float | int]]) -> str:
    lines = [f"{'Class':<24} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'Support':>10}"]
    lines.append("-" * 68)
    for cls_name, stats in per_class.items():
        lines.append(
            f"{cls_name:<24} {float(stats['precision']):>10.4f} {float(stats['recall']):>10.4f} "
            f"{float(stats['f1']):>10.4f} {int(stats['support']):>10d}"
        )
    return "\n".join(lines)


def evaluate(
    model: FoodAttributeClassifier,
    val_loader: Any,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    val_loss = 0.0
    all_c_logits: list[torch.Tensor] = []
    all_c_targets: list[torch.Tensor] = []
    all_f_logits: list[torch.Tensor] = []
    all_f_targets: list[torch.Tensor] = []

    with torch.no_grad():
        for batch_imgs, c_labels, f_labels in val_loader:
            imgs = batch_imgs["img_base"].to(device)
            c_labels = c_labels.to(device)
            f_labels = f_labels.to(device)

            c_logits, f_logits = model(imgs)
            loss = criterion(c_logits, c_labels) + criterion(f_logits, f_labels)
            val_loss += float(loss.item())

            all_c_logits.append(c_logits.cpu())
            all_c_targets.append(c_labels.cpu())
            all_f_logits.append(f_logits.cpu())
            all_f_targets.append(f_labels.cpu())

    c_logits_cat = torch.cat(all_c_logits, dim=0)
    c_targets_cat = torch.cat(all_c_targets, dim=0)
    f_logits_cat = torch.cat(all_f_logits, dim=0)
    f_targets_cat = torch.cat(all_f_targets, dim=0)

    c_acc = compute_topk_accuracy(c_logits_cat, c_targets_cat, topk=(1, 5))
    f_acc = compute_topk_accuracy(f_logits_cat, f_targets_cat, topk=(1, 5))

    c_preds = c_logits_cat.argmax(dim=1)
    f_preds = f_logits_cat.argmax(dim=1)

    c_macro_f1, c_per_class = compute_f1_metrics(c_preds, c_targets_cat, CUISINES)
    f_macro_f1, f_per_class = compute_f1_metrics(f_preds, f_targets_cat, FLAVOURS)

    return {
        "val_loss": round(val_loss / len(val_loader), 4),
        "cuisine_top1": round(c_acc["top1"], 2),
        "cuisine_top5": round(c_acc["top5"], 2),
        "cuisine_macro_f1": c_macro_f1,
        "cuisine_per_class_f1": c_per_class,
        "flavour_top1": round(f_acc["top1"], 2),
        "flavour_top5": round(f_acc["top5"], 2),
        "flavour_macro_f1": f_macro_f1,
        "flavour_per_class_f1": f_per_class,
        "cuisine_report": format_f1_table(c_per_class),
        "flavour_report": format_f1_table(f_per_class),
    }


def train() -> None:
    train_loader: Any
    val_loader: Any
    config: Any
    train_loader, val_loader, config = get_dataloaders("config.yaml")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_multiscale = config["model"]["multi_scale"]["enabled"]
    run_tag = "multiscale" if is_multiscale else "baseline"

    print(f"Starting [{run_tag.upper()}] training on device: {device}")

    model = FoodAttributeClassifier(config).to(device)
    criterion = nn.CrossEntropyLoss()
    trainable_parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
    )

    os.makedirs(config["training"]["checkpoint_dir"], exist_ok=True)
    best_combined_f1 = 0.0
    metrics: dict[str, Any] = {}

    for epoch in range(1, config["training"]["epochs"] + 1):
        model.train()
        running_loss = 0.0

        for step, (batch_imgs, c_labels, f_labels) in enumerate(train_loader, 1):
            imgs = batch_imgs["img_base"].to(device)
            c_labels = c_labels.to(device)
            f_labels = f_labels.to(device)

            optimizer.zero_grad()
            c_logits, f_logits = model(imgs)
            loss = criterion(c_logits, c_labels) + criterion(f_logits, f_labels)
            loss.backward()
            optimizer.step()  # type: ignore[reportUnknownMemberType]
            running_loss += float(loss.item())

            if step % 5 == 0 or step == len(train_loader):
                print(
                    f"  Epoch {epoch:02d} | Batch {step}/{len(train_loader)} | "
                    f"Loss: {loss.item():.4f}",
                    flush=True,
                )

        metrics = evaluate(model, val_loader, criterion, device)
        combined_f1 = (metrics["cuisine_macro_f1"] + metrics["flavour_macro_f1"]) / 2.0

        print(
            f"Epoch {epoch:02d}/{config['training']['epochs']:02d} | "
            f"Train Loss: {running_loss/len(train_loader):.4f} | "
            f"Val Loss: {metrics['val_loss']:.4f} | "
            f"Cuisine Top-1: {metrics['cuisine_top1']}% (F1: {metrics['cuisine_macro_f1']}) | "
            f"Flavour Top-1: {metrics['flavour_top1']}% (F1: {metrics['flavour_macro_f1']})"
        )

        if combined_f1 >= best_combined_f1:
            best_combined_f1 = combined_f1
            ckpt_path = os.path.join(config["training"]["checkpoint_dir"], f"{run_tag}_best.pt")
            torch.save(model.state_dict(), ckpt_path)

            summary = {k: v for k, v in metrics.items() if not k.endswith("_report")}
            with open(os.path.join(config["training"]["checkpoint_dir"], f"{run_tag}_metrics.json"), "w") as f:
                json.dump(summary, f, indent=2)

    print("\n--- Final Per-Class F1 Breakdown ---")
    print("CUISINES:\n" + metrics["cuisine_report"])
    print("\nFLAVOURS:\n" + metrics["flavour_report"])


if __name__ == "__main__":
    train()    