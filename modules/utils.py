import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from train import compute_metrics

LABEL_NAMES = ["normal", "crackle", "wheeze", "both"]

@torch.no_grad()
def evaluate_model(model, loader, device):
    """Run inference on a dataloader and return all predictions and labels."""
    model.eval()
    model = model.to(device)
    all_preds, all_labels = [], []

    for specs, labels in loader:
        specs = specs.squeeze(1).to(device)
        logits = model(input_values=specs).logits
        preds = logits.argmax(dim=1)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    return all_preds, all_labels


def plot_confusion_matrix(all_preds, all_labels, title="Confusion Matrix"):
    """Plot a normalized confusion matrix."""
    num_classes = len(LABEL_NAMES)
    cm = np.zeros((num_classes, num_classes), dtype=int)

    for pred, label in zip(all_preds, all_labels):
        cm[label][pred] += 1

    # Normalized version (row-wise = per true class)
    cm_norm = cm.astype(float)
    for i in range(num_classes):
        row_sum = cm[i].sum()
        if row_sum > 0:
            cm_norm[i] = cm[i] / row_sum

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Raw counts
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=LABEL_NAMES, yticklabels=LABEL_NAMES, ax=axes[0])
    axes[0].set_title(f"{title} (Counts)")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("True")

    # Normalized
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=LABEL_NAMES, yticklabels=LABEL_NAMES, ax=axes[1])
    axes[1].set_title(f"{title} (Normalized)")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("True")

    plt.tight_layout()
    plt.savefig("/kaggle/working/confusion_matrix.png", dpi=150)
    plt.show()
    print("Confusion matrix saved to /kaggle/working/confusion_matrix.png")


def print_final_report(all_preds, all_labels):
    """Print a full classification report."""
    metrics = compute_metrics(all_preds, all_labels)

    print("\n" + "="*50)
    print("       FINAL EVALUATION REPORT")
    print("="*50)
    print(f"  Sensitivity (Se):  {metrics['sensitivity']*100:.2f}%")
    print(f"  Specificity (Sp):  {metrics['specificity']*100:.2f}%")
    print(f"  ICBHI Score:       {metrics['icbhi_score']*100:.2f}%")
    print("-"*50)
    print("  Per-class Sensitivity:")
    for cls, val in metrics["per_class_sensitivity"].items():
        bar = "█" * int(val * 20)
        print(f"    {cls:<10} {val*100:5.2f}%  {bar}")
    print("="*50)

    # Compare with paper
    print("\n  📊 Comparison with paper:")
    print(f"    {'Metric':<15} {'Ours':>8} {'Paper':>8}")
    print(f"    {'-'*31}")
    print(f"    {'Se':<15} {metrics['sensitivity']*100:>7.2f}% {'68.31%':>8}")
    print(f"    {'Sp':<15} {metrics['specificity']*100:>7.2f}% {'67.89%':>8}")
    print(f"    {'ICBHI Score':<15} {metrics['icbhi_score']*100:>7.2f}% {'68.10%':>8}")
    print("="*50)