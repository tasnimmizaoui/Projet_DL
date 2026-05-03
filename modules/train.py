import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import os

from sam import SAM

LABEL_MAP = {0: "normal", 1: "crackle", 2: "wheeze", 3: "both"}

def compute_metrics(all_preds, all_labels, num_classes=4):
    preds  = torch.tensor(all_preds)
    labels = torch.tensor(all_labels)

    # Sensitivity (recall) per class
    sensitivities = []
    for c in range(num_classes):
        tp = ((preds == c) & (labels == c)).sum().item()
        fn = ((preds != c) & (labels == c)).sum().item()
        se = tp / (tp + fn + 1e-8)
        sensitivities.append(se)
    mean_se = sum(sensitivities) / num_classes

    # Specificity per class
    specificities = []
    for c in range(num_classes):
        tn = ((preds != c) & (labels != c)).sum().item()
        fp = ((preds == c) & (labels != c)).sum().item()
        sp = tn / (tn + fp + 1e-8)
        specificities.append(sp)
    mean_sp = sum(specificities) / num_classes

    icbhi_score = (mean_se + mean_sp) / 2

    return {
        "sensitivity": mean_se,
        "specificity": mean_sp,
        "icbhi_score": icbhi_score,
        "per_class_sensitivity": {
            LABEL_MAP[i]: round(sensitivities[i], 4) for i in range(num_classes)
        }
    }


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    all_preds, all_labels = [], []

    for specs, labels in tqdm(loader, desc="Training"):
        specs  = specs.squeeze(1).to(device)
        labels = labels.to(device)

        # SAM first pass
        loss = criterion(model(input_values=specs).logits, labels)
        loss.backward()
        optimizer.first_step(zero_grad=True)

        # SAM second pass
        loss2 = criterion(model(input_values=specs).logits, labels)
        loss2.backward()
        optimizer.second_step(zero_grad=True)

        total_loss += loss.item()

        with torch.no_grad():
            preds = model(input_values=specs).logits.argmax(dim=1)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    metrics = compute_metrics(all_preds, all_labels)
    metrics["loss"] = total_loss / len(loader)
    return metrics


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    all_preds, all_labels = [], []

    for specs, labels in tqdm(loader, desc="Evaluating"):
        specs  = specs.squeeze(1).to(device)
        labels = labels.to(device)

        logits = model(input_values=specs).logits
        loss   = criterion(logits, labels)

        total_loss += loss.item()
        preds = logits.argmax(dim=1)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    metrics = compute_metrics(all_preds, all_labels)
    metrics["loss"] = total_loss / len(loader)
    return metrics


def train(model, train_loader, val_loader, epochs=20, lr=1e-5, device="cuda",
          save_dir="/kaggle/working/checkpoints", patience=5):

    os.makedirs(save_dir, exist_ok=True)
    model = model.to(device)

    # ✅ Fix 1: stronger weights for minority classes especially "both"
    class_weights = torch.tensor([1.0, 2.0, 3.0, 5.0]).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # ✅ Fix 2: add weight decay for regularization
    optimizer = SAM(model.parameters(), torch.optim.Adam, rho=0.05, lr=lr, weight_decay=1e-4)

    # ✅ Fix 3: learning rate scheduler — reduce LR when val stops improving
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer.base_optimizer,
        mode='max',
        factor=0.5,       # halve the LR
        patience=2,       # after 2 epochs no improvement
    )

    best_icbhi  = 0.0
    no_improve  = 0
    best_epoch  = 0

    for epoch in range(1, epochs + 1):
        print(f"\n{'='*50}")
        print(f"Epoch {epoch}/{epochs}  |  LR: {optimizer.base_optimizer.param_groups[0]['lr']:.2e}")
        print(f"{'='*50}")

        train_metrics = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_metrics   = evaluate(model, val_loader, criterion, device)

        print(f"\nTrain → Loss: {train_metrics['loss']:.4f} | "
              f"Se: {train_metrics['sensitivity']:.4f} | "
              f"Sp: {train_metrics['specificity']:.4f} | "
              f"ICBHI: {train_metrics['icbhi_score']:.4f}")

        print(f"Val   → Loss: {val_metrics['loss']:.4f} | "
              f"Se: {val_metrics['sensitivity']:.4f} | "
              f"Sp: {val_metrics['specificity']:.4f} | "
              f"ICBHI: {val_metrics['icbhi_score']:.4f}")

        print(f"Per-class Se: {val_metrics['per_class_sensitivity']}")

        # Step scheduler based on val ICBHI score
        scheduler.step(val_metrics["icbhi_score"])

        # ✅ Fix 4: Early stopping
        if val_metrics["icbhi_score"] > best_icbhi:
            best_icbhi = val_metrics["icbhi_score"]
            best_epoch = epoch
            no_improve = 0
            path = os.path.join(save_dir, "best_model.pth")
            torch.save(model.state_dict(), path)
            print(f"✅ Best model saved! ICBHI Score: {best_icbhi:.4f}")
        else:
            no_improve += 1
            print(f"⚠️  No improvement ({no_improve}/{patience}) — best was epoch {best_epoch} ({best_icbhi:.4f})")
            if no_improve >= patience:
                print(f"🛑 Early stopping triggered at epoch {epoch}")
                break

    print(f"\nTraining complete. Best ICBHI Score: {best_icbhi:.4f} at epoch {best_epoch}")
    return model