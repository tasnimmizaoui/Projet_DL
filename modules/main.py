import sys
sys.path.append('/kaggle/working/modules')

import torch
from torch.utils.data import DataLoader

from data_loader import extract_cycles
from dataset import ICBHIDataset
from model import build_model
from train import train
from utils import evaluate_model, plot_confusion_matrix, print_final_report

# ─── Config ───────────────────────────────────────────────
AUDIO_DIR  = "/kaggle/working/data/ICBHI_final_database"
SAVE_DIR   = "/kaggle/working/checkpoints"
EPOCHS     = 20
BATCH_SIZE = 8
LR         = 1e-5
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
# ──────────────────────────────────────────────────────────

def main():
    print(f"Device: {DEVICE}")
    print("="*50)

    # 1. Load & split data
    print("\n📂 Loading data...")
    train_df, val_df, test_df = extract_cycles(AUDIO_DIR)
    print(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")
    print(f"Label distribution:\n{train_df['label'].value_counts()}")

    # 2. Create datasets & dataloaders
    train_loader = DataLoader(ICBHIDataset(train_df), batch_size=BATCH_SIZE, shuffle=True,  num_workers=2)
    val_loader   = DataLoader(ICBHIDataset(val_df),   batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    test_loader  = DataLoader(ICBHIDataset(test_df),  batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    # 3. Build model
    print("\n🧠 Building model...")
    model = build_model(num_classes=4)

    # 4. Train
    print(f"\n🚀 Starting training for {EPOCHS} epochs...")
    model = train(
        model      = model,
        train_loader = train_loader,
        val_loader   = val_loader,
        epochs     = EPOCHS,
        lr         = LR,
        device     = DEVICE,
        save_dir   = SAVE_DIR
    )

    # 5. Load best model & evaluate on test set
    print("\n📊 Evaluating best model on test set...")
    best_model = build_model(num_classes=4)
    best_model.load_state_dict(torch.load(f"{SAVE_DIR}/best_model.pth"))

    preds, labels = evaluate_model(best_model, test_loader, DEVICE)
    print_final_report(preds, labels)
    plot_confusion_matrix(preds, labels, title="Test Set")


if __name__ == "__main__":
    main()