"""
Inspect checkpoint training metrics and validation loss.
"""
import torch
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BEST_CKPT = os.path.join(BASE_DIR, "checkpoints", "best_model.pt")
LAST_CKPT = os.path.join(BASE_DIR, "checkpoints", "last_model.pt")

def inspect_ckpt(path, label):
    if os.path.exists(path):
        ckpt = torch.load(path, map_location="cpu")
        epoch = ckpt.get("epoch", "?")
        val_loss = ckpt.get("val_loss", ckpt.get("best_val_loss", "?"))
        train_loss = ckpt.get("train_loss", "?")
        best_val = ckpt.get("best_val_loss", "?")
        print(f"=== {label} ({path}) ===")
        print(f"  Epoch         : {epoch}")
        print(f"  Train Loss    : {train_loss:.4f}" if isinstance(train_loss, float) else f"  Train Loss    : {train_loss}")
        print(f"  Val Loss      : {val_loss:.4f}" if isinstance(val_loss, float) else f"  Val Loss      : {val_loss}")
        print(f"  Best Val Loss : {best_val:.4f}" if isinstance(best_val, float) else f"  Best Val Loss : {best_val}\n")
    else:
        print(f"Checkpoint not found: {path}")

if __name__ == "__main__":
    inspect_ckpt(BEST_CKPT, "Best Model Checkpoint")
    inspect_ckpt(LAST_CKPT, "Last Model Checkpoint")
