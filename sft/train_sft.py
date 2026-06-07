import os
import sys
import argparse
import pickle
import yaml
import numpy as np
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models.config import VLMConfig
from models.nanovlm_wrapper import NanoVLMWrapper


class MiniGridDataset(Dataset):
    def __init__(self, trajectories, transform=None):
        self.samples = []
        self.transform = transform
        for ep in trajectories:
            for step in ep.get('trajectory', []):
                self.samples.append({
                    'image': step['obs']['image'].copy(),
                    'action': step['action'],
                    'action_id': step['action_id'],
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        img = sample['image']
        action = sample['action']
        action_id = sample['action_id']
        return img, action, action_id


def collate_fn(batch):
    images, actions, action_ids = zip(*batch)
    return list(images), list(actions), list(action_ids)


def main():
    parser = argparse.ArgumentParser(description="SFT training for NanoVLM on MiniGrid")
    parser.add_argument("--config", type=str, default=None, help="Config file path")
    parser.add_argument("--train_data", type=str, default="data/train_trajectories.pkl")
    parser.add_argument("--val_data", type=str, default="data/val_trajectories.pkl")
    parser.add_argument("--output_dir", type=str, default="checkpoints/sft")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--log_interval", type=int, default=50)
    parser.add_argument("--eval_interval", type=int, default=200)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.config:
        with open(args.config) as f:
            config = yaml.safe_load(f)
        for k, v in config.get("sft", {}).items():
            setattr(args, k, v)

    os.makedirs(args.output_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    cfg = VLMConfig()
    model = NanoVLMWrapper(cfg, load_backbone=True).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model params: {total_params:,} total, {trainable_params:,} trainable")

    print("Loading data...")
    with open(args.train_data, "rb") as f:
        train_trajs = pickle.load(f)
    with open(args.val_data, "rb") as f:
        val_trajs = pickle.load(f)

    train_dataset = MiniGridDataset(train_trajs)
    val_dataset = MiniGridDataset(val_trajs)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=0)

    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    total_steps = args.epochs * len(train_loader)
    warmup_steps = int(total_steps * args.warmup_ratio)

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        return max(0.0, float(total_steps - step) / float(max(1, total_steps - warmup_steps)))

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_val_acc = 0.0
    global_step = 0
    train_losses = []
    train_accs = []

    print("Starting SFT training...")
    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0
        epoch_correct = 0
        epoch_total = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")
        optimizer.zero_grad()
        for batch_idx, (images, actions, action_ids) in enumerate(pbar):
            loss = model.compute_action_loss(images, actions)
            loss = loss / args.gradient_accumulation_steps
            loss.backward()
            epoch_loss += loss.item() * args.gradient_accumulation_steps
            global_step += 1

            if (batch_idx + 1) % args.gradient_accumulation_steps == 0:
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            with torch.no_grad():
                preds = model.generate_actions_batch(images)
                correct = sum(1 for p, t in zip(preds, actions) if p == t)
                epoch_correct += correct
                epoch_total += len(actions)

            if (batch_idx + 1) % args.log_interval == 0:
                avg_loss = epoch_loss / (batch_idx + 1)
                avg_acc = epoch_correct / max(1, epoch_total)
                pbar.set_postfix({"loss": f"{avg_loss:.4f}", "acc": f"{avg_acc:.2%}", "lr": f"{scheduler.get_last_lr()[0]:.2e}"})

        train_loss = epoch_loss / len(train_loader)
        train_acc = epoch_correct / max(1, epoch_total)
        train_losses.append(train_loss)
        train_accs.append(train_acc)

        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for images, actions, _ in val_loader:
                preds = model.generate_actions_batch(images)
                val_correct += sum(1 for p, t in zip(preds, actions) if p == t)
                val_total += len(actions)

        val_acc = val_correct / max(1, val_total)
        print(f"Epoch {epoch+1}: Train loss={train_loss:.4f}, Train acc={train_acc:.2%}, Val acc={val_acc:.2%}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            checkpoint_path = os.path.join(args.output_dir, "best_model.pth")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'train_loss': train_loss,
            }, checkpoint_path)
            print(f"Saved best model to {checkpoint_path} (val_acc={val_acc:.2%})")

    final_path = os.path.join(args.output_dir, "final_model.pth")
    torch.save({
        'epoch': args.epochs - 1,
        'model_state_dict': model.state_dict(),
        'val_acc': val_acc,
        'train_loss': train_loss,
    }, final_path)
    print(f"Training complete. Best val acc: {best_val_acc:.2%}")
    print(f"Model saved to {final_path}")


if __name__ == "__main__":
    main()
