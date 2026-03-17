import argparse
import csv
import os
from datetime import datetime

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


class SimpleMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.net(x)


def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            preds = torch.argmax(logits, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return correct / total if total > 0 else 0.0


def main():
    parser = argparse.ArgumentParser(description="MNIST demo for CSF3")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--data_dir", type=str, default="./data")
    args = parser.parse_args()

    print("Starting MNIST demo")
    print("Checking CUDA availability...")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. This demo is configured to run on GPU.")

    device = torch.device("cuda")
    print(f"Using device: {device}")

    os.makedirs(args.data_dir, exist_ok=True)

    print("Loading MNIST dataset...")
    transform = transforms.ToTensor()
    train_dataset = datasets.MNIST(root=args.data_dir, train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root=args.data_dir, train=False, download=True, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    print("Building model...")
    model = SimpleMLP().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    final_train_loss = None
    final_test_acc = None

    print("Starting training...")
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        total_batches = len(train_loader)

        print(f"Epoch {epoch}/{args.epochs}")

        for batch_idx, (images, labels) in enumerate(train_loader, start=1):
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            if batch_idx % 100 == 0 or batch_idx == total_batches:
                print(f"  Batch {batch_idx}/{total_batches}, Loss: {loss.item():.4f}")

        final_train_loss = running_loss / total_batches
        print(f"Epoch {epoch} finished. Average training loss: {final_train_loss:.4f}")

        print("Evaluating on test set...")
        final_test_acc = evaluate(model, test_loader, device)
        print(f"Test accuracy after epoch {epoch}: {final_test_acc * 100:.2f}%")

    print("Saving results...")
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with open("results.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "epochs", "batch_size", "learning_rate", "final_train_loss", "test_accuracy"])
        writer.writerow([now, args.epochs, args.batch_size, args.lr, f"{final_train_loss:.6f}", f"{final_test_acc:.6f}"])

    torch.save(model.state_dict(), "model.pt")

    print("Saved results to results.csv")
    print("Saved model to model.pt")
    print("Done.")


if __name__ == "__main__":
    main()
