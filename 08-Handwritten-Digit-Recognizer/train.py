"""Train DigitCNN on MNIST."""

import argparse
import json
import sys
import numpy as np
import torch
import torch.nn as nn

import config
from src.data_loader import DatasetNotFoundError, load_dataloaders
from src.evaluate import evaluate_digits, plot_confusion_matrix
from src.model import DigitCNN


def train_and_evaluate(use_demo: bool = False, epochs: int = config.EPOCHS, download: bool = False) -> dict:
    torch.manual_seed(config.RANDOM_STATE)
    np.random.seed(config.RANDOM_STATE)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, test_loader = load_dataloaders(use_demo=use_demo, download=download)

    model = DigitCNN(num_classes=10).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)
        print(f"Epoch [{epoch}/{epochs}] - Loss: {running_loss / max(1, len(train_loader.dataset)):.4f}")

    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            preds = model(images.to(device)).argmax(dim=1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.numpy().tolist())

    metrics = evaluate_digits(np.array(all_labels), np.array(all_preds))

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), config.MODEL_PATH)
    plot_confusion_matrix(np.array(all_labels), np.array(all_preds), config.PLOTS_DIR / "confusion_matrix.png")

    results = {
        "dataset_source": "demonstration_sample" if use_demo else "mnist",
        "epochs": epochs,
        "metrics": metrics,
    }
    with open(config.METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Train MNIST Digit CNN.")
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()

    if args.demo:
        print("[WARNING] Training in --demo mode on synthetic sample digit images (data/sample/).")

    try:
        res = train_and_evaluate(use_demo=args.demo, epochs=args.epochs, download=args.download)
    except DatasetNotFoundError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    print(f"Training complete. Test Accuracy: {res['metrics']['accuracy']*100:.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
