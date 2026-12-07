"""Exercise 02: Minimal scratch-trained neural network in ~40 lines for manual study."""

import torch
import torch.nn as nn


def main() -> None:
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Create a tiny 2-class synthetic dataset (positive vs negative points)
    x = torch.randn(200, 4, device=device)
    y = (x.sum(dim=1) > 0).long()

    # 2. Build a tiny randomly initialized 2-layer neural network
    model = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 2)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.05)

    # 3. Train for 30 steps and print measured loss + accuracy
    for step in range(1, 31):
        logits = model(x)
        loss = nn.functional.cross_entropy(logits, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step in (1, 10, 20, 30):
            acc = (logits.argmax(dim=1) == y).float().mean().item()
            print(f"Step {step:02d} | device={device} | loss={loss.item():.4f} | acc={acc:.2%}")


if __name__ == "__main__":
    main()
