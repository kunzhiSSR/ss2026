import argparse
import os
import time

import torch
import torch.nn as nn


def parse_args():
    parser = argparse.ArgumentParser(description="Run Appendix C CPU training timing reference.")
    parser.add_argument("--warmup_steps", type=int, default=10)
    parser.add_argument("--timed_steps", type=int, default=35)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--k", type=int, default=32)
    return parser.parse_args()


def build_model(k):
    return nn.Sequential(
        nn.Conv2d(3, k, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Conv2d(k, k, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2),
        nn.Conv2d(k, 2 * k, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Conv2d(2 * k, 2 * k, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2),
        nn.Conv2d(2 * k, 4 * k, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Conv2d(4 * k, 4 * k, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(4 * k, 2),
    )


def main():
    args = parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    torch.set_num_interop_threads(1)

    model = build_model(args.k)
    x = torch.randn(args.batch_size, 3, args.image_size, args.image_size)
    y = torch.randint(0, 2, (args.batch_size,))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    def train_steps(steps):
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

    train_steps(args.warmup_steps)
    start = time.perf_counter()
    train_steps(args.timed_steps)
    elapsed = time.perf_counter() - start

    print(f"elapsed_seconds={elapsed:.3f}")
    print(f"five_x_budget_seconds={elapsed * 5:.3f}")


if __name__ == "__main__":
    main()
