"""Training and evaluation helpers; PyTorch is optional for labeling CI."""

import copy
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 - seed legacy NumPy consumers
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def loader(dataset, device, batch_size=128, shuffle=False):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )


def train(
    model,
    train_loader,
    val_loader,
    device,
    checkpoint,
    max_epochs=30,
    patience=5,
    learning_rate=1e-5,
    gradient_clip=1.0,
    min_delta=1e-6,
):
    optimizer = torch.optim.RMSprop(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()
    best = float("inf")
    state = None
    stale = 0
    history = []
    for epoch in range(max_epochs):
        losses = []
        for batches, training in ((train_loader, True), (val_loader, False)):
            model.train(training)
            total = 0.0
            count = 0
            with torch.set_grad_enabled(training):
                for xp, xc, y in batches:
                    xp, xc, y = (v.to(device) for v in (xp, xc, y))
                    if training:
                        optimizer.zero_grad(set_to_none=True)
                    loss = criterion(model(xp, xc), y)
                    if not torch.isfinite(loss):
                        raise ValueError("Nonfinite loss")
                    if training:
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
                        optimizer.step()
                    total += loss.item() * len(y)
                    count += len(y)
            if not count:
                raise ValueError("Empty training or validation split")
            losses.append(total / count)
        history.append(
            {"epoch": epoch + 1, "train_loss": losses[0], "val_loss": losses[1]}
        )
        print(history[-1], flush=True)
        if losses[1] < best - min_delta:
            best = losses[1]
            state = copy.deepcopy(model.state_dict())
            torch.save(state, checkpoint)
            stale = 0
        else:
            stale += 1
        if stale >= patience:
            break
    if state is None:
        raise ValueError("No valid checkpoint")
    model.load_state_dict(state)
    return history


def predict(model, batches, device, target_scaler):
    model.eval()
    predictions = []
    with torch.no_grad():
        for xp, xc, _ in batches:
            predictions.append(model(xp.to(device), xc.to(device)).cpu().numpy())
    if not predictions:
        return np.empty(0)
    return target_scaler.inverse_transform(
        np.concatenate(predictions).reshape(-1, 1)
    ).ravel()


def metrics(actual, predicted):
    error = actual - predicted
    if not len(error) or not np.isfinite(error).all():
        raise ValueError("Empty or nonfinite evaluation")
    return {
        "n": len(error),
        "mae_kw": float(np.abs(error).mean()),
        "rmse_kw": float(np.sqrt(np.mean(error**2))),
        "bias_kw": float(error.mean()),
    }
