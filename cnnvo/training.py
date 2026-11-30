"""Training and evaluation loops, checkpoints, and metrics."""
import glob
import os

import torch

from .data import ANG, LIN
from .model import Net, prep


def train_one_epoch(net, loader, criterion, optimizer, device):
    """One pass over loader; returns the mean training loss per sample."""
    net.train()
    total = 0.0
    for x, y in loader:
        x, y = prep(x, device), y.to(device)
        optimizer.zero_grad()
        loss = criterion(net(x), y)
        loss.backward()
        optimizer.step()
        total += loss.item() * x.size(0)
    return total / len(loader.dataset)


@torch.no_grad()
def evaluate(net, loader, criterion, device, y_mean, y_std):
    """
    Loss on normalized targets, plus errors in original units (using the train statistics y_mean, y_std).

    Returns (loss, mae, rmse, mae_axis, preds_raw, targets_raw). Translational and rotational displacement have
    different units, so mae and rmse are dicts with one value for each ("lin", "ang").
    """
    net.eval()
    total, preds, targets = 0.0, [], []
    for x, y in loader:
        x, y = prep(x, device), y.to(device)
        out = net(x)
        total += criterion(out, y).item() * x.size(0)
        preds.append(out.cpu())
        targets.append(y.cpu())
    preds, targets = torch.cat(preds), torch.cat(targets)
    preds_raw = preds * y_std + y_mean
    targets_raw = targets * y_std + y_mean
    err = preds_raw - targets_raw
    mae = {"lin": err[:, LIN].abs().mean().item(), "ang": err[:, ANG].abs().mean().item()}
    rmse = {"lin": err[:, LIN].pow(2).mean().sqrt().item(), "ang": err[:, ANG].pow(2).mean().sqrt().item()}
    mae_axis = err.abs().mean(dim=0)                # one per target axis
    return total / len(loader.dataset), mae, rmse, mae_axis, preds_raw, targets_raw


def save_checkpoint(path, epoch, net, optimizer, scheduler, y_mean, y_std, split_kwargs):
    torch.save({
        "epoch": epoch,
        "model_state": net.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        # needed to turn predictions back into m and rad
        "y_mean_train": y_mean.tolist(),
        "y_std_train": y_std.tolist(),
        # needed to rebuild the same inputs and the same network
        "config": {
            "net_kwargs": net.kwargs,
            "sensor_size": (180, 180, 2),
            "split": split_kwargs,
            "target": "6dofdisp",
        },
    }, path)


def latest_checkpoint(root="checkpoints"):
    """Last epoch of the latest run (run folders and epoch files sort by name = by time)."""
    latest_run = sorted(glob.glob(os.path.join(root, "*", "")))[-1]
    return sorted(glob.glob(os.path.join(latest_run, "epoch_*.pt")))[-1]


def load_checkpoint(path, device):
    """The network of a checkpoint in eval mode, its train target statistics, and the raw checkpoint dict."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = Net(**ckpt["config"]["net_kwargs"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    y_mean, y_std = torch.tensor(ckpt["y_mean_train"]), torch.tensor(ckpt["y_std_train"])
    return model, y_mean, y_std, ckpt


@torch.no_grad()
def predict(model, loader, device, y_mean, y_std):
    """Predictions in original units, in loader order."""
    preds = torch.cat([model(prep(x, device)).cpu() for x, _ in loader])
    return (preds * y_std + y_mean).numpy()


def r2(pred, true):
    """Coefficient of determination per axis: 1 - SS_res / SS_tot."""
    return 1 - ((true - pred) ** 2).sum(axis=0) / ((true - true.mean(axis=0)) ** 2).sum(axis=0)
