import os
import torch
from torch import nn
from tqdm.auto import tqdm
from typing import Optional, Callable


class EarlyStopping:
    """Implements Early Stopping and model saving"""
    def __init__(self, patience=5, min_delta=1e-5, path="checkpoint.pth", verbose=False):
        self.path = path
        self.verbose = verbose
        self.patience = patience
        self.min_delta = min_delta

        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss, model):
        if self.best_loss is None:
            self.save_checkpoint(val_loss, model)
            self.best_loss = val_loss
        elif self.best_loss - val_loss > self.min_delta:
            self.save_checkpoint(val_loss, model)
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1

            if self.counter >= self.patience:
                self.early_stop = True

    def save_checkpoint(self, val_loss, model):
        if self.verbose and self.best_loss is not None:
            print(f"Validation loss decreased ({self.best_loss:.4f} -> {val_loss:.4f}). Saving the model state dict...")
        torch.save(model.state_dict(), self.path)


def train_step(model: nn.Module,
               train_dataloader: torch.utils.data.DataLoader,
               loss_fn: nn.Module,
               optimizer: torch.optim.Optimizer,
               scaler: torch.amp.GradScaler,
               device: torch.device,
               adv: bool = False,
               attack_fn: Optional[Callable] = None):
    """Runs model training for one epoch"""
    model.train()

    running_loss = 0
    correct = total = 0

    for batch, (X, y) in enumerate(train_dataloader):
        X, y = X.to(device), y.to(device)

        optimizer.zero_grad(set_to_none=True)

        if adv:
            model.eval()
            X_adv = attack_fn(model, X, y, loss_fn).to(device)
            X = X_adv.detach()
            model.train()

        if scaler:
            with torch.amp.autocast(device_type=device.type):
                y_pred = model(X)
                loss = loss_fn(y_pred, y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            y_pred = model(X)
            loss = loss_fn(y_pred, y)
            loss.backward()
            optimizer.step()

        running_loss += loss.item() * y.size(0)
        preds = torch.argmax(y_pred, dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)

    average_loss = running_loss / total
    average_accuracy = correct / total
    return average_loss, average_accuracy

def validation_step(model: nn.Module,
                    val_dataloader: torch.utils.data.DataLoader,
                    loss_fn: nn.Module,
                    use_amp: bool,
                    device: torch.device,
                    adv: bool = False,
                    attack_fn: Optional[Callable] = None):
    """Runs model evaluation loop for one epoch"""
    model.eval()

    running_loss = 0
    correct = total = 0

    for batch, (X, y) in enumerate(val_dataloader):
        X, y = X.to(device), y.to(device)

        if adv:
                X_adv = attack_fn(model, X, y, loss_fn)
                X = X_adv.detach()
        
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            with torch.no_grad():
                y_preds = model(X)
                loss = loss_fn(y_preds, y)
        
        running_loss += loss.item() * y.size(0)
        preds = torch.argmax(y_preds, dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)
    
    average_loss = running_loss / total
    average_accuracy = correct / total
    return average_loss, average_accuracy

def checkpoint(model: nn.Module,
               optimizer: torch.optim.Optimizer,
               scheduler,
               scaler,
               epoch: int,
               model_save_path: str):
    payload = {}
    payload["epoch"] = epoch
    payload["model_state_dict"] = model.state_dict()

    if scaler: payload["scaler_state_dict"] = scaler.state_dict()
    if optimizer: payload["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler: payload["scheduler_state_dict"] = scheduler.state_dict()

    torch.save(payload, model_save_path)

def train_model(model: nn.Module,
                train_dataloader: torch.utils.data.DataLoader,
                val_dataloader: torch.utils.data.DataLoader,
                loss_fn: nn.Module,
                optimizer: torch.optim.Optimizer,
                epochs: int = 50,
                use_amp: bool = False,
                use_early_stopping: bool = False,
                checkpoint_frequency: int = 10,
                model_save_dir: str = "Models",
                adversarial: bool = False,
                attack_fn: Optional[Callable] = None):
    """Trains the given model over the given data set"""
    if adversarial and attack_fn is None:
        raise AttributeError(f"Please pass an attack function when doing adversarial training")
    
    if adversarial:
        # Turn off amp for adversarial training
        use_amp = False

    # Directory and path setup
    os.makedirs(model_save_dir, exist_ok=True)
    checkpoint_path = os.path.join(model_save_dir, "checkpoint.pth")
    early_stopping_path = os.path.join(model_save_dir, "early_stopping.pth")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # AMP and scaler setup
    use_amp = use_amp and device.type == "cuda"
    scaler = torch.amp.GradScaler() if use_amp else None
    early_stop = EarlyStopping(path=early_stopping_path) if use_early_stopping else None
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=5)

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": []
    }

    model.to(device)

    with tqdm(total=epochs, desc="Training", position=0, leave=True, dynamic_ncols=True) as pbar:
        for epoch in range(1, epochs + 1):
            train_loss, train_accuracy = train_step(model=model,
                                                    train_dataloader=train_dataloader,
                                                    loss_fn=loss_fn,
                                                    optimizer=optimizer,
                                                    scaler=scaler,
                                                    device=device,
                                                    adv=adversarial,
                                                    attack_fn=attack_fn)

            val_loss, val_accuracy = validation_step(model=model,
                                                     val_dataloader=val_dataloader,
                                                     loss_fn=loss_fn,
                                                     use_amp=use_amp,
                                                     device=device,
                                                     adv=adversarial,
                                                     attack_fn=attack_fn)

            pbar.update(1)
            epoch_summary = f"Training [{epoch}/{epochs}] | Train loss: {train_loss:.4f} | Train accuracy: {train_accuracy:.2%}" \
                            f" | Validation loss {val_loss:.4f} | Validation accuracy: {val_accuracy:.2%}"
            
            pbar.clear()
            pbar.write(epoch_summary)
            pbar.refresh()

            scheduler.step(val_loss)

            if use_early_stopping:
                early_stop(val_loss, model)

                if early_stop.early_stop:
                    pbar.write("Early stopping")

                    # Load best weights
                    model.load_state_dict(torch.load(early_stop.path, map_location=device))
                    break

            if epoch % checkpoint_frequency == 0:
                checkpoint(model, optimizer, scheduler, scaler, epoch, checkpoint_path)

            history["train_loss"].append(train_loss)
            history["train_accuracy"].append(train_accuracy)
            history["val_loss"].append(val_loss)
            history["val_accuracy"].append(val_accuracy)

    return history
