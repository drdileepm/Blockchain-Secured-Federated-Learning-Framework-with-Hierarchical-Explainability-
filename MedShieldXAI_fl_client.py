import copy
import hashlib
import flwr as fl
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from model import MedShieldBackbone


class MedShieldClient(fl.client.NumPyClient):
    def __init__(self, cid: str, model: MedShieldBackbone, train_loader: DataLoader, val_loader: DataLoader,
                 mu: float = 0.01, lr: float = 1e-3, local_epochs: int = 5, device: str = "cpu"):
        self.cid = cid
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.mu = mu
        self.lr = lr
        self.local_epochs = local_epochs
        self.device = device
        self.criterion = nn.CrossEntropyLoss()

    def get_parameters(self, config):
        return [val.cpu().numpy() for _, val in self.model.state_dict().items()]

    def set_parameters(self, parameters):
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = {k: torch.tensor(v, device=self.device) for k, v in params_dict}
        self.model.load_state_dict(state_dict, strict=True)

    def fit(self, parameters, config):
        self.set_parameters(parameters)
        global_model = copy.deepcopy(self.model)
        for p in global_model.parameters():
            p.requires_grad = False

        c_r = float(config.get("c_r", 1.0))
        sigma_r = float(config.get("sigma_r", 1.1))
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        self.model.train()

        for _ in range(self.local_epochs):
            for h, a_norm, y in self.train_loader:
                h, a_norm, y = h.to(self.device), a_norm.to(self.device), y.to(self.device)
                optimizer.zero_grad()
                logits = self.model(h, a_norm)
                loss = self.criterion(logits, y)
                prox = sum(((p - gp) ** 2).sum() for p, gp in zip(self.model.parameters(), global_model.parameters()))
                loss = loss + 0.5 * self.mu * prox
                loss.backward()
                optimizer.step()

        deltas = []
        hasher = hashlib.sha256()
        for p, gp in zip(self.model.parameters(), global_model.parameters()):
            g_i = (p.detach() - gp.detach())
            norm = torch.norm(g_i, p=2).item()
            g_clipped = g_i / max(1.0, norm / c_r)
            noise = torch.normal(0.0, sigma_r * c_r, size=g_clipped.shape, device=self.device)
            g_dp = (g_clipped + noise).cpu().numpy()
            hasher.update(g_dp.tobytes())
            deltas.append(g_dp)

        update_hash = hasher.hexdigest()
        updated_params = [gp.cpu().numpy() + d for gp, d in zip(global_model.parameters(), deltas)]
        return updated_params, len(self.train_loader.dataset), {"cid": self.cid, "sha256": update_hash}

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        self.model.eval()
        loss_total, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for h, a_norm, y in self.val_loader:
                h, a_norm, y = h.to(self.device), a_norm.to(self.device), y.to(self.device)
                logits = self.model(h, a_norm)
                loss_total += self.criterion(logits, y).item() * y.size(0)
                correct += (logits.argmax(dim=1) == y).sum().item()
                total += y.size(0)
        return loss_total / max(1, total), total, {"accuracy": correct / max(1, total)}
