import numpy as np
import torch
from sklearn.metrics import normalized_mutual_info_score


def dirichlet_partition(labels: np.ndarray, num_clients: int = 6, alpha: float = 0.5, seed: int = 42):
    """Asymmetric Dirichlet non-IID partitioning across institutional nodes."""
    rng = np.random.default_rng(seed)
    classes = np.unique(labels)
    client_indices = [[] for _ in range(num_clients)]

    for c in classes:
        idx_c = np.where(labels == c)[0]
        rng.shuffle(idx_c)
        proportions = rng.dirichlet(np.repeat(alpha, num_clients))
        splits = (np.cumsum(proportions) * len(idx_c)).astype(int)[:-1]
        for client_id, split in enumerate(np.split(idx_c, splits)):
            client_indices[client_id].extend(split.tolist())

    return {i: np.array(idx) for i, idx in enumerate(client_indices)}


def build_nmi_adjacency(node_features: np.ndarray, tau_edge: float = 0.35, n_bins: int = 10) -> torch.Tensor:
    """
    Construct normalized adjacency matrix A_tilde using pairwise Normalized Mutual Information (NMI).
    node_features: shape (M, d_model)
    """
    m = node_features.shape[0]
    adj = np.zeros((m, m), dtype=np.float32)

    discretized = np.zeros_like(node_features, dtype=np.int32)
    for k in range(m):
        bins = np.linspace(node_features[k].min(), node_features[k].max() + 1e-6, n_bins)
        discretized[k] = np.digitize(node_features[k], bins)

    for k in range(m):
        adj[k, k] = 1.0
        for l in range(k + 1, m):
            nmi = normalized_mutual_info_score(discretized[k], discretized[l])
            if nmi >= tau_edge:
                adj[k, l] = nmi
                adj[l, k] = nmi

    deg = np.sum(adj, axis=1)
    d_inv_sqrt = np.diag(np.where(deg > 0, 1.0 / np.sqrt(deg), 0.0))
    a_norm = d_inv_sqrt @ adj @ d_inv_sqrt
    return torch.tensor(a_norm, dtype=torch.float32)
