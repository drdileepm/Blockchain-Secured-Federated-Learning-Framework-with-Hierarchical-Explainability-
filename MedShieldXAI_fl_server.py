import numpy as np
import flwr as fl
from flwr.common import parameters_to_ndarrays
from privacy_accountant import AdaptiveDPAccountant


class MedShieldBFTStrategy(fl.server.strategy.FedAvg):
    """Flower v1.8 strategy enforcing coordinate-wise median pre-filtering and 2f+1 BFT quorum."""

    def __init__(self, f_byzantine: int = 1, accountant: AdaptiveDPAccountant = None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.quorum_size = 2 * f_byzantine + 1
        self.accountant = accountant or AdaptiveDPAccountant()

    def configure_fit(self, server_round, parameters, client_manager):
        c_r, sigma_r = self.accountant.get_schedule(server_round)
        instructions = super().configure_fit(server_round, parameters, client_manager)
        for _, fit_ins in instructions:
            fit_ins.config.update({"c_r": c_r, "sigma_r": sigma_r, "round": server_round})
        return instructions

    def aggregate_fit(self, server_round, results, failures):
        if len(results) < self.quorum_size:
            print(f"[Round {server_round}] Rejected: fewer than 2f+1={self.quorum_size} valid updates.")
            return None, {"status": "rejected_quorum"}

        client_ndarrays = [parameters_to_ndarrays(fit_res.parameters) for _, fit_res in results]
        flattened = np.stack([np.concatenate([arr.ravel() for arr in nds]) for nds in client_ndarrays], axis=0)
        g_med = np.median(flattened, axis=0)
        dists = np.linalg.norm(flattened - g_med, axis=1)
        tau_rob = np.percentile(dists, 75)

        clean_results = [res for res, d in zip(results, dists) if d <= tau_rob]
        if len(clean_results) < self.quorum_size:
            print(f"[Round {server_round}] Rejected after BFT filter: {len(clean_results)} < {self.quorum_size}.")
            return None, {"status": "rejected_bft"}

        aggregated_params, metrics = super().aggregate_fit(server_round, clean_results, failures)
        eps = self.accountant.step_training(server_round)
        metrics["epsilon"] = eps
        metrics["validated_nodes"] = len(clean_results)
        if self.accountant.budget_exceeded():
            print(f"[Round {server_round}] Privacy budget exceeded (eps={eps:.3f}). Halt recommended.")
        return aggregated_params, metrics


if __name__ == "__main__":
    accountant = AdaptiveDPAccountant(total_rounds=100, sample_rate=0.5, target_epsilon=1.8, target_delta=1e-5)
    strategy = MedShieldBFTStrategy(
        f_byzantine=1,
        accountant=accountant,
        fraction_fit=1.0,
        min_fit_clients=3,
        min_available_clients=3,
    )
    print("Starting MedShieldXAI Flower v1.8 BFT server on 0.0.0.0:8080 ...")
    fl.server.start_server(
        server_address="0.0.0.0:8080",
        config=fl.server.ServerConfig(num_rounds=100),
        strategy=strategy,
    )
