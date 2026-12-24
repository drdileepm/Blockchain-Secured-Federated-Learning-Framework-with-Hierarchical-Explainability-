import math
from opacus.accountants import RDPAccountant


class AdaptiveDPAccountant:
    """
    Implements the round-dependent clipping/noise schedule:
      C_r     = C_0 * gamma^(floor(r / T_s))
      sigma_r = sigma_0 * sqrt(1 + beta * r / R)
    and tracks cumulative (epsilon, delta) across FL training + HierXAI queries via Opacus RDP.
    """

    def __init__(
        self,
        c0: float = 1.0,
        gamma: float = 0.95,
        t_s: int = 20,
        sigma0: float = 1.1,
        beta: float = 0.4,
        total_rounds: int = 100,
        sample_rate: float = 0.5,
        target_epsilon: float = 1.8,
        target_delta: float = 1e-5,
    ):
        self.c0 = c0
        self.gamma = gamma
        self.t_s = t_s
        self.sigma0 = sigma0
        self.beta = beta
        self.total_rounds = total_rounds
        self.sample_rate = sample_rate
        self.target_epsilon = target_epsilon
        self.target_delta = target_delta
        self.accountant = RDPAccountant()

    def get_schedule(self, round_idx: int):
        c_r = self.c0 * (self.gamma ** (round_idx // self.t_s))
        sigma_r = self.sigma0 * math.sqrt(1.0 + self.beta * (round_idx / self.total_rounds))
        return c_r, sigma_r

    def step_training(self, round_idx: int) -> float:
        _, sigma_r = self.get_schedule(round_idx)
        self.accountant.step(noise_multiplier=sigma_r, sample_rate=self.sample_rate)
        return self.get_epsilon()

    def step_xai(self, sigma_xai: float = 1.5, xai_sample_rate: float = 0.2) -> float:
        self.accountant.step(noise_multiplier=sigma_xai, sample_rate=xai_sample_rate)
        return self.get_epsilon()

    def get_epsilon(self) -> float:
        return self.accountant.get_epsilon(delta=self.target_delta)

    def budget_exceeded(self) -> bool:
        return self.get_epsilon() > self.target_epsilon
