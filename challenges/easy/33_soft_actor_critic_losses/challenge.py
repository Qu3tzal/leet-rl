import math
from typing import Any, Dict, List

import torch

from core.challenge_base import (
    Bernoulli,
    ChallengeBase,
    Empty,
    Normal,
    TensorSpec,
    Uniform,
    compare,
)

FLOAT_INPUTS = (
    "q1",
    "q2",
    "q1_next_target",
    "q2_next_target",
    "next_log_probs",
    "q1_pi",
    "q2_pi",
    "log_probs_pi",
    "rewards",
)
LOSSES = ("critic_loss", "actor_loss", "alpha_loss")


class Challenge(ChallengeBase):
    name = "Soft Actor-Critic Losses"
    tags = ["SAC"]
    # targets are elementwise: a handful of float32 roundings plus exp(log_alpha) (allowing for an
    # approximate exp good to ~1e-6 relative). Wherever a test's target can be near 0, the terms
    # stay below ~20, so the error stays under ~3e-6; the editorial solutions use at most 4% of
    # this tolerance over four seeds of every test.
    atol = 1e-5
    rtol = 1e-5
    # The losses are means over up to 8M terms, and the critic loss squares differences of nearly
    # equal float32 numbers: a TD error of 1 between Q-values of 100 is only good to ~2e-5 in
    # float32. rtol = 1e-4 accepts any blocked summation order (one float atomicAdd per block of
    # 32 to 8,192 terms uses under 3% of it at B = 4M), and the editorial solutions use under 1% of
    # it. Every wrong term, mask, factor or sign moves a loss by 1e-2 or more in the tests built to
    # catch it. The absolute floor is 1e-5, not 1e-4: losses below 1 are still means of
    # well-conditioned terms, accurate to ~1e-8 in float32 (the converged-critics test, whose
    # critic loss is 0.002), while an atol of 1e-4 would accept the cancelling expansion of the
    # squared error there in about a third of input draws.
    loss_rtol = 1e-4
    loss_atol = 1e-5

    def reference_impl(
        self,
        q1: torch.Tensor,
        q2: torch.Tensor,
        q1_next_target: torch.Tensor,
        q2_next_target: torch.Tensor,
        next_log_probs: torch.Tensor,
        q1_pi: torch.Tensor,
        q2_pi: torch.Tensor,
        log_probs_pi: torch.Tensor,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        log_alpha: torch.Tensor,
        targets: torch.Tensor,
        critic_loss: torch.Tensor,
        actor_loss: torch.Tensor,
        alpha_loss: torch.Tensor,
        target_entropy: float,
        gamma: float,
        B: int,
    ):
        vectors = (q1, q2, q1_next_target, q2_next_target, next_log_probs)
        vectors += (q1_pi, q2_pi, log_probs_pi, rewards, targets)
        for t in vectors:
            assert t.shape == (B,) and t.dtype == torch.float32
        for t in (log_alpha, critic_loss, actor_loss, alpha_loss):
            assert t.shape == (1,) and t.dtype == torch.float32
        assert dones.shape == (B,) and dones.dtype == torch.uint8

        # Every framework sees the scalars as float32, so the definition does too.
        gamma = float(torch.tensor(gamma, dtype=torch.float32))
        target_entropy = float(torch.tensor(target_entropy, dtype=torch.float32))
        # float64 throughout: the losses are long sums.
        alpha = log_alpha.double().exp()  # [1]

        # Soft Bellman target, computed without gradient in a real update: the target critics'
        # pessimistic value of s' plus the entropy bonus of the policy's next action a'.
        soft_next_value = torch.minimum(q1_next_target.double(), q2_next_target.double())
        soft_next_value -= alpha * next_log_probs.double()
        y = rewards.double() + gamma * (1.0 - dones.double()) * soft_next_value
        targets.copy_(y)

        # Both critics regress onto the same target (CleanRL: the sum of the two MSEs).
        critic_loss.copy_(((q1.double() - y) ** 2).mean() + ((q2.double() - y) ** 2).mean())

        # The actor maximizes the pessimistic Q-value of its own reparameterized action plus
        # alpha times its entropy (alpha is a constant here).
        min_q_pi = torch.minimum(q1_pi.double(), q2_pi.double())
        actor_loss.copy_((alpha * log_probs_pi.double() - min_q_pi).mean())

        # Temperature loss as in CleanRL (and the paper): alpha itself multiplies the detached
        # (log pi + target_entropy).
        alpha_loss.copy_((-alpha * (log_probs_pi.double() + target_entropy)).mean())

    def get_solve_signature(self) -> Dict[str, tuple]:
        return {
            **{name: ("float32*", "in") for name in FLOAT_INPUTS},
            "dones": ("uint8*", "in"),
            "log_alpha": ("float32*", "in"),
            "targets": ("float32*", "out"),
            **{name: ("float32*", "out") for name in LOSSES},
            "target_entropy": ("float", "in"),
            "gamma": ("float", "in"),
            "B": ("int", "in"),
        }

    def check(self, test, got, expected):
        # The default comparison, with each output's own tolerance (see above).
        for name, e in expected.items():
            if name in LOSSES:
                error = compare(name, got[name], e, self.loss_atol, self.loss_rtol)
            else:
                error = compare(name, got[name], e, self.atol, self.rtol)
            if error:
                return error
        return None

    def _test(
        self,
        B,
        log_alpha=-1.5,
        target_entropy=-6.0,
        gamma=0.99,
        p_done=0.05,
        q_dist=(0.0, 3.0),
        log_prob_dist=(0.0, 3.0),
        reward_dist=(0.0, 1.0),
        **given,
    ):
        """Random inputs by default: every Q-value vector (critics, target critics, critics at
        the policy's action) ~ N(q_dist), both log-prob vectors ~ N(log_prob_dist), rewards ~
        N(reward_dist), dones ~ Bernoulli(p_done). Any input can instead be given explicitly, as a
        list, a tensor or a lazy spec."""
        test = {}
        for name in (*FLOAT_INPUTS, "dones"):
            v = given.pop(name, None)
            if v is None and name == "dones":
                v = Bernoulli((B,), p_done)
            elif v is None:
                dist = q_dist
                dist = log_prob_dist if "log_prob" in name else dist
                dist = reward_dist if name == "rewards" else dist
                v = Normal((B,), *dist)
            elif not isinstance(v, TensorSpec):
                dtype = torch.uint8 if name == "dones" else torch.float32
                v = torch.as_tensor(v, dtype=dtype).to(self.device)
            test[name] = v
        assert not given, f"unknown inputs {sorted(given)}"
        test["log_alpha"] = torch.tensor([log_alpha], dtype=torch.float32, device=self.device)
        test["targets"] = Empty((B,))
        for name in LOSSES:
            test[name] = Empty((1,))
        test.update(target_entropy=target_entropy, gamma=gamma, B=B)
        return test

    def generate_example_test(self) -> Dict[str, Any]:
        return self._test(
            4,
            log_alpha=math.log(0.5),
            target_entropy=-1.0,
            gamma=0.5,
            q1=[2.0, 0.0, -1.0, 1.5],
            q2=[3.0, 0.5, -2.0, 1.0],
            q1_next_target=[2.0, 1.0, 5.0, -1.0],
            q2_next_target=[3.0, 0.0, 4.0, -2.0],
            next_log_probs=[-2.0, 1.0, 0.5, 0.0],
            q1_pi=[1.0, 2.0, -0.5, 0.0],
            q2_pi=[1.5, 1.0, -1.0, 0.5],
            log_probs_pi=[-1.0, 0.5, 1.5, -3.0],
            rewards=[1.0, 0.5, -1.0, 2.0],
            dones=[0, 0, 1, 0],
        )

    def _twin_gap_test(self, B):
        """The two critics disagree by +-5 in alternating rows, so a correct min takes q1 in
        half of the rows and q2 in the other half, both for the targets and for the actor."""
        i = torch.arange(B, device=self.device, dtype=torch.float32)
        sign = 1.0 - 2.0 * (i % 2)  # +1, -1, +1, ...
        base = torch.sin(i)  # deterministic, varied
        return self._test(
            B,
            log_alpha=-1.0,
            target_entropy=-3.0,
            gamma=0.9,
            q1_next_target=base + 5.0 * sign,
            q2_next_target=base - 5.0 * sign,
            q1_pi=torch.cos(i) - 5.0 * sign,
            q2_pi=torch.cos(i) + 5.0 * sign,
            dones=[0] * B,
        )

    def _converged_critics_test(self, B):
        """Late in training: Q-values near 95 and both critics within ~0.05 of their targets, so
        the critic loss (~0.002) is tiny next to Q^2 (~9,000). Deterministic, like the twin-gap
        test, because the critics are built from the targets."""
        i = torch.arange(B, device=self.device, dtype=torch.float64)
        q1_next = (94.0 + 3.0 * torch.sin(i)).float()
        q2_next = (q1_next + 0.5 * torch.cos(1.3 * i)).float()
        next_log_probs = (2.0 * torch.sin(0.7 * i)).float()
        rewards = (1.0 + 0.5 * torch.cos(0.9 * i)).float()
        dones = (torch.arange(B, device=self.device) % 97 == 0).to(torch.uint8)
        log_alpha, gamma = -3.0, 0.99
        # The targets as the reference computes them (float64), then critics close to them.
        soft_value = torch.minimum(q1_next, q2_next).double()
        soft_value -= math.exp(log_alpha) * next_log_probs.double()
        y = rewards.double() + gamma * (1.0 - dones.double()) * soft_value
        return self._test(
            B,
            log_alpha=log_alpha,
            gamma=gamma,
            q_dist=(94.0, 1.0),
            q1=(y + 0.05 * torch.sin(2.1 * i)).float(),
            q2=(y - 0.04 * torch.cos(1.7 * i)).float(),
            q1_next_target=q1_next,
            q2_next_target=q2_next,
            next_log_probs=next_log_probs,
            rewards=rewards,
            dones=dones,
        )

    def generate_functional_test(self) -> List[Dict[str, Any]]:
        tests = []
        # Hand-checked (and float64 NumPy-checked) example: targets [2.5, 0.25, -1, 1],
        # critic_loss 0.46875, actor_loss -0.5, alpha_loss 0.75.
        tests.append(self.generate_example_test())
        # B = 1 with alpha = e and a positive log-prob (a density above 1). Independently
        # checked: targets [6.1464536], critic_loss 43.679063, actor_loss 5.1865637,
        # alpha_loss -2.7182818 (the SB3 form -log_alpha * (...) would give -1). With gamma
        # rounded to float32, as the reference does, the first two become 6.1464535, 43.679060.
        one = dict(q1=[1.0], q2=[2.0], q1_pi=[0.5], q2_pi=[0.25], log_probs_pi=[2.0])
        one.update(q1_next_target=[3.0], q2_next_target=[5.0], next_log_probs=[-1.0])
        tests.append(
            self._test(1, log_alpha=1.0, target_entropy=-1.0, gamma=0.9, rewards=[1.0], **one)
        )
        # The same transition, terminal, with a large next value and entropy bonus: the target
        # must be exactly the reward. Catches a missing done mask, and a mask (or discount) that
        # covers min(Q') but leaves the -alpha * log pi(a'|s') term outside.
        one.update(q1_next_target=[100.0], q2_next_target=[90.0], next_log_probs=[-50.0])
        tests.append(
            self._test(
                1, log_alpha=1.0, target_entropy=-1.0, gamma=0.9, rewards=[1.0], dones=[1], **one
            )
        )
        # Every transition terminal: no bootstrapping anywhere, yet terminal transitions still
        # count in all three losses (catches masking the losses instead of the bootstrap).
        tests.append(self._test(1000, p_done=1.0, log_alpha=0.5, log_prob_dist=(-2.0, 3.0)))
        # The critics disagree in both directions: catches max instead of min, a single critic,
        # or their average, in the targets and in the actor loss.
        tests.append(self._twin_gap_test(64))
        # alpha very small (4.5e-5): almost no entropy bonus. log_alpha = -10 tells exp(log_alpha)
        # apart from log_alpha, and the SB3 temperature loss from CleanRL's.
        tests.append(self._test(777, log_alpha=-10.0, target_entropy=-6.0))
        # alpha large (20.1) with positive log-probs (narrow policies, densities above 1): the
        # entropy terms dominate, and the targets stay far from 0.
        tests.append(
            self._test(
                513,
                log_alpha=3.0,
                target_entropy=-1.0,
                q_dist=(0.0, 1.0),
                next_log_probs=Uniform((513,), 1.0, 3.0),
                log_probs_pi=Uniform((513,), 0.5, 2.5),
            )
        )
        # Negative log-probs only (wide, high-entropy policies early in training), alpha = 1.6.
        tests.append(
            self._test(
                300,
                log_alpha=0.5,
                target_entropy=-2.0,
                next_log_probs=Uniform((300,), -8.0, -1.0),
                log_probs_pi=Uniform((300,), -8.0, -1.0),
            )
        )
        # gamma = 0: the target is the reward, whatever comes next.
        tests.append(self._test(100, gamma=0.0, log_alpha=0.25))
        # gamma = 1: no discount (the entropy term is discounted too, so gamma != 1 elsewhere
        # catches a target that forgets to discount it).
        tests.append(self._test(100, gamma=1.0, log_alpha=-0.5, p_done=0.2))
        # All zeros with alpha = 1: targets and the critic and actor losses are 0, and the
        # temperature loss is -target_entropy = 6.
        zeros = {name: [0.0] * 32 for name in FLOAT_INPUTS}
        tests.append(self._test(32, log_alpha=0.0, dones=[0] * 32, **zeros))
        # Negative rewards and Q-values (a Pendulum-like task).
        tests.append(
            self._test(1025, q_dist=(-50.0, 10.0), reward_dist=(-5.0, 2.0), log_alpha=-2.0)
        )
        # Realistic SAC minibatches (CleanRL uses 256): Q-values around 50, alpha ~ 0.14.
        realistic = dict(log_alpha=-2.0, q_dist=(50.0, 5.0), reward_dist=(1.0, 0.5), p_done=0.01)
        tests.append(self._test(256, log_prob_dist=(-3.0, 1.5), **realistic))
        tests.append(self._test(1024, log_prob_dist=(2.0, 2.0), **realistic))
        # Converged critics: Q ~ 95, TD errors ~ 0.05, critic loss 0.002. Catches the one-pass
        # expansion mean(q^2) - 2 mean(q y) + mean(y^2) of the squared error: its float32 terms
        # near 9,000 are multiples of ~1e-3, so it misses by 1e-4 or more (correct float32: 1e-8).
        tests.append(self._converged_critics_test(10_007))
        # Non-power-of-two sizes: tails of blocks, and many blocks' partial sums to combine.
        tests.append(self._test(4097))
        tests.append(self._test(1_000_003, p_done=0.02))
        return tests

    def generate_performance_test(self) -> Dict[str, Any]:
        return self._test(4_194_304)
