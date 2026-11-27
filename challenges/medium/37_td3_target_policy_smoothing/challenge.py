import math
from typing import Any, Dict, List

import torch

from core.challenge_base import Bernoulli, ChallengeBase, Constant, Empty, Normal, Uniform

NETS = ("actor", "q1", "q2")


class Challenge(ChallengeBase):
    name = "TD3 Target Policy Smoothing"
    tags = ["TD3", "DDPG"]
    # The reference is float32: no sum is long (at most S + D <= 80 and H <= 512 terms) and every
    # operation is continuous (relu, clip, min), so no output can flip on rounding. The error is
    # dominated by each implementation's own float32 rounding, and a float64 reference would not
    # shrink it. Worst case, the |Q| ~ 200 test: over 5 seeds of every test, the fused CUDA
    # kernel, torch.compile, split-weight GEMMs and a float64 truth all stay within
    # 0.23 x (1e-4 + 1e-4 |target|) of this reference. Every bug the tests target (a missing
    # clip, the wrong critic, a dropped mask, swapped weight rows) is off by >= 1e-2, and TF32
    # matmuls fail 12 of the 17 functional tests.
    atol = 1e-4
    rtol = 1e-4

    def reference_impl(
        self,
        next_states: torch.Tensor,
        noise: torch.Tensor,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        actor_w1: torch.Tensor,
        actor_b1: torch.Tensor,
        actor_w2: torch.Tensor,
        actor_b2: torch.Tensor,
        q1_w1: torch.Tensor,
        q1_b1: torch.Tensor,
        q1_w2: torch.Tensor,
        q1_b2: torch.Tensor,
        q2_w1: torch.Tensor,
        q2_b1: torch.Tensor,
        q2_w2: torch.Tensor,
        q2_b2: torch.Tensor,
        targets: torch.Tensor,
        noise_clip: float,
        max_action: float,
        gamma: float,
        B: int,
        S: int,
        D: int,
        H: int,
    ):
        assert next_states.shape == (B, S) and noise.shape == (B, D)
        assert rewards.shape == dones.shape == targets.shape == (B,)
        assert actor_w1.shape == (S, H) and actor_b1.shape == (H,)
        assert actor_w2.shape == (H, D) and actor_b2.shape == (D,)
        for w1, b1, w2, b2 in ((q1_w1, q1_b1, q1_w2, q1_b2), (q2_w1, q2_b1, q2_w2, q2_b2)):
            assert w1.shape == (S + D, H) and b1.shape == w2.shape == (H,) and b2.shape == (1,)
        floats = (next_states, noise, rewards, targets, actor_w1, actor_b1, actor_w2, actor_b2)
        floats += (q1_w1, q1_b1, q1_w2, q1_b2, q2_w1, q2_b1, q2_w2, q2_b2)
        assert all(t.dtype == torch.float32 for t in floats)
        assert dones.dtype == torch.uint8
        assert noise_clip >= 0 and max_action > 0

        # The target actor: mu'(s') = max_action * tanh(relu(s' W1 + b1) W2 + b2).
        hidden = torch.relu(next_states @ actor_w1 + actor_b1)
        mu = max_action * torch.tanh(hidden @ actor_w2 + actor_b2)
        # Target policy smoothing: clipped noise, then the action is clipped back into the box.
        next_actions = (mu + noise.clamp(-noise_clip, noise_clip)).clamp(-max_action, max_action)
        # Both target critics read the concatenation [s', a'].
        x = torch.cat([next_states, next_actions], dim=1)
        q1 = torch.relu(x @ q1_w1 + q1_b1) @ q1_w2 + q1_b2
        q2 = torch.relu(x @ q2_w1 + q2_b1) @ q2_w2 + q2_b2
        # Clipped double Q-learning: bootstrap from the smaller of the two estimates.
        not_done = 1.0 - dones.float()
        targets.copy_(rewards + gamma * not_done * torch.minimum(q1, q2))

    def get_solve_signature(self) -> Dict[str, tuple]:
        signature = {
            "next_states": ("float32*", "in"),
            "noise": ("float32*", "in"),
            "rewards": ("float32*", "in"),
            "dones": ("uint8*", "in"),
        }
        for net in NETS:
            for p in ("w1", "b1", "w2", "b2"):
                signature[f"{net}_{p}"] = ("float32*", "in")
        signature["targets"] = ("float32*", "out")
        for scalar in ("noise_clip", "max_action", "gamma"):
            signature[scalar] = ("float", "in")
        for size in ("B", "S", "D", "H"):
            signature[size] = ("int", "in")
        return signature

    def _test(
        self,
        B,
        S,
        D,
        H,
        noise_clip=0.5,
        max_action=1.0,
        gamma=0.99,
        noise_std=None,
        p_done=0.05,
        actor_out_scale=1.0,
        critic_out_scale=1.0,
        **overrides,
    ):
        """Random networks initialized like torch.nn.Linear (uniform in +-1/sqrt(fan_in)).
        `actor_out_scale` scales the actor's output layer (large values saturate the tanh) and
        `critic_out_scale` the critics' output layers (Q-values of realistic magnitude)."""

        def linear(fan_in, shape, scale=1.0):
            k = scale / math.sqrt(fan_in)
            return Uniform(shape, -k, k)

        test = {
            "next_states": Normal((B, S)),
            "noise": Normal((B, D), std=0.2 * max_action if noise_std is None else noise_std),
            "rewards": Normal((B,)),
            "dones": Bernoulli((B,), p_done),
            "actor_w1": linear(S, (S, H)),
            "actor_b1": linear(S, (H,)),
            "actor_w2": linear(H, (H, D), actor_out_scale),
            "actor_b2": linear(H, (D,), actor_out_scale),
        }
        for q in ("q1", "q2"):
            test[f"{q}_w1"] = linear(S + D, (S + D, H))
            test[f"{q}_b1"] = linear(S + D, (H,))
            test[f"{q}_w2"] = linear(H, (H,), critic_out_scale)
            test[f"{q}_b2"] = linear(H, (1,), critic_out_scale)
        test.update(
            targets=Empty((B,)),
            noise_clip=noise_clip,
            max_action=max_action,
            gamma=gamma,
            B=B,
            S=S,
            D=D,
            H=H,
        )
        for name, value in overrides.items():
            assert name in test, name
            if isinstance(value, list):
                dtype = torch.uint8 if name == "dones" else torch.float32
                value = torch.tensor(value, device=self.device, dtype=dtype)
            test[name] = value
        return test

    def generate_example_test(self) -> Dict[str, Any]:
        return self._test(
            4,
            2,
            1,
            2,
            noise_clip=0.5,
            max_action=2.0,
            gamma=0.9,
            next_states=[[1.0, 1.0], [3.0, 0.0], [0.0, 3.0], [2.0, 2.0]],
            noise=[[0.25], [1.5], [3.0], [-0.75]],
            rewards=[1.0, 0.5, -1.0, 2.0],
            dones=[0, 0, 0, 1],
            actor_w1=[[1.0, 0.0], [0.0, 1.0]],
            actor_b1=[0.0, 0.0],
            actor_w2=[[4.0], [-4.0]],
            actor_b2=[0.0],
            q1_w1=[[1.0, 0.0], [0.0, 1.0], [1.0, -1.0]],
            q1_b1=[0.0, 0.0],
            q1_w2=[1.0, 1.0],
            q1_b2=[0.0],
            q2_w1=[[0.0, 1.0], [0.0, 1.0], [1.0, 0.0]],
            q2_b1=[1.0, 0.0],
            q2_w2=[2.0, 1.0],
            q2_b2=[-1.0],
        )

    def generate_functional_test(self) -> List[Dict[str, Any]]:
        tests = []
        # Hand-checked example: targets [2.8, 5.0, 0.8, 2.0]. Row 1 saturates the actor and is
        # clipped to max_action, row 2's noise is clipped to noise_clip, row 3 is terminal, and
        # the minimum picks critic 1 in rows 0-1 and critic 2 in row 2.
        tests.append(self.generate_example_test())
        # Minimal sizes: one transition, one state feature, one action, one hidden unit.
        tests.append(self._test(1, 1, 1, 1))
        # Noise far beyond the clip (std 1 vs noise_clip 0.2): catches a missing noise clip, and
        # clipping mu + noise to +-noise_clip instead of clipping the noise alone.
        tests.append(self._test(300, 8, 4, 32, noise_clip=0.2, noise_std=1.0))
        # noise_clip = 0 switches smoothing off: a' = mu'(s') whatever the noise.
        tests.append(self._test(200, 6, 2, 16, noise_clip=0.0, noise_std=1.0))
        # A saturated actor (|pre-tanh| > 5 for ~45% of the actions) plus noise pushes mu + noise
        # beyond +-max_action for ~40% of them: catches a missing final clamp, clamping to +-1
        # instead of +-max_action, and forgetting to scale tanh by max_action.
        tests.append(
            self._test(
                512, 11, 3, 64, noise_clip=1.0, max_action=2.5, noise_std=0.6, actor_out_scale=30.0
            )
        )
        # Half the transitions are terminal, |Q| up to ~50: catches a missing or inverted mask.
        tests.append(self._test(400, 17, 6, 64, p_done=0.5, critic_out_scale=100.0))
        # Every transition terminal: the targets are exactly the rewards.
        tests.append(self._test(64, 5, 2, 16, p_done=1.0))
        # gamma = 0 (no bootstrap) and gamma = 1 (undiscounted) endpoints.
        tests.append(self._test(128, 9, 3, 24, gamma=0.0))
        tests.append(self._test(128, 9, 3, 24, gamma=1.0, critic_out_scale=10.0))
        # Critic 1 is offset far above critic 2, so the minimum is always critic 2: catches
        # bootstrapping from critic 1 alone (the "single critic" DDPG target).
        tests.append(self._test(256, 12, 4, 48, q1_b2=Constant((1,), 5.0)))
        # Independent critics of the same scale (zero output biases) disagree row by row: the
        # minimum picks critic 1 in ~58% of the rows and critic 2 in the rest. Catches the
        # maximum instead of the minimum, critic 2 alone, and mixing up the critics' parameters.
        tests.append(
            self._test(
                512,
                12,
                4,
                48,
                critic_out_scale=20.0,
                q1_b2=Constant((1,), 0.0),
                q2_b2=Constant((1,), 0.0),
            )
        )
        # All-zero states and noise (the hidden layers see only their biases) with negative
        # rewards.
        tests.append(
            self._test(
                96,
                7,
                3,
                20,
                next_states=Constant((96, 7), 0.0),
                noise=Constant((96, 3), 0.0),
                rewards=Normal((96,), mean=-10.0),
            )
        )
        # Pendulum-sized (S = 3, D = 1, max_action = 2) with large, unnormalized states.
        tests.append(
            self._test(512, 3, 1, 64, max_action=2.0, next_states=Normal((512, 3), std=8.0))
        )
        # Non-power-of-two sizes leave tails in every dimension (rows, state, action, hidden).
        tests.append(self._test(1000, 11, 3, 37, critic_out_scale=10.0))
        # The largest networks allowed: S = 64, D = 16, H = 512.
        tests.append(self._test(257, 64, 16, 512, critic_out_scale=10.0))
        # A realistic TD3 minibatch (HalfCheetah sizes, CleanRL widths).
        tests.append(self._test(256, 17, 6, 256))
        # A large batch with realistic Q-values (|Q| up to ~200, rewards ~ 5): Ant sizes.
        tests.append(
            self._test(
                10007,
                27,
                8,
                256,
                critic_out_scale=200.0,
                rewards=Normal((10007,), mean=5.0),
            )
        )
        return tests

    def generate_performance_test(self) -> Dict[str, Any]:
        return self._test(65536, 17, 6, 256, p_done=0.01)
