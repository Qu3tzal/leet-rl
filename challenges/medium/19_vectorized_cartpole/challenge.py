import math
from typing import Any, Dict, List, Optional

import torch

from core.challenge_base import ChallengeBase, Empty, Integers, TensorSpec, Uniform

# Gymnasium CartPole-v1 (gymnasium/envs/classic_control/cartpole.py), "euler" integrator.
GRAVITY = 9.8
MASSCART = 1.0
MASSPOLE = 0.1
TOTAL_MASS = MASSPOLE + MASSCART
LENGTH = 0.5  # half the pole's length
POLEMASS_LENGTH = MASSPOLE * LENGTH
FORCE_MAG = 10.0
TAU = 0.02  # seconds per step
X_THRESHOLD = 2.4
THETA_THRESHOLD = 12 * 2 * math.pi / 360  # 12 degrees, in radians

# The next positions are x + TAU * x_dot and theta + TAU * theta_dot: one multiply-add, so a
# float32 solution lands within ~3e-7 of the exact value (a few ulps of 2.4). An environment whose
# exact next |x| or |theta| is within THRESHOLD_EPS of its threshold may be reported either way.
THRESHOLD_EPS = 1e-5

# Bounds of a reachable current state: never past a threshold (it would have been reset).
STATE_HIGH = [X_THRESHOLD, 5.0, 0.2094, 5.0]
# Velocities typical of CartPole rollouts, for the realistic tests.
TYPICAL_HIGH = [X_THRESHOLD, 2.0, 0.2094, 2.5]


class CartPoleStates(TensorSpec):
    """[N, 4] float32 states, column k uniform in [low[k], high[k])."""

    def __init__(self, n, high, low=None):
        super().__init__((n, 4))
        self.high = high
        self.low = [-h for h in high] if low is None else low

    def materialize(self, device):
        low = torch.tensor(self.low, device=device)
        high = torch.tensor(self.high, device=device)
        return low + (high - low) * torch.rand(self.shape, device=device)


def next_state(state: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    """One CartPole step in float64, exactly as Gymnasium writes it."""
    x, x_dot, theta, theta_dot = state.double().unbind(1)
    force = torch.where(actions == 1, FORCE_MAG, -FORCE_MAG).double()
    costheta, sintheta = torch.cos(theta), torch.sin(theta)
    temp = (force + POLEMASS_LENGTH * theta_dot**2 * sintheta) / TOTAL_MASS
    thetaacc = (GRAVITY * sintheta - costheta * temp) / (
        LENGTH * (4.0 / 3.0 - MASSPOLE * costheta**2 / TOTAL_MASS)
    )
    xacc = temp - POLEMASS_LENGTH * thetaacc * costheta / TOTAL_MASS
    # Euler: the positions advance with the OLD velocities.
    return torch.stack(
        [x + TAU * x_dot, x_dot + TAU * xacc, theta + TAU * theta_dot, theta_dot + TAU * thetaacc],
        dim=1,
    )


class Challenge(ChallengeBase):
    name = "Vectorized CartPole Step"
    tags = ["Environments"]
    # Elementwise float32 math on O(1) values: one step (a sine, a cosine, one division) is a few
    # ulps away from the float64 reference, ~1e-6 at |v| <= 5. Integer and flag outputs are exact.
    atol = 1e-5
    rtol = 1e-5

    def reference_impl(
        self,
        state: torch.Tensor,
        steps: torch.Tensor,
        actions: torch.Tensor,
        reset_states: torch.Tensor,
        final_state: torch.Tensor,
        rewards: torch.Tensor,
        terminated: torch.Tensor,
        truncated: torch.Tensor,
        max_steps: int,
        N: int,
    ):
        assert state.shape == reset_states.shape == final_state.shape == (N, 4)
        for t in (steps, actions, rewards, terminated, truncated):
            assert t.shape == (N,)
        assert state.dtype == reset_states.dtype == final_state.dtype == torch.float32
        assert steps.dtype == actions.dtype == torch.int32
        assert rewards.dtype == torch.float32
        assert terminated.dtype == truncated.dtype == torch.uint8

        nxt = next_state(state, actions)
        term = (nxt[:, 0].abs() > X_THRESHOLD) | (nxt[:, 2].abs() > THETA_THRESHOLD)
        # A time limit only truncates an episode that did not terminate on the same step.
        trunc = ~term & (steps + 1 >= max_steps)
        done = term | trunc
        final_state.copy_(nxt)
        rewards.fill_(1.0)
        terminated.copy_(term)
        truncated.copy_(trunc)
        # Same-step autoreset: finished environments start their next episode right away.
        state.copy_(torch.where(done[:, None], reset_states, final_state))
        steps.copy_(torch.where(done, 0, steps + 1))

    def get_solve_signature(self) -> Dict[str, tuple]:
        return {
            "state": ("float32*", "inout"),
            "steps": ("int32*", "inout"),
            "actions": ("int32*", "in"),
            "reset_states": ("float32*", "in"),
            "final_state": ("float32*", "out"),
            "rewards": ("float32*", "out"),
            "terminated": ("uint8*", "out"),
            "truncated": ("uint8*", "out"),
            "max_steps": ("int", "in"),
            "N": ("int", "in"),
        }

    def check(
        self, test: Dict[str, Any], got: Dict[str, Any], expected: Dict[str, torch.Tensor]
    ) -> Optional[str]:
        # Termination is a threshold test, so an environment whose exact next position is within
        # THRESHOLD_EPS of a threshold may legitimately go either way in float32. There we accept
        # the solution's flag, provided truncated, state and steps follow from it.
        N, term = test["N"], got.get("terminated")
        if torch.is_tensor(term) and term.numel() == N:
            s = test["state"].double()
            x1 = (s[:, 0] + TAU * s[:, 1]).abs()
            theta1 = (s[:, 2] + TAU * s[:, 3]).abs()
            surely = (x1 > X_THRESHOLD + THRESHOLD_EPS) | (theta1 > THETA_THRESHOLD + THRESHOLD_EPS)
            maybe = (x1 > X_THRESHOLD - THRESHOLD_EPS) | (theta1 > THETA_THRESHOLD - THRESHOLD_EPS)
            g = term.reshape(N).to(device=s.device, dtype=torch.int32)
            take = maybe & ~surely & ((g == 0) | (g == 1))
            if take.any():
                steps = test["steps"]
                t = torch.where(take, g, expected["terminated"].int()).bool()
                trunc = ~t & (steps + 1 >= test["max_steps"])
                done = t | trunc
                expected = dict(expected)
                expected["terminated"] = t.to(torch.uint8)
                expected["truncated"] = trunc.to(torch.uint8)
                expected["state"] = torch.where(
                    done[:, None], test["reset_states"], expected["final_state"]
                )
                expected["steps"] = torch.where(done, 0, steps + 1)
        return super().check(test, got, expected)

    def _test(
        self,
        N,
        max_steps=500,
        state=None,
        steps=None,
        actions=None,
        reset_states=None,
        high=TYPICAL_HIGH,
        low=None,
    ):
        def given(x, dtype=torch.float32):
            if isinstance(x, TensorSpec):
                return x
            return torch.tensor(x, device=self.device, dtype=dtype)

        return {
            "state": CartPoleStates(N, high, low) if state is None else given(state),
            "steps": Integers((N,), 0, max_steps) if steps is None else given(steps, torch.int32),
            "actions": Integers((N,), 0, 2) if actions is None else given(actions, torch.int32),
            "reset_states": (
                Uniform((N, 4), -0.05, 0.05) if reset_states is None else given(reset_states)
            ),
            "final_state": Empty((N, 4)),
            "rewards": Empty((N,)),
            "terminated": Empty((N,), "uint8"),
            "truncated": Empty((N,), "uint8"),
            "max_steps": max_steps,
            "N": N,
        }

    def generate_example_test(self) -> Dict[str, Any]:
        return self._test(
            4,
            state=[
                [0.0, 0.0, 0.0, 0.0],
                [0.1, 0.5, 0.2, 1.0],
                [-1.0, -0.5, -0.05, 0.3],
                [-2.39, -1.0, 0.0, 0.0],
            ],
            steps=[0, 41, 499, 499],
            actions=[1, 0, 1, 0],
            reset_states=[
                [0.01, -0.02, 0.03, -0.04],
                [-0.01, 0.02, -0.03, 0.04],
                [0.02, 0.01, -0.02, -0.01],
                [-0.03, 0.03, 0.01, 0.02],
            ],
        )

    def generate_functional_test(self) -> List[Dict[str, Any]]:
        tests = []
        # The example, checked against Gymnasium 1.3's CartPoleEnv + TimeLimit: final_state
        # [[0, 0.195122, 0, -0.292683], [0.11, 0.302849, 0.22, 1.348241],
        #  [-1.01, -0.304202, -0.044, -0.008023], [-2.41, -1.195122, 0, 0.292683]],
        # terminated [0, 1, 0, 1], truncated [0, 0, 1, 0], steps [1, 0, 0, 0]. Rows 0 and 3 are
        # exact by hand: with theta = 0, tau * xacc = +-8/41 and tau * thetaacc = -+12/41.
        tests.append(self.generate_example_test())
        # One environment, mid-episode, nothing ends.
        tests.append(self._test(1, state=[[0.03, -0.2, 0.01, 0.4]], steps=[7], actions=[1]))
        # max_steps = 1: every episode is truncated after its first step (and must be reset).
        tests.append(
            self._test(
                1,
                max_steps=1,
                state=[[-0.04, 0.3, -0.02, -0.1]],
                steps=[0],
                actions=[0],
                reset_states=[[0.01, 0.02, 0.03, 0.04]],
            )
        )
        # Each threshold, both signs, both actions, with near misses that stay inside. Catches a
        # one-sided test (x > 2.4 but not x < -2.4), forgetting theta, a threshold in degrees,
        # and testing the current state instead of the next one (rows 12-13 start on a threshold
        # but move inward).
        tests.append(
            self._test(
                16,
                state=[
                    [2.39, 1.0, 0.0, 0.0],  # x' = 2.41: terminated
                    [2.395, 0.5, 0.05, -0.3],  # x' = 2.405: terminated
                    [-2.39, -1.0, 0.0, 0.0],  # x' = -2.41: terminated
                    [-2.38, -1.5, -0.05, 0.2],  # x' = -2.41: terminated
                    [0.0, 0.0, 0.2, 1.0],  # theta' = 0.22: terminated
                    [0.5, -0.3, 0.205, 0.5],  # theta' = 0.215: terminated
                    [0.0, 0.0, -0.2, -1.0],  # theta' = -0.22: terminated
                    [-0.5, 0.3, -0.2, -0.8],  # theta' = -0.216: terminated
                    [2.38, 0.5, 0.0, 0.0],  # x' = 2.39: inside
                    [-2.38, -0.5, 0.0, 0.0],  # x' = -2.39: inside
                    [0.0, 0.0, 0.2, 0.4],  # theta' = 0.208: inside
                    [0.0, 0.0, -0.2, -0.4],  # theta' = -0.208: inside
                    [2.4, -1.0, 0.0, 0.0],  # x' = 2.38: inside
                    [0.0, 0.0, -0.2094, 1.0],  # theta' = -0.1894: inside
                    [2.39, 1.0, 0.2, 1.0],  # both thresholds: terminated
                    [-1.0, 0.5, 0.1, -0.5],  # an ordinary step
                ],
                steps=[3, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150],
                actions=[1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0],
            )
        )
        # The angle threshold to full precision: theta' = +-0.20941 lies past the rounded 0.2094
        # but 2.9e-5 inside 12 degrees (0.20943951), and +-0.20947 lies 3.0e-5 past it, both
        # outside the 1e-5 band where either flag is accepted. Catches a rounded threshold (0.2094,
        # 0.21) instead of 12 * 2 * pi / 360, which random states only hit by luck.
        tests.append(
            self._test(
                4,
                state=[
                    [0.0, 0.0, 0.19941, 0.5],  # theta' = 0.20941: inside
                    [0.0, 0.0, -0.19941, -0.5],  # theta' = -0.20941: inside
                    [0.0, 0.0, 0.19947, 0.5],  # theta' = 0.20947: terminated
                    [0.0, 0.0, -0.19947, -0.5],  # theta' = -0.20947: terminated
                ],
                steps=[5, 6, 7, 8],
                actions=[0, 1, 1, 0],
            )
        )
        # Episodes one step short of, and exactly reaching, max_steps. Catches comparing steps
        # (not steps + 1) with max_steps, and the opposite off-by-one.
        tests.append(
            self._test(
                6,
                state=[[0.0, 0.1, 0.0, -0.1]] * 6,
                steps=[498, 499, 499, 0, 250, 497],
                actions=[1, 0, 1, 0, 1, 0],
            )
        )
        # Terminated and truncated on the same step: terminated wins, truncated = 0. Catches
        # Gymnasium's raw TimeLimit flag (truncated whenever steps + 1 >= max_steps).
        tests.append(
            self._test(
                4,
                max_steps=200,
                state=[
                    [2.39, 1.0, 0.0, 0.0],
                    [0.0, 0.0, -0.2, -1.0],
                    [0.5, 0.0, 0.05, 0.0],
                    [-2.39, -1.0, 0.0, 0.0],
                ],
                steps=[199, 199, 199, 198],
                actions=[1, 0, 1, 0],
            )
        )
        # All zeros: the pushes alone move the cart, nothing ends.
        tests.append(
            self._test(
                64,
                state=[[0.0] * 4] * 64,
                steps=[0] * 64,
                actions=[n % 2 for n in range(64)],
                reset_states=[[0.0] * 4] * 64,
            )
        )
        # Every component negative: the cart and pole leave through the negative thresholds.
        tests.append(self._test(512, high=[0.0] * 4, low=[-h for h in STATE_HIGH]))
        # max_steps = 1 for everyone: every environment resets, either way. Catches resetting
        # only terminated environments.
        tests.append(self._test(2000, max_steps=1, high=STATE_HIGH))
        # Short episodes and fast states: many of both kinds of endings, plus block tails.
        tests.append(self._test(1000, max_steps=5, high=STATE_HIGH))
        # A long time limit: large step counters near the boundary.
        tests.append(self._test(3000, max_steps=100_000, steps=Integers((3000,), 99_990, 100_000)))
        # Non-power-of-two size with realistic states.
        tests.append(self._test(4097))
        # A realistic batch of environments.
        tests.append(self._test(65_536))
        return tests

    def generate_performance_test(self) -> Dict[str, Any]:
        return self._test(4_194_304)
