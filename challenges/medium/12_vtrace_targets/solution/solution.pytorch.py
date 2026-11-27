import torch


# behaviour_log_probs, target_log_probs, rewards, values, bootstrap_value, dones, vs, pg_advantages are tensors on the GPU
def solve(
    behaviour_log_probs: torch.Tensor,
    target_log_probs: torch.Tensor,
    rewards: torch.Tensor,
    values: torch.Tensor,
    bootstrap_value: torch.Tensor,
    dones: torch.Tensor,
    vs: torch.Tensor,
    pg_advantages: torch.Tensor,
    gamma: float,
    rho_bar: float,
    c_bar: float,
    lam: float,
    T: int,
    N: int,
):
    # The parallel part: importance weights, discounts and TD errors for all T x N steps at once.
    ratio = torch.sub(target_log_probs, behaviour_log_probs).exp_()
    rho = torch.clamp(ratio, max=rho_bar)
    discount = dones.float().mul_(-gamma).add_(gamma)  # gamma * (1 - done)
    next_values = torch.cat([values[1:], bootstrap_value[None]])
    td = pg_advantages  # td_t = r_t + discount_t V(x_{t+1}) - V(x_t), kept in the output buffer
    torch.addcmul(rewards, discount, next_values, out=td).sub_(values)
    acc = vs  # A_t = vs_t - V(x_t), built in place in the output buffer
    torch.mul(rho, td, out=acc)
    coef = ratio.clamp_(max=c_bar).mul_(discount).mul_(lam)  # discount_t * c_t

    # The sequential part: A_t = rho_t td_t + discount_t c_t A_{t+1}, one fused kernel per step.
    for t in range(T - 2, -1, -1):
        acc[t].addcmul_(coef[t], acc[t + 1])

    # pg_t = rho_t (td_t + discount_t A_{t+1}), with A_T = 0. Read A before turning it into vs.
    td[:-1].addcmul_(discount[:-1], acc[1:])
    td.mul_(rho)
    acc.add_(values)
