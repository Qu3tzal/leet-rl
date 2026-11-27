import torch

# Dynamo specializes on the Python float epsilon as well as on the shapes (dynamic=False), so
# each (B, A, epsilon) of the tests compiles its own kernel: about 20 of them, more than the
# default limit of 8 recompilations, after which it would silently fall back to eager PyTorch.
torch._dynamo.config.recompile_limit = 64


# Run eagerly, this is five kernels: the argmax (which writes int64 indices), the comparison,
# an int64 copy of random_actions, the where, and the int32 copy into actions. torch.compile
# fuses all of it into a single kernel that reads every input once and stores the int32 actions
# directly: the copy_ is inside the compiled region, so Inductor writes into `actions` instead
# of returning a temporary to copy. What it cannot do is skip the Q-values of the rows that
# explore: a whole-tensor program has no way to say "do not load this row", so the argmax
# still reads all of q_values.
@torch.compile(dynamic=False)
def epsilon_greedy(q_values, uniforms, random_actions, actions, epsilon):
    greedy = q_values.argmax(dim=1).to(torch.int32)  # the first maximal index wins ties
    actions.copy_(torch.where(uniforms < epsilon, random_actions, greedy))


# q_values, uniforms, random_actions, actions are tensors on the GPU
def solve(
    q_values: torch.Tensor,
    uniforms: torch.Tensor,
    random_actions: torch.Tensor,
    actions: torch.Tensor,
    epsilon: float,
    B: int,
    A: int,
):
    epsilon_greedy(q_values, uniforms, random_actions, actions, epsilon)
