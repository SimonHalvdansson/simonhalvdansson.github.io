"""Monte Carlo policy iteration on point returns, using the actual JS game.

Run from the source directory with Python, NumPy, CPU PyTorch and Node.
A training run only replaces the shipped weights once all rounds succeed.
"""
from pathlib import Path
import json
import subprocess
import numpy as np
import torch
from torch import nn

torch.set_num_threads(3)
torch.manual_seed(317)
root = Path(__file__).resolve().parents[1]
target = root / 'src/weights.js'
candidate = root / 'training/candidate.json'
replay = []
FEATURES = 16
PER_ROUND = 3400
ROUNDS = 5


def fit(examples):
    split = int(.92 * len(examples))
    # Withhold the last segment before augmentation to keep reflected
    # examples out of the validation set. x reflection also swaps shot lanes.
    fit_rows = examples[:split]
    mirror = fit_rows.clone()
    mirror[:, [0, 2, 5, 7, 11]] *= -1
    actions = torch.tensor([0, 3, 2, 1, 6, 5, 4, 9, 8, 7])
    mirror[:, FEATURES] = actions[fit_rows[:, FEATURES].long()].float()
    fit_rows = torch.cat((fit_rows, mirror))

    net = nn.Sequential(nn.Linear(FEATURES, 48), nn.Tanh(),
                        nn.Linear(48, 32), nn.Tanh(), nn.Linear(32, 10))
    optim = torch.optim.AdamW(net.parameters(), lr=.0035)

    def mse(x):
        prediction = net(x[:, :FEATURES]).gather(1, x[:, FEATURES].long()[:, None])
        return ((prediction[:, 0] - x[:, FEATURES + 1]) ** 2).mean()

    best = float("inf")
    for j in range(21):
        for ids in torch.randperm(len(fit_rows)).split(2048):
            loss = mse(fit_rows[ids])
            optim.zero_grad()
            loss.backward()
            optim.step()
        with torch.no_grad():
            val = mse(examples[split:]).item()
            if val < best:
                best = val
                weights = [dict(w=layer.weight.tolist(), b=layer.bias.tolist())
                           for layer in net if isinstance(layer, nn.Linear)]
                candidate.write_text(json.dumps(weights, separators=(',', ':')))
    return best


if __name__ == '__main__':
    for iteration in range(ROUNDS):
        subprocess.run(['node', 'training/rollout.mjs', str(PER_ROUND), str(iteration)],
                       cwd=root, check=True)
        data = np.fromfile(root / 'training/rollouts.bin', np.float32).reshape(-1, FEATURES + 2)
        replay.append(torch.from_numpy(data))
        replay = replay[-3:]
        best = fit(torch.cat(replay))
        print('Round', iteration + 1, 'held-out return MSE', best, flush=True)
    target.write_text('export default ' + candidate.read_text() + '\n')

