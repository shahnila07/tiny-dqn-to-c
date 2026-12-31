"""Train a small DQN agent on CartPole using only numpy.

The network, the backward pass and the Adam optimiser are written by hand,
so every step of the learning is visible and nothing depends on a large
deep learning framework.

Usage: python python/train_dqn.py [--seed 0] [--max-steps 150000]
Output: models/dqn_cartpole.npz and results/training_curve.csv
"""
import argparse
import csv
from collections import deque
from pathlib import Path

import numpy as np

from cartpole import CartPole

ROOT = Path(__file__).resolve().parent.parent
HIDDEN = 64


class MLP:
    """4 -> 64 -> 64 -> 2 network with ReLU, trained with Adam."""

    def __init__(self, sizes, rng):
        self.params = []
        for n_in, n_out in zip(sizes[:-1], sizes[1:]):
            w = rng.normal(0, np.sqrt(2.0 / n_in), size=(n_in, n_out)).astype(np.float32)
            b = np.zeros(n_out, dtype=np.float32)
            self.params += [w, b]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def forward(self, x, keep=False):
        acts = [x]
        n_layers = len(self.params) // 2
        for i in range(n_layers):
            w, b = self.params[2 * i], self.params[2 * i + 1]
            x = x @ w + b
            if i < n_layers - 1:
                x = np.maximum(x, 0)
            acts.append(x)
        return (x, acts) if keep else x

    def backward(self, acts, grad_out):
        grads = [None] * len(self.params)
        n_layers = len(self.params) // 2
        g = grad_out
        for i in reversed(range(n_layers)):
            grads[2 * i] = acts[i].T @ g
            grads[2 * i + 1] = g.sum(axis=0)
            if i > 0:
                g = (g @ self.params[2 * i].T) * (acts[i] > 0)
        return grads

    def adam_step(self, grads, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.t += 1
        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            m *= b1
            m += (1 - b1) * g
            v *= b2
            v += (1 - b2) * g * g
            m_hat = m / (1 - b1**self.t)
            v_hat = v / (1 - b2**self.t)
            p -= lr * m_hat / (np.sqrt(v_hat) + eps)

    def copy_from(self, other):
        for p, q in zip(self.params, other.params):
            p[...] = q


def evaluate(net, episodes=10, seed=12345):
    env = CartPole(seed)
    lengths = []
    for _ in range(episodes):
        s, done, n = env.reset(), False, 0
        while not done:
            a = int(np.argmax(net.forward(s[None])[0]))
            s, _, term, trunc = env.step(a)
            done = term or trunc
            n += 1
        lengths.append(n)
    return float(np.mean(lengths))


def train(seed, max_steps, gamma=0.99, batch=64, buffer_size=50_000, target_every=500,
          warmup=1000, eps_decay_steps=20_000):
    rng = np.random.default_rng(seed)
    env = CartPole(seed)
    net = MLP([4, HIDDEN, HIDDEN, 2], rng)
    target = MLP([4, HIDDEN, HIDDEN, 2], rng)
    target.copy_from(net)

    S = np.zeros((buffer_size, 4), np.float32)
    A = np.zeros(buffer_size, np.int64)
    R = np.zeros(buffer_size, np.float32)
    S2 = np.zeros((buffer_size, 4), np.float32)
    D = np.zeros(buffer_size, np.float32)
    size = ptr = 0

    curve, recent = [], deque(maxlen=20)
    best_eval, best_params = -1.0, None
    s, ep_len, episode = env.reset(), 0, 0

    for step in range(1, max_steps + 1):
        eps = max(0.02, 1.0 - step / eps_decay_steps)
        a = int(rng.integers(2)) if rng.random() < eps else int(np.argmax(net.forward(s[None])[0]))
        s2, r, term, trunc = env.step(a)
        S[ptr], A[ptr], R[ptr], S2[ptr], D[ptr] = s, a, r, s2, float(term)
        ptr = (ptr + 1) % buffer_size
        size = min(size + 1, buffer_size)
        s = s2
        ep_len += 1

        if term or trunc:
            episode += 1
            recent.append(ep_len)
            s, ep_len = env.reset(), 0

            if episode % 10 == 0:
                score = evaluate(net)
                curve.append((step, episode, float(np.mean(recent)), score))
                print(f"step {step:7d}  episode {episode:4d}  train {np.mean(recent):6.1f}  eval {score:6.1f}")
                if score > best_eval:
                    best_eval = score
                    best_params = [p.copy() for p in net.params]
                if score >= 500 and evaluate(net, episodes=50, seed=999) >= 495:
                    print("solved")
                    break

        if size >= warmup:
            idx = rng.integers(size, size=batch)
            q, acts = net.forward(S[idx], keep=True)
            # Double DQN target: the online net picks the action, the target net scores it
            a_next = np.argmax(net.forward(S2[idx]), axis=1)
            q_next = target.forward(S2[idx])[np.arange(batch), a_next]
            y = R[idx] + gamma * (1 - D[idx]) * q_next
            err = q[np.arange(batch), A[idx]] - y
            grad = np.zeros_like(q)
            grad[np.arange(batch), A[idx]] = np.clip(err, -1, 1) / batch  # Huber loss gradient
            net.adam_step(net.backward(acts, grad))

        if step % target_every == 0:
            target.copy_from(net)

    if best_params is not None and evaluate(net, 50, 999) < 495:
        net.params = best_params
    return net, curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=150_000)
    args = ap.parse_args()

    net, curve = train(args.seed, args.max_steps)
    final = evaluate(net, episodes=100, seed=2024)
    print(f"final mean episode length over 100 test games: {final:.1f} (max 500)")

    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "results").mkdir(exist_ok=True)
    names = {f"w{i // 2 + 1}" if i % 2 == 0 else f"b{i // 2 + 1}": p for i, p in enumerate(net.params)}
    np.savez(ROOT / "models" / "dqn_cartpole.npz", **names)
    with open(ROOT / "results" / "training_curve.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "episode", "train_mean_len", "eval_mean_len"])
        w.writerows(curve)
    print("saved models/dqn_cartpole.npz")


if __name__ == "__main__":
    main()
