"""Policy distillation: train a small student network to copy the actions of
the trained DQN (the teacher).

Why: a DQN's two Q values are almost equal (for example 92.37 and 92.35),
and the action depends only on the tiny difference. int8 rounding error is
bigger than that difference, so a quantised DQN plays badly. The student is
trained only on the decision (cross entropy on the teacher's action), so its
outputs have a large margin and survive quantisation.

The student also normalises its inputs inside the first layer, so the four
state values have similar ranges.

Usage: python python/distill.py
Output: models/student.npz
"""
from pathlib import Path

import numpy as np

from cartpole import CartPole
from train_dqn import MLP

ROOT = Path(__file__).resolve().parent.parent
INPUT_SCALE = np.array([2.4, 3.0, 0.21, 3.5], np.float32)  # rough range of each state value
HIDDEN = 32


def teacher_forward(p, x):
    h = np.maximum(x @ p[0] + p[1], 0)
    h = np.maximum(h @ p[2] + p[3], 0)
    return h @ p[4] + p[5]


def collect_states(teacher, rng, n_policy=60_000, n_random=20_000):
    """States the teacher visits (with some random actions mixed in, so the
    student also sees how to recover from mistakes) plus random states."""
    env, states = CartPole(seed=101), []
    while len(states) < n_policy:
        s, done = env.reset(), False
        while not done and len(states) < n_policy:
            states.append(s)
            a = int(rng.integers(2)) if rng.random() < 0.2 else int(np.argmax(teacher_forward(teacher, s)))
            s, _, t, tr = env.step(a)
            done = t or tr
    rand = rng.uniform(-INPUT_SCALE, INPUT_SCALE, size=(n_random, 4)).astype(np.float32)
    return np.vstack([np.array(states, np.float32), rand])


def softmax_ce_grad(logits, labels):
    z = logits - logits.max(axis=1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=1, keepdims=True)
    loss = -np.log(p[np.arange(len(labels)), labels] + 1e-9).mean()
    p[np.arange(len(labels)), labels] -= 1
    return loss, p / len(labels)


def main(epochs=30, batch=256):
    rng = np.random.default_rng(0)
    m = np.load(ROOT / "models" / "dqn_cartpole.npz")
    teacher = [m[k] for k in ("w1", "b1", "w2", "b2", "w3", "b3")]

    X = collect_states(teacher, rng)
    y = np.argmax(teacher_forward(teacher, X), axis=1)
    Xn = X / INPUT_SCALE
    print(f"{len(X)} training states, {np.mean(y):.2f} share of action 1")

    student = MLP([4, HIDDEN, HIDDEN, 2], rng)
    for ep in range(epochs):
        order = rng.permutation(len(X))
        losses = []
        for i in range(0, len(X), batch):
            idx = order[i:i + batch]
            logits, acts = student.forward(Xn[idx], keep=True)
            loss, grad = softmax_ce_grad(logits, y[idx])
            student.adam_step(student.backward(acts, grad), lr=2e-3)
            losses.append(loss)
        acc = np.mean(np.argmax(student.forward(Xn), axis=1) == y)
        print(f"epoch {ep + 1:2d}  loss {np.mean(losses):.4f}  agreement with teacher {100 * acc:.2f}%")

    # fold the input scaling into the first layer, so the student takes raw states
    w1, b1, w2, b2, w3, b3 = student.params
    w1 = w1 / INPUT_SCALE[:, None]
    np.savez(ROOT / "models" / "student.npz", w1=w1, b1=b1, w2=w2, b2=b2, w3=w3, b3=b3)
    print("saved models/student.npz")


if __name__ == "__main__":
    main()
