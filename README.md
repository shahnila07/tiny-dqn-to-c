# tiny-dqn-to-c

Train a reinforcement learning agent in Python, then run it in plain C with 8 bit weights, and measure how many agents fit inside one game frame.

Games and XR apps must finish each frame in about 16.7 ms (60 FPS) or 11.1 ms (90 FPS in VR). Rendering, physics and audio take most of that. If learning agents are to be used in real games, they must be small, fast and run in the engine's own language. This project tests one path to get there:

1. Train a Deep Q Network (DQN) on CartPole with **numpy only**. The network, backpropagation and the Adam optimiser are written by hand.
2. Try to quantise the DQN to int8. **This fails**, and the project shows why.
3. Fix it with **policy distillation**: train a smaller student network to copy the DQN's decisions.
4. Export both networks to C headers and run them in a C program with no libraries.

## Results

Measured on a Windows laptop, compiled with clang 21 at `-O2`. Each version played 100 CartPole games in C (500 is the maximum score).

| Version | Size | Same action as DQN | Mean score (max 500) | Time per decision | Agents in 10% of a frame |
|---|---|---|---|---|---|
| DQN float32 (4-64-64-2) | 18.0 KB | 100.0% | 496.9 | 5.9 µs | about 285 |
| DQN int8 | 5.4 KB | 86.1% | **16.6** | 2.9 µs | (plays badly) |
| Student float32 (4-32-32-2) | 5.0 KB | 93.2% | **500.0** | 2.4 µs | about 690 |
| Student int8 | 1.7 KB | 92.4% | **487.8** | 1.3 µs | about 1290 |

Timing numbers change from run to run and from machine to machine. Run `policy_bench` yourself to get numbers for your computer. The full output is in `results/c_benchmark.txt`.

## What I learned

**Why the int8 DQN fails.** A DQN learns the value of each action. In CartPole both actions have almost the same value, for example 92.37 and 92.35. The choice depends only on the tiny difference (0.02). The rounding error from int8 weights is much bigger than that difference, so the quantised DQN picks the wrong action and the pole falls in about 17 steps. Quantising only some layers did not help: any int8 layer in the middle broke it.

**Why distillation fixes it.** The student is trained with cross entropy on the DQN's chosen action, not on the action values. Its outputs only need to say "left" or "right" with a clear margin, and that margin survives int8 rounding. The student is also 3.6 times smaller, and the int8 student is about 4.5 times faster than the original DQN.

**Inputs need care too.** The four CartPole inputs have very different ranges (cart position up to 2.4, pole angle around 0.01). One shared int8 scale for all inputs rounds the angle to zero. The first layer therefore uses float inputs with int8 weights, and the student folds input scaling into its first layer.

## How to run

You need Python 3 with numpy, and a C compiler (gcc, clang or MSVC).

```bash
python python/train_dqn.py      # about 4 minutes, saves models/dqn_cartpole.npz
python python/distill.py        # about 1 minute, saves models/student.npz
python python/export_to_c.py    # writes c/dqn_weights.h, c/student_weights.h, c/test_states.h
make bench                      # builds and runs the C benchmark
```

Without make: `cc -std=c99 -O2 c/policy_bench.c -o build/policy_bench -lm` and then `./build/policy_bench`.

The trained models and generated headers are included, so you can also run the C benchmark directly.

## Project structure

```
python/cartpole.py      CartPole physics in numpy
python/train_dqn.py     DQN with hand written MLP, Adam, replay buffer, target network, Double DQN target
python/distill.py       policy distillation into a smaller student
python/export_to_c.py   writes weights as float32 and per channel int8 C arrays
c/cartpole.h            the same CartPole physics in C
c/policy_bench.c        float32 and int8 inference, accuracy, game play and timing
results/                benchmark output and training curve
```

## Next steps

* Run the same benchmark on a phone and on a standalone VR headset.
* Use SIMD instructions for the int8 dot products.
* Move from CartPole to agents inside a game engine (Godot, C++ module).
* Quantisation aware training as another option to distillation.

## Related work

This project builds on my research on small on device reinforcement learning models for UAVs:
S. Rahim, L. Peng, "TinyFDRL-Enhanced Energy-Efficient Trajectory Design for Integrated Space-Air-Ground Networks," IEEE Internet of Things Journal, 2024.

## License

MIT. See `LICENSE`.
