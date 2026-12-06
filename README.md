# CPEN 502 · Backpropagation and reinforcement learning

The three experiments progress from learning XOR with backpropagation to learning a Robocode policy from discrete states, then approximating action values with a neural network. Run each command from its corresponding directory.

| Part | Experiment | Starting point |
|---|---|---|
| [Part 1](part1/) | Compare online and batch learning on binary and bipolar XOR | [XOR notebook](part1/CPEN502_Part1a_Step_by_Step.ipynb) or `python backprop_xor.py` |
| [Part 2](part2/README.md) | Train a lookup table against SpinBot using Q-learning or SARSA | [PowerShell instructions](part2/TESTING_STEPS_zh_TW.md) or `python analyze.py` for saved battles |
| [Part 3](part3/README.md) | Pretrain a neural Q-function on Part 2 values and evaluate online learning and replay | `python verify_results.py --results results`, then `python analyze.py --results results` |

Part 1’s Python script uses NumPy and Matplotlib. For Parts 2 and 3, install NumPy, pandas and Matplotlib to analyze the included measurements. Running new battles requires Classic Robocode 1.9.5.6 and a Java 17 JDK. Each Robocode experiment keeps its own source, models and results alongside its scripts.
