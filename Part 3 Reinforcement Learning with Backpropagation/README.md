# Part 3 · Reinforcement learning with backpropagation

A neural network estimates action values for a Classic Robocode agent fighting `sample.SpinBot`. The agent uses the same six actions and rewards as the Part 2 lookup-table agent and learns from continuous state features. Run the following commands in PowerShell from this Part 3 directory. A short local path such as `C:\CPEN502_Part3` is convenient on Windows.

## 1. Set up the environment

Use Python 3.11 or later. To run new battles, install Classic Robocode 1.9.5.6 and a JDK 17. The commands below assume Eclipse Temurin and a Robocode installation in `C:\robocode`. Adjust the paths for your installation.

```powershell
$env:ROBOCODE_HOME = "C:\robocode"
$jdk17 = Get-ChildItem "C:\Program Files\Eclipse Adoptium" -Directory -Filter "jdk-17*" | Select-Object -First 1
if (-not $jdk17) { throw "JDK 17 was not found. Check its installation path." }
$env:JAVA_HOME = $jdk17.FullName
$env:Path = "$env:JAVA_HOME\bin;$env:Path"
java -version
javac -version
Test-Path "$env:ROBOCODE_HOME\libs\robocode.jar"
python -m pip install numpy pandas matplotlib
```

Both Java version commands should report 17 and the JAR check should return `True`. The supplied battles were recorded on Linux with OpenJDK 21.0.13 and ECJ 3.37.0 targeting Java 17. JVM scheduling and skipped turns can affect win rates even with the same seeds. To analyze the supplied results, install the Python dependencies and go directly to section 6.

## 2. Build and test the agent

```powershell
python build.py --home "$env:ROBOCODE_HOME"
```

A successful build ends with `BUILD AND CHECKS PASSED`. The checks cover numerical gradients for all parameters, feature continuity, terminal targets, replay capacity and update counts, learning, weight and momentum persistence, and rejection of corrupt models. The build writes robot classes to `classes/` and the battle controller to `runner/`. Online experiments use a separate engine workspace.

## 3. Run a short battle test

Use the supplied `models/pretrained.nn` checkpoint for a first run.

```powershell
python run_online.py --home "$env:ROBOCODE_HOME" --rounds 20 --evaluation 10 --seeds 1 --output smoke
```

Each of nine conditions runs 20 training rounds and 10 evaluation rounds. Another 10 rounds evaluate the frozen pretrained model, bringing the total to 280. Look for `DONE` and the results in `smoke/`. Evaluation must record zero updates. The runner checks that weights and momentum remain byte-identical to their pre-evaluation values.

## 4. Reproduce offline training from the Part 2 lookup table

Run this step in a separate working copy if you want to keep the supplied offline outputs and model. It updates `offline/` and `models/pretrained.nn`.

```powershell
python run_offline.py --home "$env:ROBOCODE_HOME" --epochs 400
```

`prepare_data.py` exports 987 visited state-action values from `q_dense_e01_seed0.lut`. The split groups actions by state, yielding 675 training, 155 validation and 157 test samples. Unvisited entries are omitted.

The search covers 16, 32 and 64 hidden units, learning rates of 0.001, 0.01 and 0.05, and momentum of 0 or 0.9. Three seeds per combination give 54 trials of up to 400 epochs. Each trial keeps the checkpoint with the lowest validation RMSE. Mean validation RMSE across seeds selects the configuration, and its median-performing seed supplies the final model. The test split is reserved for evaluation. Divergent runs are recorded with `best_epoch=-1` and infinite validation RMSE.

Inspect `offline/grid.csv`, `offline/curves.csv`, `offline/selected.csv` and `offline/predictions.csv` for the trial results.

## 5. Run the full online experiment

Use a fresh output directory to keep the supplied results available.

```powershell
python run_online.py --home "$env:ROBOCODE_HOME" --rounds 600 --evaluation 200 --seeds 3 --output my_results
```

The nine conditions compare pretrained and random initialization, discount factors of 0, 0.5, 0.9, 0.95 and 0.99, and replay capacities of 1, 4, 16 and 32. Across three seeds, the design yields 21,600 training and evaluation rounds plus 600 frozen-reference rounds, for 22,200 rounds in total.

Training uses epsilon 0.1. Evaluation uses epsilon 0 and disables learning. Each condition starts from its assigned initial weights and retains its network and replay buffer across its own 600 training rounds.

To resume, rerun the same command. Completed phases are skipped. Incomplete training restarts from its assigned initialization, and a missing evaluation can run from the saved training checkpoint. The runner allows three attempts by default and archives diagnostics under the output directory. Choose a new output directory when changing the round counts, seeds or pretrained model.

## 6. Verify results and regenerate figures

```powershell
python verify_results.py --results results
python analyze.py --results results
```

For a new experiment, replace the value `results` in both commands with `my_results`. Analysis updates `summary.csv`, `summary.json`, `offline/grid_aggregated.csv` and the plots in `figures/`.

## 7. Watch a trained policy in the Robocode GUI

After building the agent, install its classes and a checkpoint in your Robocode installation.

```powershell
New-Item -ItemType Directory -Force "$env:ROBOCODE_HOME\robots\nnrobot" | Out-Null
Copy-Item .\classes\nnrobot\*.class "$env:ROBOCODE_HOME\robots\nnrobot\" -Force
$dataDir = "$env:ROBOCODE_HOME\robots\nnrobot\NeuralTank.data"
New-Item -ItemType Directory -Force $dataDir | Out-Null
Copy-Item .\results\warm_g095_n1_seed0.nn "$dataDir\initial.nn" -Force
@'
seed=10000
epsilon=0
gamma=0.95
replay=1
intermediate=true
learning=false
initial=initial.nn
'@ | Set-Content -Encoding ascii "$dataDir\config.properties"
```

Choose `nnrobot.NeuralTank` and `sample.SpinBot` in an 800 × 600 arena. This configuration freezes the policy. To view another trained policy, copy its checkpoint to the same `initial.nn` destination.

## Model and experiment details

- The 12–H–1 network uses six continuous state features and six action inputs, a tanh hidden layer and a linear Q-value output. State preprocessing uses scaling, clipping and sine/cosine bearing features.
- Offline pretraining uses representative values for Part 2 state bins. Its regression error measures agreement with stored action values. Online win rate measures battle performance.
- The replay buffer holds the latest *n* transitions. Each decision shuffles the available entries and updates once per entry, recalculating each target. A terminal target uses the observed reward alone. Larger buffers increase both replay diversity and computation.
- Online learning first forms the regression target as `Q + 0.1 × TD error`. This step size is separate from the network learning rate. A single network supplies the action values.
- All warm-start discount comparisons share a checkpoint derived from the Part 2 table trained with gamma 0.95. Interpret those comparisons within that initialization.
