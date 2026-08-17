# Momba

Implementation of the paper _"Momba: Network Modernization Improves Multi-Objective Reinforcement Learning"_.

Momba is an off-policy multi-objective RL algorithm based on CAPQL. The goal of the paper and this implementation is to highlight the importance of function approximation in MORL. Compared to classical RL, we train a policy conditioned on a preference vector so the agent can adapt to different trade-offs between the objectives. Since the preference-conditioned policy needs to capture more information than the single-objective counterpart, function approximation is increasingly more important. To this end, we employ the SimbaV2 architecture with distributional critic. Our algorithm outerpforms the CAPQL baseline and other MORL algorithms like PGMORL and GPI-LS even without using MORL-specific algorithmic components. 

![Interactive demo on MO-Walker2d](gifs/walker_demo.gif)

_A trained Walker2d policy. By changing the preference during runtime, the agent's gait changes continuosly from energy-efficient walking to full-speed run without requiring any retraining or policy switching._

## Trained policies

Each strip below shows the same trained agent rolled out under five evenly spaced preference vectors.

### MO-Walker2d-v4 — speed vs. energy
![MO-Walker2d-v4](gifs/MO-Walker2d-v4.gif)

### MO-Hopper-v4 — speed vs. jump height
![MO-Hopper-v4](gifs/MO-Hopper-v4.gif)

### MO-Hopper-v3 — speed vs. jump height vs. energy
![MO-Hopper-v3](gifs/MO-Hopper-v3.gif)

### MO-HalfCheetah-v4 — speed vs. energy
![MO-HalfCheetah-v4](gifs/MO-HalfCheetah-v4.gif)

### MO-Humanoid-v4 — speed vs. energy
![MO-Humanoid-v4](gifs/MO-Humanoid-v4.gif)

### MO-Ant-v4 — x-velocity vs. y-velocity
![MO-Ant-v4](gifs/MO-Ant-v4.gif)

### MO-Swimmer-v4 — speed vs. energy
![MO-Swimmer-v4](gifs/MO-Swimmer-v4.gif)

## Method in brief

Momba is based on CAPQL (i.e multi-objective SAC)

- **SimbaV2 actor and critic** — the architecture features l2 normalization layers, scaling layers, residual blocks, and weight normalization. An MLP baseline is included for comparison.
- **Distributional critic** — the critic predicts a categorical distribution over return bins and is trained with a cross-entropy loss (an MSE critic is available as an ablation).
- **Preference conditioning** — the preference vector enters the network by concatenation at the embedder by default; FiLM conditioning and hidden-layer conditioning are also implemented.
- **Normalization** — running observation normalization and a reward normalizer that rescales returns to a fixed support.
- **Preference sampling** — a fresh Dirichlet preference each episode by default; CAPQL-style cone sampling, exponential resampling, and fixed preferences are also available.
- **Optional MORL machinery** (all off by default, used for the ablations): vector-valued critics, envelope updates, PD-MORL-style preference-alignment regularization, and hindsight preference relabeling.

## Environments

The environments are adapted from PGMORL to the new MuJoCo version.

| Environment ID | Objectives | Episode length |
| --- | --- | --- |
| `MO-Walker2d-v4` | speed, energy | 500 |
| `MO-Hopper-v4` | speed, jump height | 500 |
| `MO-Hopper-v3` | speed, jump height, energy | 500 |
| `MO-HalfCheetah-v4` | speed, energy | 500 |
| `MO-Humanoid-v4` | speed, energy | 1000 |
| `MO-Ant-v4` | x-velocity, y-velocity | 500 |
| `MO-Swimmer-v4` | speed, energy | 500 |

## Running

Create the environment and activate it:

```bash
conda env create -f environment.yml
 conda activate momba
```

Training logs to Weights & Biases, so either run `wandb login` once or set `WANDB_MODE=offline`. Then launch a run from the repository root:

```bash
python -m momba.train --env-id MO-Walker2d-v4 --seed 1
```
