# DreamACT: World-Model Assisted VLA-Lite for Offline Robot Control

## 1. Overview

**DreamACT** is a lightweight embodied AI project that combines:

- **Vision-Language-Action-lite policy**
- **Offline robot imitation learning**
- **Latent world model**
- **Action candidate reranking**

The goal is to study whether a small predictive world model can improve or stabilize action selection for a robot policy trained from offline demonstrations, under limited compute.

This project is designed as a **1-week research prototype**, not a full-scale generalist VLA system.

---

## 2. Motivation

Large Vision-Language-Action models are powerful but expensive to train and deploy. In many practical settings, especially robotics, we need smaller systems that can:

- learn from offline demonstrations;
- use visual observations and task instructions;
- predict short-horizon consequences of actions;
- make better decisions under limited compute;
- run fast enough for robot control.

Instead of fine-tuning a large VLA model, this project builds a lightweight pipeline:

```text
Observation + Task Instruction
        ↓
VLA-lite / ACT Policy
        ↓
Candidate Action Chunks
        ↓
Latent World Model
        ↓
Predicted Progress / Risk
        ↓
Selected Action
```

---

## 3. Core Research Question

> Can a lightweight latent world model improve offline robot action selection by reranking candidate actions proposed by an imitation policy?

Sub-questions:

1. Does world-model reranking improve task success or progress?
2. How much latency does reranking add?
3. Is one-step prediction enough, or is multi-step rollout better?
4. Does the world model help most when the base policy is uncertain?

---

## 4. Project Scope

### In Scope

- Offline robot control using an existing dataset/environment.
- Behavior cloning or ACT-style action chunking baseline.
- Lightweight language/task conditioning.
- Latent/state world model.
- Action candidate generation and reranking.
- Evaluation against baseline policy.
- README, report, plots, and demo videos/GIFs.

### Out of Scope

- Training a large VLA model from scratch.
- Fine-tuning OpenVLA/RT-style models.
- Pixel-level video world modeling.
- Real robot deployment.
- Large-scale multi-task generalization.
- Full offline RL algorithm implementation unless time permits.

---

## 5. Suggested Dataset / Environment

Recommended starting point:

```text id="wo06wz"
LeRobot + PushT
```

Why PushT?

- Small enough for limited compute.
- Has visual/state observations.
- Has continuous robot actions.
- Easy to evaluate with rollout videos.
- Suitable for imitation learning and world-model experiments.

Alternative environments if setup allows:

- Lift / PickPlace from LeRobot datasets
- Robomimic small tasks
- Custom simple 2D manipulation environment

---

## 6. Method

### 6.1 Baseline Policy: ACT / Behavior Cloning

Train a policy that maps current observation to an action chunk.

```text id="ydec3l"
πθ(a_t:t+H | o_t, instruction)
```

Where:

- `o_t`: image/state observation
- `instruction`: task prompt or language embedding
- `a_t:t+H`: action chunk over H future steps

For a single-task environment, the language instruction can be synthetic, for example:

```text id="vn4czc"
"push the T-shaped block to the target"
"move the object into the goal area"
"align the block with the green target"
```

Important note:

> If the dataset only contains one task, language conditioning should be described as a VLA-style interface, not as proof of strong language generalization.

---

### 6.2 Latent World Model

Train a compact predictive model:

```text id="u3hpi3"
fφ(z_t, a_t:t+H) → z_{t+1}
```

or:

```text id="18ag5e"
fφ(s_t, a_t:t+H) → progress_{t+1}
```

Possible inputs:

- low-dimensional state;
- image encoder latent;
- policy hidden state;
- robot pose/object pose if available.

Possible prediction targets:

- next state;
- next latent observation;
- task progress;
- distance-to-goal;
- success probability;
- collision/risk proxy.

Recommended first version:

```text id="bs2af6"
state_t + action_chunk → predicted_progress
```

This is easier and more stable than pixel prediction.

---

### 6.3 Candidate Action Generation

Given observation `o_t`, the policy proposes one action chunk:

```text id="nf32it"
a_base = πθ(o_t)
```

Generate K candidate action chunks:

```text id="cgxbs3"
a_1, a_2, ..., a_K
```

Candidate generation options:

1. Add Gaussian noise to the base action.
2. Use dropout sampling.
3. Sample from stochastic policy head.
4. Perturb only early actions in the chunk.
5. Use multiple checkpoints/ensembles if available.

Simple version:

```python id="nngrko"
a_i = a_base + epsilon_i
epsilon_i ~ Normal(0, sigma)
```

---

### 6.4 World-Model Reranking

For each candidate action chunk, the world model predicts future progress:

```text id="0iivxr"
score(a_i) = predicted_progress(a_i) - λ * predicted_risk(a_i)
```

Then select:

```text id="up2bp4"
a_selected = argmax_i score(a_i)
```

If only progress is available:

```text id="5j92zb"
score(a_i) = predicted_progress(a_i)
```

---

## 7. Training Objectives

### 7.1 Policy Loss

Behavior cloning loss:

```text id="c83sy7"
L_policy = MSE(a_pred, a_demo)
```

For action chunking:

```text id="8xqzxp"
L_policy = Σ_t ||a_pred,t:t+H - a_demo,t:t+H||²
```

---

### 7.2 World Model Loss

State prediction:

```text id="cug2se"
L_wm = MSE(s_pred,t+1, s_true,t+1)
```

Progress prediction:

```text id="7cmmxy"
L_progress = MSE(p_pred,t+1, p_true,t+1)
```

Combined loss:

```text id="l28uon"
L = L_wm + α L_progress
```

Recommended first version:

```text id="2cmncz"
L = MSE(predicted_progress, true_progress)
```

---

## 8. Evaluation

### 8.1 Main Metrics

| Metric | Meaning |
|---|---|
| Success Rate | Percentage of successful rollouts |
| Final Progress | How close the robot gets to the goal |
| Average Return | Environment reward if available |
| Trajectory Length | Number of steps needed |
| Collision / Failure Rate | If available |
| Inference Latency | Time per control step |
| Extra Reranking Cost | Additional latency from world model |

---

### 8.2 Baselines

Compare at least these methods:

| Method | Description |
|---|---|
| BC / ACT | Standard imitation policy |
| ACT + Random Candidate | Candidate sampling without world-model scoring |
| ACT + World Model Rerank | Proposed method |
| Oracle Rerank | Optional upper bound using true environment reward/progress |

---

### 8.3 Ablation Study

Minimum useful ablations:

| Ablation | Purpose |
|---|---|
| K = 1, 4, 8 | Effect of number of candidates |
| One-step WM | Short-horizon prediction |
| Multi-step WM | Longer-horizon rollout |
| State-only WM | Low-cost world model |
| Latent-image WM | More visual information |
| No language embedding | Check whether task prompt helps |

---

## 9. Expected Results

The ideal result is not necessarily a huge success-rate improvement.

A good outcome is:

```text id="x09fhl"
World-model reranking improves final progress or reduces failure cases
with only small additional inference latency.
```

Possible result patterns:

1. **Positive result**  
   WM reranking improves success/progress over ACT baseline.

2. **Neutral result**  
   WM does not improve average success but helps in uncertain/failure cases.

3. **Negative but useful result**  
   WM prediction error harms reranking, showing that better latent dynamics are needed.

All three are acceptable if analyzed clearly.

---

## 10. Repository Structure

```text id="z4imow"
DreamACT/
│
├── README.md
├── requirements.txt
├── configs/
│   ├── act_baseline.yaml
│   ├── world_model.yaml
│   └── rerank_eval.yaml
│
├── data/
│   └── README.md
│
├── src/
│   ├── train_policy.py
│   ├── train_world_model.py
│   ├── eval_policy.py
│   ├── eval_rerank.py
│   │
│   ├── models/
│   │   ├── act_policy.py
│   │   ├── world_model.py
│   │   └── encoders.py
│   │
│   ├── envs/
│   │   └── pusht_wrapper.py
│   │
│   ├── utils/
│   │   ├── dataset.py
│   │   ├── metrics.py
│   │   ├── visualization.py
│   │   └── logging.py
│
├── experiments/
│   ├── baseline_act/
│   ├── wm_state_prediction/
│   └── rerank_k8/
│
├── results/
│   ├── tables/
│   ├── plots/
│   └── videos/
│
└── report/
    └── project_report.md
```

---

## 11. 1-Week Implementation Plan

### Day 1: Setup and Baseline

Goals:

- Set up LeRobot / PushT or selected environment.
- Load dataset.
- Run a minimal behavior cloning / ACT baseline.
- Produce one rollout video.

Deliverables:

- Dataset loading works.
- Baseline training script runs.
- First rollout result saved.

---

### Day 2: Train Baseline Policy

Goals:

- Train ACT or BC policy more seriously.
- Tune basic hyperparameters.
- Log loss and rollout metrics.

Deliverables:

- Baseline checkpoint.
- Success/progress metric.
- Rollout videos.

---

### Day 3: Train World Model

Goals:

- Build `(state_t, action_t, state_{t+1})` or `(state_t, action_chunk, progress)` dataset.
- Train MLP/GRU latent world model.
- Validate prediction quality.

Deliverables:

- World model checkpoint.
- Prediction loss curve.
- Example predicted vs true progress plot.

---

### Day 4: Implement Reranking

Goals:

- Generate K candidate action chunks.
- Score them using world model.
- Select best action.
- Run evaluation.

Deliverables:

- Reranking evaluation script.
- First comparison: ACT vs ACT + WM rerank.

---

### Day 5: Ablation

Goals:

Run small ablations:

- K = 1, 4, 8
- one-step vs multi-step prediction
- state-only vs latent input
- different candidate noise levels

Deliverables:

- Ablation table.
- Failure case examples.

---

### Day 6: Documentation and Visualization

Goals:

- Create plots.
- Save rollout videos/GIFs.
- Write README and project report.

Deliverables:

- Clean README.
- Results table.
- Demo video/GIF.
- Method diagram.

---

### Day 7: Polish

Goals:

- Clean code.
- Verify reproducibility.
- Add installation instructions.
- Write limitations and future work.

Deliverables:

- Final GitHub repo.
- Final report.
- CV-ready project description.

---

## 12. Compute Budget

Designed for approximately:

```text id="qftjth"
~30 GPU-hours
```

Suggested allocation:

| Component | GPU-hours |
|---|---:|
| Setup/debug | 2 |
| ACT baseline | 8 |
| World model | 4 |
| Reranking evaluation | 6 |
| Ablations | 6 |
| Buffer | 4 |

If more compute is available, use it for:

- extra seeds;
- more stable baseline training;
- larger ablation table;
- better videos;
- not for expanding scope.

---

## 13. Minimal Viable Result

The project is considered complete if it has:

- [ ] baseline ACT/BC policy;
- [ ] trained world model;
- [ ] action candidate reranking;
- [ ] comparison table;
- [ ] at least one rollout video/GIF;
- [ ] README with method and results;
- [ ] clear limitations.

---

## 14. Stretch Goals

Only attempt after MVP is complete.

### Stretch Goal 1: Preference-Based Reranking

Instead of using only progress prediction, train a preference model:

```text id="5c0yz7"
trajectory A is better than trajectory B
```

Then use it to score candidate actions.

This connects the project to preference-based RL.

---

### Stretch Goal 2: Offline RL Fine-Tuning

Use the world model score as a reward proxy and fine-tune the policy offline.

Possible algorithms:

- IQL
- CQL
- AWAC
- TD3+BC

This is optional and likely too much for 1 week.

---

### Stretch Goal 3: Better Language Conditioning

Use real or templated task instructions:

```text id="7o82jf"
"push the block to the target"
"move the object toward the goal"
"avoid moving away from the target"
```

Encode with a frozen text encoder and concatenate with policy features.

---

### Stretch Goal 4: Latent Visual World Model

Use an image encoder to produce latent `z_t`, then train:

```text id="vlr1yw"
z_t, action_chunk → z_t+1
```

This is more VLA-like, but harder than state prediction.

---

## 15. Limitations

This project does not claim to build a general-purpose VLA model.

Main limitations:

- likely single-task or small-task setting;
- language conditioning may be synthetic;
- no real robot deployment;
- world model may suffer from compounding prediction error;
- reranking adds inference latency;
- improvement depends heavily on candidate quality.

---

## 16. Future Work

Possible future directions:

1. Extend to multi-task robot datasets.
2. Replace synthetic instruction with real language-conditioned tasks.
3. Use stronger VLA backbones such as SmolVLA/OpenVLA for comparison.
4. Train preference-based trajectory reranker.
5. Combine world model with offline RL.
6. Deploy policy in ROS 2 simulation.
7. Study latency-aware action selection for edge robotics.

---

## 17. CV Description

Short version:

> Built a lightweight world-model-assisted VLA-lite prototype for offline robot control. The system trains an imitation policy from demonstrations, learns a compact latent dynamics model, and uses the world model to rerank candidate action chunks for improved task progress under limited compute.

Long version:

> Developed DreamACT, a compute-efficient embodied AI prototype combining ACT-style imitation learning, lightweight language-conditioned action selection, and a latent world model for offline robot control. The project evaluates whether short-horizon predictive modeling can improve action selection by reranking candidate action chunks, with experiments measuring success rate, task progress, and inference latency.

---

## 18. Keywords

```text id="celwao"
Vision-Language-Action
World Model
Offline RL
Imitation Learning
Behavior Cloning
ACT
Robot Learning
Latent Dynamics
Action Reranking
Embodied AI
Resource-Constrained AI
```
