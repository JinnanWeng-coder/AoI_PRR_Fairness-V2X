# AoI-V2X Research Project — Context for Claude Code

## What this project is

First-year PhD research on **C-V2X resource allocation using multi-agent deep RL**.
Based on Parvini et al., "AoI-Aware Resource Allocation for Platoon-Based C-V2X Networks via
Multi-Agent Multi-Task Reinforcement Learning," IEEE TVT 2023.

The student extended Algorithm 1 (Modified MADDPG with Task Decomposition) to add **AoI fairness**
(Jain's index across platoons) as an explicit global reward term. The goal is a 3-metric system:
minimize AoI, maximize PRR, maximize Jain's fairness — all simultaneously.

---

## Quick start

### Train
```python
# In Main.py line ~55
IS_TRAIN = 1       # set to 1 for training
```
Then: `python Main.py` — runs `n_episode` episodes, saves training .mat + `_best` checkpoint.

### Evaluate best checkpoint (greedy, noise=0)
```python
IS_TRAIN = 0       # eval mode, loads _best weights automatically
```
Then: `python Main.py` — runs `n_episode_test=100` episodes, saves `eval_*.mat`.

### Plot results
```matlab
cd model/marl_model
Results    % runs all 13 sections, produces PNG figures + console summary
```

---

## Directory layout

```
X:\ClaudeProjects\AoI-V2X\
├── CLAUDE.md                         ← THIS FILE (auto-loaded by Claude Code)
├── 1-Modified_MADDPG_with_TDec\     ← ACTIVE algorithm (all current work)
│   ├── Main.py                       ← entry point (training + eval)
│   ├── local_critic.py               ← Agent class (actor + 2 local critics)
│   ├── global_critic.py              ← Global_Critic class (shared twin critics)
│   ├── Classes\
│   │   ├── Environment_Platoon.py    ← V2X simulator
│   │   ├── networks.py               ← CriticNetwork, ActorNetwork (both have load_best)
│   │   ├── G_network.py              ← G_CriticNetwork (has load_best)
│   │   └── buffer.py
│   └── model\marl_model\             ← .mat result files + Results.m + PNG outputs
├── 2-Modified_MADDPG\                ← Parvini Algorithm 2 (baseline, unmodified)
├── 3-MADDPG_FDec\                    ← Parvini Algorithm 3 (baseline, unmodified)
├── 4-DDPG\                           ← Parvini Algorithm 4 (baseline, unmodified)
├── data\                             ← backups of every completed run (see below)
└── AoI-Aware_Resource_Allocation_for_Platoon-Based_C-V2X_Networks_via_Multi-Agent_Multi-Task_Reinforcement_Learning.pdf
```

### Backup folders in `data\` (each holds a full model/marl_model snapshot)

| Folder | Config |
|---|---|
| 0413_5 v1_clean episode1000 seed42 noisy decay | ep1000, noise decay (abandoned) |
| 0414_1 v1_clean ep1000 sd42 best check renew position 1ep | ep1000, RENEW_POS_EVERY=1, best ckpt |
| 0414_2 v1_clean ep1000 sd42 best checkpoint with eval | ep1000, with IS_TEST eval pipeline |
| 0415_1 v1_clean ep1000 sd42 best checkpoint renew position 5ep | ep1000, RENEW_POS_EVERY=5 |

Before overwriting `model/marl_model/`, copy the folder into `data/<date>_<label>/`.

---

## Scenario parameters (do NOT change without discussion)

| Parameter | Value | Note |
|---|---|---|
| n_veh | 20 | 5 platoons × 4 vehicles |
| n_platoon | 5 | agents |
| size_platoon | 4 | 1 leader + 3 followers |
| n_RB | 3 | resource blocks |
| n_S | 2 | V2V mode: intra/inter |
| max_power | 30 dBm | platoon leader |
| V2I_min | 540 bits/slot | = 3 bps/Hz × 180 kHz × 1 ms |
| V2V_size | 32000 bits | 4000 bytes CAM per 100 ms |
| n_step_per_episode | 100 | 1 ms per step |
| bandwidth | 180000 Hz | |
| seed | 42 | fixed for reproducibility |

---

## Current algorithm state (1-Modified_MADDPG_with_TDec)

### Architecture
- **TD3-style twin critics** globally (G_CriticNetwork, 3 FC layers: 1024→512→256)
- **Local twin critics per agent** (CriticNetwork, 2 FC layers: 512→256)
- **Actor per agent** (ActorNetwork, 2 FC layers: 1024→512), output tanh → 3 actions
- **Task decomposition**: task1 = V2V/CAM delivery, task2 = V2I/AoI, global = interference + fairness
- **Actor loss** = local_task1_critic + local_task2_critic + 2 × global_critic

### Reward structure (Environment_Platoon.py act_for_training)
```python
# task1 reward (V2V mode): −4.95 × (demand/demand_size) − 0.5×log(power)
# task2 reward (V2I mode): 0.05×Revenue(C_rate, V2I_min) − AoI/20
# global_reward = −mean(Interference) + 2.0 × Jain(AoI)   ← student added Jain term
```

### Current hyperparameters (Main.py) — as of last edit

```python
IS_TRAIN = 0                # ← currently in EVAL mode
noise = 0.3                 # constant, NO decay (decay was tried and abandoned)
RENEW_POS_EVERY = 5         # ← position refresh cadence — see experiment history
n_episode = 1000
batch_size = 64
memory_size = 50000         # = 500 eps × 100 steps → sliding window after ep 500
gamma = 0.99
alpha = 0.0001              # actor LR
beta = 0.001                # critic LR
tau = 0.005                 # target network soft update
update_actor_interval = 2   # TD3 delayed actor update
```

### Best-checkpoint settings (Main.py)
```python
best_window   = 20          # rolling window width
best_warmup   = 100         # start checking after ep 100
best_PRR_min  = 0.90        # gate: mean PRR over window must be >= 0.90
best_AoI_max  = 10.0        # gate: AoI 90th-pct over window must be <= 10.0
# Score: episode-level Jain averaged over window
#        computed from AoI_total (per-ep mean AoI per platoon)
#        NOT from Fairness_episode (time-slot snapshot — wrong口径, ceiling ~0.75)
```

### load_best() wrapper chain (for eval mode)
```
Main.py IS_TEST branch
  ├─ global_agent.load_best()           # global_critic.py
  │    └─ for each of 4 critic nets:
  │         G_CriticNetwork.load_best() # Classes/G_network.py
  └─ for each platoon: agents[i].load_best()   # local_critic.py
       └─ for each of 6 nets (actor/target_actor + 4 critics):
            ActorNetwork/CriticNetwork.load_best()  # Classes/networks.py
```

---

## Experiment history & key findings

### Variant comparison (all Algorithm 1, 1000 eps, seed=42)

| # | Variant | Jain last-100 (boxplot) | AoI p90 | Eval Jain | Notes |
|---|---|---|---|---|---|
| 1 | ep500 | 0.9499 | 7.62 | — | "Lucky timing", not converged |
| 2 | ep1000 original | 0.6899 | 9.91 | — | Catastrophic forgetting, AoI→100 |
| 3 | ep1000 + noise decay | 0.8506 | 8.18 | — | Marginal improvement |
| 4 | ep1000 + RENEW/1 | 0.8671 | 7.56 | 0.8165 | **Best generalization** |
| 5 | ep1000 + RENEW/5 | 0.9456 | 8.16 | 0.4831 | P2 collapses in eval |

### Critical finding: RENEW_POS_EVERY is the dominant knob
- `= 20` (original Parvini): geometry fixed 20 eps, catastrophic forgetting, Jain collapses
- `= 1`: best generalization (eval 0.8165), but per-ep Jain noisier during training
- `= 5`: high training Jain (0.9456) but P2 catastrophically fails in eval (AoI=46.7)
- **Next experiment**: `= 1` extended to 1500–2000 episodes

### About the 0.9540 vs 0.8165 gap (best_score vs eval Jain)
Structural, not a bug:
- best_score is a 20-ep rolling window max → **selection bias** + small sample → systematically inflated
- eval runs 100 fresh episodes with different geometry seeds → true expected performance
- With RENEW_POS_EVERY=1, training windows average over diverse geometry → gap shrinks
- **Paper should report eval numbers, NOT best_score** — cherry-picking is a red flag to reviewers

### Known瑕疵: done=True at step 100 (not yet fixed)
This is a **continuing task** (Sutton & Barto Ch.3), not episodic. Setting `done=True` at the
artificial 100-step boundary zeros the Bellman bootstrap, which is theoretically wrong and
contributes to catastrophic forgetting. 2-line fix:
```python
# In Main.py training loop, change memory.store_transition call:
memory.store_transition(..., False)   # always False — no true terminal state exists
```
Estimated effect: small but non-zero reduction in mid-training dips.

---

## Metric definitions & known issues

### compute_prr() in Environment_Platoon.py — NOT standard PRR

Current implementation:
```python
def compute_prr(self):
    prr = 1.0 - np.clip(self.V2V_demand / self.V2V_demand_size, 0, 1)
    return prr
```

**This is CAM delivery progress ratio**, not per-packet SINR-based PRR. Issues:
1. **Only covers V2V** — no V2I reliability metric
2. **Saturates at 1.0** for healthy systems → gate `PRR ≥ 0.90` has no discriminating power
   (eval PRR consistently ≥ 0.95 for all platoons)
3. **Not 3GPP TR 37.885 compliant** (which defines PRR as per-packet, per-receiver SINR threshold)

For paper reporting: either **rename this metric** (e.g., `compute_cam_delivery_ratio`) or
**replace with proper per-slot SINR outage**. Current state is fine for RL training signal but
misleading in paper tables.

### Jain's fairness — 3 different computations exist
- **Method 1 / per-ep**: compute Jain each episode, take mean over last N eps → **used by best_checkpoint scoring**
- **Method 3 / boxplot annotation**: Jain over per-platoon means (first average, then Jain)
  → shown on Results.m Section 12 boxplot
- **Fairness_episode**: time-slot Jain at last step of each episode → ceiling ~0.75, DO NOT use

Method 3 > Method 1 > Fairness_episode for same data, due to different smoothing levels.
Paper should report Method 1 (consistent with best_checkpoint) + boxplot as visualization.

---

## Results.m structure (model/marl_model/Results.m)

**Sections 1–12**: training data visualizations (expect reward_*.mat, AoI.mat, PRR_episode.mat, etc.)
**Section 13 (a–j)**: eval visualizations — self-contained, reads `eval_*.mat` only

Output PNGs: `Algo1_Result_1_*.png` through `Algo1_Result_13*_EVAL_*.png`

If only running eval (IS_TRAIN=0), Sections 1–12 will silently skip unless training .mat
files are still in the folder from previous run. Section 13 is always self-sufficient.

---

## What NOT to change without discussion

1. The variable `RENEW_POS_EVERY` in Main.py — user tunes this between experiments
2. `noise = 0.3` constant (noise decay was tried and abandoned)
3. Best-checkpoint scoring formula (must use episode-level Jain from AoI_total — hard-won fix)
4. `n_step_per_episode = 100` (3GPP scenario definition)
5. Global reward coefficients: mu1=1.0 (interference), mu2=2.0 (fairness) — tuned empirically
6. Seed = 42 (fixed for reproducibility across experiments)

---

## Next planned experiments (priority order)

1. **RENEW_POS_EVERY=1, n_episode=1500~2000** — extend the best-generalizing variant
2. **Add max-AoI penalty to global reward** — target persistent loser platoon
   ```python
   global_reward += -0.5 * np.max(platoon_AoI) / 20.0
   ```
3. **Fix done=True → False** (2-line change, continuing task framework)
4. **Proper V2V+V2I PRR pipeline** — replace compute_prr() for paper reporting
5. **Compare against Parvini's original Algorithms 2/3/4** once above converges

---

## User working style notes

- PhD student, conversational language mixed EN/中文
- Values direct technical answers, short responses with tables and numerical evidence
- Asks "why" before accepting suggestions — explain reasoning, don't just propose fixes
- Keeps every completed run as a backup in `data/` — never delete without asking
- Prefers staged experiments (one variable changed at a time) over bundled refactors
- Will paste MATLAB figure screenshots for visual analysis — read them carefully

---

## Last known state (as of this CLAUDE.md)

- Main.py: IS_TRAIN=0, RENEW_POS_EVERY=5
- Last training run (folder `0415_1`): Jain(last-100 boxplot)=0.9456, best_episode=992, eval_Jain=0.4831
- Outstanding: user has not yet kicked off RENEW_POS_EVERY=1 extended run
