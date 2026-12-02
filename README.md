# MontezumaRL — PPO + RND for Atari Montezuma's Revenge

A self-contained PyTorch implementation of **Proximal Policy Optimization with Random Network Distillation (PPO + RND)** (Burda et al., 2018) and a **Vanilla PPO** baseline for `ALE/MontezumaRevenge-v5`.

## Highlights & Results

- **Algorithm**: PPO + RND with dual value heads (episodic extrinsic critic $\gamma = 0.999$ and non-episodic intrinsic critic $\gamma_{\text{int}} = 0.99$), running observation/reward normalization, adaptive RND predictor update proportion, and exact Gymnasium `SameStep` time-limit bootstrapping.
- **Training**: 15M environment steps (60M Atari frames, native `frameskip=4`, `repeat_action_probability=0.25`) across 64 async environments (~45 min at 5,553 SPS on an NVIDIA A800 GPU).
- **Evaluation**: **`500.0 ± 0.0`** mean episode return across 10 independent evaluation episodes (seeds 42–51, 10/10 episodes scoring 500, mean length 897.4 steps).

### Learning Curve & Evaluation Screenshot

![Learning Curve](runs/ppo_rnd/learning_curve.png)

<p align="center">
  <img src="runs/ppo_rnd/best_screenshot.png" alt="Montezuma's Revenge Screenshot" width="280"/>
</p>

## Repository Structure

```text
.
├── __init__.py                  # Package exports
├── env_utils.py                 # Atari preprocessing, async/sync vector envs, running stats
├── models.py                    # Nature-CNN dual-critic PPOAgent and frozen-target RNDModel
├── train_ppo_rnd.py             # CLI trainer supporting --mode rnd / vanilla and exact --resume
├── eval_and_plot.py             # Checkpoint evaluator, 3x screenshot capture, 300-dpi curve plotter
├── tests/
│   └── test_hw4_montezuma.py    # 20 unit & end-to-end integration tests
└── runs/ppo_rnd/                # Training logs, config, eval summary, curve & screenshot (*.pt excluded)
```

## Setup

```bash
git clone https://github.com/Suhhh3Ng/MontezumaRL.git hw4_montezuma
pip install torch numpy "gymnasium[atari]" ale-py opencv-python matplotlib pillow
```

## Usage

Run commands from the parent directory containing `hw4_montezuma/`:

### Train PPO + RND

```bash
python -m hw4_montezuma.train_ppo_rnd \
  --mode rnd \
  --num-envs 64 \
  --num-steps 128 \
  --obs-norm-init-steps 3200 \
  --total-timesteps 15000000 \
  --output-dir hw4_montezuma/runs/ppo_rnd
```

Use `--mode vanilla` for the standard PPO baseline, or `--resume <path/to/latest_model.pt>` to continue training from a saved checkpoint.

### Evaluate & Plot

```bash
python -m hw4_montezuma.eval_and_plot \
  --checkpoint hw4_montezuma/runs/ppo_rnd/latest_model.pt \
  --eval-episodes 10 \
  --output-dir hw4_montezuma/runs/ppo_rnd \
  --run "PPO + RND:hw4_montezuma/runs/ppo_rnd/episodes.csv" \
  --plot-out hw4_montezuma/runs/ppo_rnd/learning_curve.png \
  --x-axis steps --window 50
```

### Run Tests

```bash
python -m unittest discover -s hw4_montezuma/tests -v
```
