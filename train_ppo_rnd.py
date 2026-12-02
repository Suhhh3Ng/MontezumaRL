"""Train PPO with optional RND via python -m hw4_montezuma.train_ppo_rnd.

Timesteps count training transitions across all environments, excluding no-ops
and the observation-normalization warmup. A final vector step may round the
budget up by at most num_envs - 1 transitions. Resume continues from the saved
update boundary and discards CSV rows beyond that boundary in the same run.
"""

import argparse
from collections import deque
from contextlib import closing
import csv
from dataclasses import dataclass
import errno
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
from time import perf_counter
from uuid import uuid4

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hw4_montezuma.env_utils import (
    ENV_ID,
    FRAME_SHAPE,
    OBS_SHAPE,
    SCRATCH_DIR,
    RewardForwardFilter,
    RunningMeanStd,
    extract_episode_stats,
    final_observations,
    make_vec_env,
)
from hw4_montezuma.models import PPOAgent, RNDModel

EPISODE_COLUMNS = ("global_step", "episode_idx", "episode_return", "episode_length", "elapsed_sec")
METRIC_COLUMNS = (
    "update", "global_step", "elapsed_sec", "sps", "mean_ep_return_20",
    "max_ep_return", "mean_int_reward", "pg_loss", "v_loss", "rnd_loss", "entropy",
)
# These settings determine how saved environment and learning state are interpreted.
RESUME_SETTINGS = (
    "mode", "env_id", "seed", "num_envs", "max_episode_steps", "noop_max",
    "repeat_action_probability", "gamma", "int_gamma",
)


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(device)


def parse_args(argv=None) -> tuple[argparse.Namespace, dict | None]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("rnd", "vanilla"), default="rnd")
    parser.add_argument("--env-id", default=ENV_ID)
    parser.add_argument("--output-dir", type=Path, default=Path("hw4_montezuma/runs/ppo_rnd"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--torch-threads", type=int, default=1, help="PyTorch intra-op CPU threads.")
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--vec-mode", choices=("async", "sync"), default="async")
    parser.add_argument("--num-steps", type=int, default=128)
    parser.add_argument("--total-timesteps", type=int, default=10_000_000)
    parser.add_argument("--max-episode-steps", type=int, default=4500, help="0 disables the outer time limit.")
    parser.add_argument("--noop-max", type=int, default=30)
    parser.add_argument("--repeat-action-probability", type=float, default=0.25)
    parser.add_argument(
        "--obs-norm-init-steps", type=int, default=6400,
        help="Random vector-env steps before RND training (default 6400; use 1 or 2 for smoke tests).",
    )
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--anneal-lr", action="store_true")
    parser.add_argument("--gamma", type=float, default=0.999)
    parser.add_argument("--int-gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--ext-coef", type=float, default=2.0)
    parser.add_argument("--int-coef", type=float, default=1.0)
    parser.add_argument("--update-epochs", type=int, default=4)
    parser.add_argument("--num-minibatches", type=int, default=4)
    parser.add_argument("--clip-coef", type=float, default=0.1)
    parser.add_argument("--ent-coef", type=float, default=0.001)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument(
        "--update-proportion", type=float, default=None,
        help="Fraction of samples used for RND predictor updates. Defaults to min(1, 32 / num_envs).",
    )
    parser.add_argument("--no-clip-ext-reward", action="store_true")
    parser.add_argument("--save-interval", type=int, default=25)
    parser.add_argument("--resume", type=Path, help="Checkpoint to resume. Omitted settings inherit saved values.")
    args = parser.parse_args(argv)
    checkpoint = None
    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        if checkpoint.get("version") != 1:
            parser.error("unsupported training checkpoint version")
        previous = checkpoint["config"]
        defaults = {key: previous[key] for key in vars(args) if key in previous}
        defaults.update(output_dir=args.resume.parent, resume=args.resume)
        parser.set_defaults(**defaults)
        args = parser.parse_args(argv)
        changed = [key for key in RESUME_SETTINGS if getattr(args, key) != previous[key]]
        if changed:
            parser.error("cannot change checkpoint settings: " + ", ".join(changed))
    for name in (
        "num_envs", "num_steps", "total_timesteps", "update_epochs",
        "num_minibatches", "save_interval", "torch_threads", "learning_rate", "max_grad_norm",
    ):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.update_proportion is None:
        args.update_proportion = min(1.0, 32.0 / args.num_envs)
    for name in ("gamma", "int_gamma", "gae_lambda", "clip_coef", "update_proportion", "repeat_action_probability"):
        if not 0 <= getattr(args, name) <= 1:
            parser.error(f"--{name.replace('_', '-')} must be between 0 and 1")
    for name in ("ext_coef", "int_coef", "ent_coef", "vf_coef"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) < 0:
            parser.error(f"--{name.replace('_', '-')} must be finite and nonnegative")
    if args.obs_norm_init_steps < 0 or args.seed < 0:
        parser.error("--obs-norm-init-steps and --seed must be nonnegative")
    return args, checkpoint


def compute_gae(
    rewards: Tensor, values: Tensor, next_values: Tensor, trace_mask: Tensor,
    gamma: float, gae_lambda: float,
) -> Tensor:
    """Compute GAE from per-transition bootstrap values and trace masks."""
    advantages = torch.empty_like(rewards)
    trace = torch.zeros_like(rewards[0])
    for index in reversed(range(len(rewards))):
        delta = rewards[index] + gamma * next_values[index] - values[index]
        trace = delta + gamma * gae_lambda * trace_mask[index] * trace
        advantages[index] = trace
    return advantages


def observation_normalizer(rms: RunningMeanStd, device: torch.device) -> tuple[Tensor, Tensor]:
    mean = torch.as_tensor(rms.mean, dtype=torch.float32, device=device)
    inv_std = torch.as_tensor(1.0 / np.sqrt(rms.var + 1e-8), dtype=torch.float32, device=device)
    return mean, inv_std


def normalize_frames(frames: Tensor, normalizer: tuple[Tensor, Tensor]) -> Tensor:
    mean, inv_std = normalizer
    return ((frames.float() - mean) * inv_std).clamp(-5.0, 5.0)


@dataclass
class Rollout:
    observations: Tensor
    actions: Tensor
    log_probs: Tensor
    returns_ext: Tensor
    advantages: Tensor
    returns_int: Tensor | None
    next_frames: Tensor | None
    mean_int_reward: float


class IntrinsicReward:
    def __init__(self, model: RNDModel, gamma: float):
        self.model = model
        self.obs_rms = RunningMeanStd(FRAME_SHAPE)
        self.reward_rms = RunningMeanStd()
        self.filter = RewardForwardFilter(gamma)

    def normalize_rewards(self, rewards: np.ndarray) -> np.ndarray:
        discounted_returns = np.stack([self.filter.update(step) for step in rewards])
        self.reward_rms.update(discounted_returns.ravel())
        return rewards / np.sqrt(self.reward_rms.var + 1e-8)

    def state_dict(self) -> dict:
        # Store only tensors and basic Python types so checkpoints support weights_only loading.
        state = {}
        for name, item in (
            ("obs_rms", self.obs_rms), ("reward_rms", self.reward_rms), ("filter", self.filter),
        ):
            state[name] = {
                key: torch.from_numpy(value) if isinstance(value, np.ndarray) else value
                for key, value in item.state_dict().items()
            }
        state["model"] = self.model.state_dict()
        return state

    def load_state_dict(self, state: dict) -> None:
        self.model.load_state_dict(state["model"])
        self.obs_rms.load_state_dict(state["obs_rms"])
        self.reward_rms.load_state_dict(state["reward_rms"])
        self.filter.load_state_dict(state["filter"])


def warm_up_observations(envs, intrinsic: IntrinsicReward, args) -> None:
    random = np.random.default_rng(args.seed)
    for _ in range(args.obs_norm_init_steps):
        actions = random.integers(envs.single_action_space.n, size=args.num_envs)
        next_obs, *_ = envs.step(actions)
        intrinsic.obs_rms.update(next_obs[:, -1:])


@torch.no_grad()
def collect_rollout(envs, agent, intrinsic, obs, steps, args, device):
    shape = (steps, args.num_envs)
    observations = torch.empty((*shape, *OBS_SHAPE), dtype=torch.uint8, device=device)
    actions = torch.empty(shape, dtype=torch.long, device=device)
    log_probs = torch.empty(shape, device=device)
    values_ext = torch.empty(shape, device=device)
    rewards_ext = torch.empty(shape, device=device)
    trace_mask = torch.empty(shape, dtype=torch.bool, device=device)
    truncation_values = torch.zeros(shape, device=device)
    episodes = []

    if intrinsic is not None:
        values_int = torch.empty_like(values_ext)
        rewards_int = torch.empty_like(values_ext)
        frames = np.empty((*shape, *FRAME_SHAPE), dtype=np.uint8)
        normalizer = observation_normalizer(intrinsic.obs_rms, device)

    for step in range(steps):
        observations[step].copy_(torch.as_tensor(obs, device=device))
        action, log_prob, _, v_ext, v_int = agent.get_action_and_value(observations[step])
        actions[step], log_probs[step], values_ext[step] = action, log_prob, v_ext.flatten()
        next_obs, reward, terminated, truncated, infos = envs.step(action.cpu().numpy())
        done = terminated | truncated
        finals = final_observations(infos, done)
        episodes.extend((step + 1, score, length) for score, length in extract_episode_stats(infos))
        if not args.no_clip_ext_reward:
            reward = np.clip(reward, -1, 1)
        rewards_ext[step] = torch.as_tensor(reward, device=device)
        trace_mask[step] = torch.as_tensor(~done, device=device)

        # SameStep returns the reset frame in next_obs. Bootstrap only from a
        # real last observation on pure truncation. Termination takes precedence.
        valid_truncations = [index for index in finals if truncated[index] and not terminated[index]]
        if valid_truncations:
            last = np.stack([finals[index] for index in valid_truncations])
            last_values, _ = agent.get_value(torch.as_tensor(last, device=device))
            truncation_values[step, valid_truncations] = last_values.flatten()

        if intrinsic is not None:
            values_int[step] = v_int.flatten()
            frames[step] = next_obs[:, -1:]
            next_frame = normalize_frames(torch.as_tensor(frames[step], device=device), normalizer)
            predict, target = intrinsic.model(next_frame)
            rewards_int[step] = 0.5 * (predict - target).square().mean(dim=1)
        obs = next_obs

    last_ext, last_int = agent.get_value(torch.as_tensor(obs, device=device))
    following_ext = torch.cat((values_ext[1:], last_ext.T))
    bootstrap_ext = torch.where(trace_mask, following_ext, truncation_values)
    advantages_ext = compute_gae(
        rewards_ext, values_ext, bootstrap_ext, trace_mask, args.gamma, args.gae_lambda,
    )
    returns_ext = advantages_ext + values_ext
    advantages = advantages_ext
    returns_int = None
    next_frames = None
    mean_int_reward = 0.0

    if intrinsic is not None:
        normalized_rewards = intrinsic.normalize_rewards(rewards_int.cpu().numpy())
        rewards_int = torch.as_tensor(normalized_rewards, dtype=torch.float32, device=device)
        following_int = torch.cat((values_int[1:], last_int.T))
        advantages_int = compute_gae(
            rewards_int, values_int, following_int, torch.ones_like(trace_mask),
            args.int_gamma, args.gae_lambda,
        )
        returns_int = advantages_int + values_int
        advantages = args.ext_coef * advantages_ext + args.int_coef * advantages_int
        # Use the old observation moments for rollout rewards and updated
        # moments for fitting the predictor. Bound the host-side batch size.
        for chunk in np.array_split(frames, math.ceil(steps / 16)):
            intrinsic.obs_rms.update(chunk.reshape(-1, *FRAME_SHAPE))
        next_frames = torch.as_tensor(frames, device=device)
        mean_int_reward = float(normalized_rewards.mean())

    rollout = Rollout(
        observations, actions, log_probs, returns_ext, advantages,
        returns_int, next_frames, mean_int_reward,
    )
    return rollout, obs, episodes


def optimize(agent, intrinsic, optimizer, parameters, rollout, args, device) -> dict:
    advantages = rollout.advantages.flatten()
    if advantages.numel() > 1:
        advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
    batch_size = advantages.numel()
    observations = rollout.observations.flatten(0, 1)
    actions = rollout.actions.flatten()
    old_log_probs = rollout.log_probs.flatten()
    returns_ext = rollout.returns_ext.flatten()
    if intrinsic is not None:
        returns_int = rollout.returns_int.flatten()
        frames = rollout.next_frames.flatten(0, 1)
        normalizer = observation_normalizer(intrinsic.obs_rms, device)

    totals = torch.zeros(4, device=device)
    for _ in range(args.update_epochs):
        permutation = torch.randperm(batch_size, device=device)
        for indices in permutation.tensor_split(min(args.num_minibatches, batch_size)):
            _, new_log_prob, entropy, v_ext, v_int = agent.get_action_and_value(
                observations[indices], actions[indices],
            )
            ratio = (new_log_prob - old_log_probs[indices]).exp()
            adv = advantages[indices]
            clipped_ratio = ratio.clamp(1 - args.clip_coef, 1 + args.clip_coef)
            pg_loss = -torch.minimum(ratio * adv, clipped_ratio * adv).mean()
            v_loss = 0.5 * F.mse_loss(v_ext.flatten(), returns_ext[indices])
            rnd_loss = pg_loss.new_zeros(())
            if intrinsic is not None:
                v_loss = v_loss + 0.5 * F.mse_loss(v_int.flatten(), returns_int[indices])
                mask = torch.rand(len(indices), device=device) < args.update_proportion
                if mask.any():
                    predict, target = intrinsic.model(normalize_frames(frames[indices][mask], normalizer))
                    rnd_loss = (predict - target).square().mean()
            entropy = entropy.mean()
            loss = pg_loss + args.vf_coef * v_loss - args.ent_coef * entropy + rnd_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, args.max_grad_norm, error_if_nonfinite=True)
            optimizer.step()
            totals += torch.stack((pg_loss, v_loss, rnd_loss, entropy)).detach() * len(indices)
    return dict(zip(("pg_loss", "v_loss", "rnd_loss", "entropy"),
                    (totals / (batch_size * args.update_epochs)).tolist(), strict=True))


def save_checkpoint(state: dict, path: Path) -> None:
    fd, name = tempfile.mkstemp(dir=SCRATCH_DIR, prefix="montezuma-", suffix=".pt")
    staged = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            torch.save(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            staged.replace(path)
        except OSError as error:
            if error.errno != errno.EXDEV:
                raise
            # The output can be on a separate mount from the user's scratch directory.
            shutil.copyfile(staged, path)
    finally:
        staged.unlink(missing_ok=True)


def open_csv(path: Path, columns: tuple, resume_limit: int | None):
    """Open the CSV at its checkpoint boundary and write the header once."""
    if not path.exists():
        stream = path.open("x", newline="", encoding="utf-8")
        csv.writer(stream).writerow(columns)
        return stream
    if resume_limit is None:
        raise FileExistsError(path)
    stream = path.open("r+", newline="", encoding="utf-8")
    field = "episode_idx" if "episode_idx" in columns else "update"
    index = columns.index(field)
    try:
        if tuple(next(csv.reader([stream.readline()]), ())) != columns:
            raise ValueError(f"Unexpected CSV header in {path}")
        while True:
            position = stream.tell()
            line = stream.readline()
            if not line:
                break
            row = next(csv.reader([line]), [])
            try:
                record_index = int(row[index])
            except (IndexError, ValueError):
                record_index = resume_limit + 1
            if not line.endswith("\n") or len(row) != len(columns) or record_index > resume_limit:
                stream.seek(position)
                stream.truncate()
                break
        return stream
    except BaseException:
        stream.close()
        raise


def train(args: argparse.Namespace, checkpoint: dict | None) -> None:
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    directory_fd = os.open(output, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(directory_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another training process is writing to {output}") from error
        _train(args, checkpoint)
    finally:
        os.close(directory_fd)


def _train(args: argparse.Namespace, checkpoint: dict | None) -> None:
    output = args.output_dir
    config_path = output / "config.json"
    run_id = checkpoint["config"]["run_id"] if checkpoint else uuid4().hex
    if config_path.exists():
        existing = json.loads(config_path.read_text(encoding="utf-8"))
        if checkpoint is None or existing.get("run_id") != run_id:
            raise FileExistsError(f"{output} already contains a different run. Choose an unused output directory.")
    elif any((output / name).exists() for name in ("episodes.csv", "metrics.csv", "latest_model.pt", "best_model.pt")):
        raise FileExistsError(f"{output} contains training artifacts without a matching config.json")

    with closing(make_vec_env(
        args.num_envs, args.seed, args.env_id, args.max_episode_steps, args.noop_max,
        args.repeat_action_probability, args.vec_mode,
    )) as envs:
        torch.set_num_threads(args.torch_threads)
        torch.manual_seed(args.seed)
        device = resolve_device(args.device)
        num_actions = int(envs.single_action_space.n)
        agent = PPOAgent(num_actions).to(device)
        intrinsic = None
        parameters = list(agent.parameters())
        if args.mode == "rnd":
            intrinsic = IntrinsicReward(RNDModel().to(device), args.int_gamma)
            parameters.extend(intrinsic.model.predictor.parameters())
        optimizer = torch.optim.Adam(parameters, lr=args.learning_rate, eps=1e-5)

        config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
        config.update(run_id=run_id, resolved_device=str(device), num_actions=num_actions)
        obs, _ = envs.reset(seed=args.seed)
        update = global_step = episode_idx = 0
        elapsed_before = 0.0
        recent_returns = deque(maxlen=20)
        best_score = None
        if checkpoint is not None:
            agent.load_state_dict(checkpoint["agent"])
            optimizer.load_state_dict(checkpoint["optimizer"])
            if intrinsic is not None:
                intrinsic.load_state_dict(checkpoint["intrinsic"])
            envs.set_attr("training_state", checkpoint["environments"])
            obs = np.stack([
                np.frombuffer(state["observation"], dtype=np.uint8).reshape(OBS_SHAPE)
                for state in checkpoint["environments"]
            ])
            update, global_step, episode_idx = (checkpoint[key] for key in ("update", "global_step", "episode_idx"))
            recent_returns.extend(checkpoint["recent_returns"])
            best_score, elapsed_before = checkpoint["best_score"], checkpoint["elapsed_sec"]
            torch.set_rng_state(checkpoint["torch_rng"])
            if device.type == "cuda" and checkpoint["cuda_rng"] is not None:
                torch.cuda.set_rng_state(checkpoint["cuda_rng"], device)
        elif intrinsic is not None and args.obs_norm_init_steps:
            print(f"Initializing RND observation moments for {args.obs_norm_init_steps} vector steps.", flush=True)
            warm_up_observations(envs, intrinsic, args)
            obs, _ = envs.reset()

        with (
            open_csv(output / "episodes.csv", EPISODE_COLUMNS, episode_idx if checkpoint else None) as episode_file,
            open_csv(output / "metrics.csv", METRIC_COLUMNS, update if checkpoint else None) as metrics_file,
        ):
            config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
            episode_log = csv.writer(episode_file)
            metrics_log = csv.DictWriter(metrics_file, METRIC_COLUMNS)
            start = perf_counter()
            starting_step = global_step
            while global_step < args.total_timesteps:
                steps = min(args.num_steps, math.ceil((args.total_timesteps - global_step) / args.num_envs))
                lr_fraction = 1.0 - global_step / args.total_timesteps if args.anneal_lr else 1.0
                for group in optimizer.param_groups:
                    group["lr"] = lr_fraction * args.learning_rate
                rollout, obs, episodes = collect_rollout(envs, agent, intrinsic, obs, steps, args, device)
                losses = optimize(agent, intrinsic, optimizer, parameters, rollout, args, device)
                elapsed = elapsed_before + perf_counter() - start
                improved = False
                for step, score, length in episodes:
                    episode_idx += 1
                    recent_returns.append(score)
                    if best_score is None or score > best_score:
                        best_score, improved = score, True
                    episode_log.writerow((global_step + step * args.num_envs, episode_idx, score, length, elapsed))

                update += 1
                global_step += steps * args.num_envs
                sps = (global_step - starting_step) / max(perf_counter() - start, 1e-9)
                metrics_log.writerow(dict(
                    update=update, global_step=global_step, elapsed_sec=elapsed, sps=sps,
                    mean_ep_return_20=float(np.mean(recent_returns)) if recent_returns else None,
                    max_ep_return=best_score, mean_int_reward=rollout.mean_int_reward, **losses,
                ))
                episode_file.flush()
                metrics_file.flush()
                print(
                    f"update={update} steps={global_step} sps={sps:.0f} episodes={episode_idx} best={best_score}",
                    flush=True,
                )

                if improved or update % args.save_interval == 0 or global_step >= args.total_timesteps:
                    state = dict(
                        version=1, config=config, agent=agent.state_dict(), optimizer=optimizer.state_dict(),
                        intrinsic=None if intrinsic is None else intrinsic.state_dict(),
                        environments=list(envs.call("training_state")), update=update, global_step=global_step,
                        episode_idx=episode_idx, recent_returns=list(recent_returns), best_score=best_score,
                        elapsed_sec=elapsed, torch_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                    )
                    if improved:
                        save_checkpoint(state, output / "best_model.pt")
                    save_checkpoint(state, output / "latest_model.pt")


def main(argv=None) -> None:
    args, checkpoint = parse_args(argv)
    train(args, checkpoint)


if __name__ == "__main__":
    main()
