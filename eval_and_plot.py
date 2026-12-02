"""Evaluate a checkpoint, plot one or more training runs, or do both."""

import argparse
from contextlib import closing
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hw4_montezuma.env_utils import ENV_ID, SCRATCH_DIR, extract_episode_stats, make_montezuma_env
from hw4_montezuma.models import PPOAgent
from hw4_montezuma.train_ppo_rnd import resolve_device


class ExplorationProgress:
    """Rank zero-score frames by rooms explored and movement within the room."""

    def __init__(self):
        self.origins = {}

    def update(self, ram: np.ndarray, lives: int) -> tuple[int, int, int]:
        # Room, player x and player y are documented in Tang et al. (2017), Table 5.
        room, x, y = map(int, ram[[3, 42, 43]])
        origin_x, origin_y = self.origins.setdefault(room, (x, y))
        return len(self.origins), abs(x - origin_x) + abs(y - origin_y), lives


def _has_valid_playfield(frame: np.ndarray) -> bool:
    if frame.ndim != 3:
        return False
    playfield = frame[40:]
    return playfield.size > 0 and bool(np.any(playfield != playfield[0, 0]))


@torch.inference_mode()
def evaluate(args: argparse.Namespace) -> dict:
    torch.set_num_threads(args.torch_threads)
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = checkpoint.get("config", {})
    env_id = args.env_id or config.get("env_id", ENV_ID)
    episode_limit = args.max_episode_steps
    if episode_limit is None:
        episode_limit = config.get("max_episode_steps", 4500)
    output = args.output_dir or args.checkpoint.parent
    output.mkdir(parents=True, exist_ok=True)
    results = []
    best_key = best_frame = None
    with closing(make_montezuma_env(
        env_id, seed=args.seed, render_mode="rgb_array",
        max_episode_steps=episode_limit, noop_max=config.get("noop_max", 30),
        repeat_action_probability=config.get("repeat_action_probability", 0.25),
    )) as env:
        agent = PPOAgent(int(env.action_space.n)).to(device)
        agent.load_state_dict(checkpoint["agent"])
        agent.eval()
        for index in range(1, args.eval_episodes + 1):
            seed = args.seed + index - 1
            obs, info = env.reset(seed=seed)
            progress = ExplorationProgress() if "montezumarevenge" in env_id.lower() else None
            progress_rank = (0, 0, 0)
            event_frame = progress_frame = last_valid_frame = None
            reward = event_reward = 0.0
            terminated = truncated = False
            while True:
                ram = env.unwrapped.ale.getRAM() if progress is not None else None
                if ram is None or not ram[55]:
                    frame = env.render()
                    if _has_valid_playfield(frame):
                        last_valid_frame = frame.copy()
                        if reward > 0 and reward >= event_reward:
                            event_reward, event_frame = reward, last_valid_frame
                        if progress is not None and event_frame is None and info["lives"] > 0:
                            rank = progress.update(ram, info["lives"])
                            if rank > progress_rank:
                                progress_rank, progress_frame = rank, last_valid_frame
                if terminated or truncated:
                    break
                obs_batch = torch.as_tensor(obs, device=device).unsqueeze(0)
                action, *_ = agent.get_action_and_value(obs_batch, deterministic=args.deterministic)
                obs, reward, terminated, truncated, info = env.step(action.item())
            [(score, length)] = extract_episode_stats(info)
            results.append({
                "episode": index, "seed": seed, "episode_return": score, "episode_length": length,
            })
            key = (score, event_reward, progress_rank)
            frame = event_frame if event_frame is not None else progress_frame
            if frame is None:
                frame = last_valid_frame
            if frame is not None and (best_key is None or key > best_key):
                best_key = key
                best_episode = index
                best_frame = frame

    if best_frame is not None:
        screenshot = Image.fromarray(best_frame)
        screenshot.resize((screenshot.width * 3, screenshot.height * 3), Image.Resampling.NEAREST).save(
            output / "best_screenshot.png"
        )
    else:
        best_episode = max(results, key=lambda episode: episode["episode_return"])["episode"]
    scores = np.array([episode["episode_return"] for episode in results])
    summary = {
        "checkpoint": str(args.checkpoint),
        "env_id": env_id,
        "deterministic": args.deterministic,
        "eval_episodes": args.eval_episodes,
        "mean_episode_return": float(scores.mean()),
        "std_episode_return": float(scores.std()),
        "max_episode_return": float(scores.max()),
        "mean_episode_length": float(np.mean([episode["episode_length"] for episode in results])),
        "best_episode": best_episode,
        "episodes": results,
    }
    content = json.dumps(summary, indent=2)
    (output / "eval_summary.json").write_text(content + "\n", encoding="utf-8")
    print(content, flush=True)
    return summary


AXES = {
    "steps": ("global_step", "Environment Steps", 1),
    "episodes": ("episode_idx", "Episodes", 1),
    "time": ("elapsed_sec", "Elapsed Training Time (min)", 60),
}


def read_curve(path: Path, x_axis: str) -> tuple[np.ndarray, np.ndarray]:
    x_key, _, divisor = AXES[x_axis]
    points = []
    with path.open(newline="", encoding="utf-8") as stream:
        for index, row in enumerate(csv.DictReader(stream), start=1):
            try:
                x = float(row.get(x_key, index if x_axis == "episodes" else "")) / divisor
                score = float(row["episode_return"])
            except (ValueError, TypeError, KeyError):
                continue
            if np.isfinite(x) and np.isfinite(score):
                points.append((x, score))
    if not points:
        return np.empty(0), np.empty(0)
    return tuple(np.asarray(points, dtype=float).T)


def rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    cumulative = np.concatenate(([0.0], np.cumsum(values, dtype=np.float64)))
    end = np.arange(1, len(values) + 1)
    start = np.maximum(0, end - window)
    return (cumulative[end] - cumulative[start]) / (end - start)


def plot_runs(runs: list[tuple[str, Path]], output: Path, x_axis: str = "steps", window: int = 20) -> None:
    if (os.environ.get("MPLCONFIGDIR") or "/tmp").startswith("/tmp"):
        cache = SCRATCH_DIR / "montezuma-matplotlib"
        cache.mkdir(exist_ok=True)
        os.environ["MPLCONFIGDIR"] = str(cache)
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import EngFormatter, MaxNLocator

    figure = Figure(figsize=(8.2, 4.6), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    axis.set_axisbelow(True)
    axis.grid(axis="y", linewidth=0.75, color="#e2e8f0")
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#94a3b8")
    axis.set_xlabel(AXES[x_axis][1], labelpad=8)
    axis.set_ylabel("Episode Total Score", labelpad=8)
    axis.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=x_axis != "time"))
    axis.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    if x_axis == "steps":
        axis.xaxis.set_major_formatter(EngFormatter(sep=""))
    colors = ("#1565a8", "#b34b25", "#217857", "#76489a", "#946a14", "#a23b6c")
    peaks = []
    for label, path in runs:
        x, scores = read_curve(path, x_axis)
        if not len(scores):
            continue
        color = colors[len(peaks) % len(colors)]
        axis.plot(x, scores, color=color, linewidth=0.8, alpha=0.23, marker=".", markersize=2)
        axis.plot(x, rolling_mean(scores, window), color=color, linewidth=2, label=label)
        peak = int(scores.argmax())
        axis.scatter(x[peak], scores[peak], color=color, s=18, zorder=3)
        peaks.append((x[peak], scores[peak], color))

    if peaks:
        axis.margins(x=0.09, y=0.22)
        if axis.dataLim.y0 == axis.dataLim.y1:
            flat_score = axis.dataLim.y0
            axis.set_ylim(flat_score - 1, flat_score + 1)
        center = np.mean(axis.get_xlim())
        for index, (x, score, color) in enumerate(peaks):
            left = x > center
            axis.annotate(
                f"Peak {score:,.0f}" if float(score).is_integer() else f"Peak {score:,.2f}",
                xy=(x, score), xytext=(-8 if left else 8, 10 + 13 * (index % 3)),
                textcoords="offset points", ha="right" if left else "left",
                color=color, fontsize=8,
            )
        axis.legend(title=f"{window}-episode rolling mean", loc="upper left", frameon=False, fontsize=9)
    else:
        axis.text(0.5, 0.5, "No completed episodes", transform=axis.transAxes,
                  ha="center", va="center", color="#64748b")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, format="png", dpi=300, facecolor="white")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--deterministic", action="store_true", help="Select the highest-probability action.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--env-id", help="Override the checkpoint environment for evaluation.")
    parser.add_argument("--max-episode-steps", type=int, help="Override the checkpoint's time limit.")
    parser.add_argument(
        "--output-dir", type=Path, help="Evaluation output directory, defaulting to the checkpoint directory.",
    )
    parser.add_argument("--run", action="append", default=[], metavar="LABEL:CSV")
    parser.add_argument("--plot-out", type=Path, default=Path("learning_curve.png"))
    parser.add_argument("--x-axis", choices=tuple(AXES), default="steps")
    parser.add_argument("--window", type=int, default=20)
    args = parser.parse_args(argv)
    if not args.checkpoint and not args.run:
        parser.error("provide --checkpoint, one or more --run arguments, or both")
    if min(args.eval_episodes, args.window, args.torch_threads) < 1 or args.seed < 0:
        parser.error("--eval-episodes, --window and --torch-threads must be positive and --seed nonnegative")
    runs = []
    for run in args.run:
        label, separator, path = run.partition(":")
        if not separator or not label.strip() or not path.strip():
            parser.error("--run must be LABEL:CSV")
        runs.append((label, Path(path)))
    if args.checkpoint:
        evaluate(args)
    if runs:
        plot_runs(runs, args.plot_out, args.x_axis, args.window)


if __name__ == "__main__":
    main()
