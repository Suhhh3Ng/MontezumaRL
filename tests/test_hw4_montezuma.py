"""Unit and CLI integration tests against the installed ALE environment."""

import csv
from contextlib import closing, redirect_stdout
import io
import json
import math
import multiprocessing
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import ale_py
import cv2
import gymnasium as gym
import numpy as np
from PIL import Image
import torch

from hw4_montezuma.env_utils import (
    ENV_ID,
    OBS_SHAPE,
    AtariEnvFactory,
    AtariPreprocessWrapper,
    NoopResetWrapper,
    RewardForwardFilter,
    RunningMeanStd,
    extract_episode_stats,
    final_observations,
    make_montezuma_env,
    make_vec_env,
)
from hw4_montezuma.eval_and_plot import evaluate, plot_runs, rolling_mean
from hw4_montezuma.models import PPOAgent, RNDModel
from hw4_montezuma.train_ppo_rnd import (
    EPISODE_COLUMNS,
    METRIC_COLUMNS,
    IntrinsicReward,
    Rollout,
    collect_rollout,
    compute_gae,
    normalize_frames,
    observation_normalizer,
    optimize,
    parse_args,
    warm_up_observations,
)

ROOT = Path(__file__).resolve().parents[2]
SCRATCH_DIR = "/mnt/public2/suheng/tmp"


def setUpModule():
    tmpdir = Path(os.environ.get("TMPDIR") or "/tmp").resolve()
    if tmpdir.is_relative_to(Path("/tmp").resolve()):
        for variable in ("TMPDIR", "TMP", "TEMP"):
            os.environ[variable] = SCRATCH_DIR
        tempfile.tempdir = None
    torch.set_num_threads(1)


class ScoringEnv(gym.Env):
    """RGB Atari-style test game with a score and an intermediate life loss."""

    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, render_mode=None, repeat_action_probability=0.25):
        self.render_mode = render_mode
        self.action_space = gym.spaces.Discrete(2)
        self.observation_space = gym.spaces.Box(0, 255, (210, 160, 3), dtype=np.uint8)
        self.steps = self.resets = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.resets += 1
        self.steps = 0
        return self.render(), {"lives": 2}

    def render(self):
        frame = np.zeros(self.observation_space.shape, dtype=np.uint8)
        frame[:, :, 0] = 100 + self.steps * 40
        return frame

    def step(self, action):
        self.steps += 1
        return self.render(), (100.0, 300.0)[self.steps - 1], self.steps == 2, False, {"lives": 2 - self.steps}


class EnvironmentTests(unittest.TestCase):
    def test_ale_preprocessing_frameskip_and_limit(self):
        gym.register_envs(ale_py)
        with (
            closing(make_montezuma_env(seed=73, render_mode="rgb_array", max_episode_steps=3, noop_max=0)) as env,
            closing(gym.make(ENV_ID)) as raw,
        ):
            obs, info = env.reset()
            same_seed_obs, _ = raw.reset(seed=73)
            self.assertEqual(obs.shape, OBS_SHAPE)
            self.assertEqual(obs.dtype, np.uint8)
            self.assertTrue(env.observation_space.contains(obs))
            self.assertTrue(all(np.array_equal(frame, obs[0]) for frame in obs))
            expected = cv2.resize(
                cv2.cvtColor(same_seed_obs, cv2.COLOR_RGB2GRAY), (84, 84), interpolation=cv2.INTER_AREA,
            )
            np.testing.assert_array_equal(obs[0], expected)
            self.assertAlmostEqual(env.unwrapped.ale.getFloat("repeat_action_probability"), 0.25)
            self.assertEqual(info["episode_frame_number"], 0)
            true_score = 0.0
            for step in range(1, 4):
                before = obs
                obs, reward, terminated, truncated, info = env.step(0)
                raw_obs, raw_reward, _, _, raw_info = raw.step(0)
                np.testing.assert_array_equal(obs[:3], before[1:])
                np.testing.assert_array_equal(obs[-1], cv2.resize(
                    cv2.cvtColor(raw_obs, cv2.COLOR_RGB2GRAY), (84, 84), interpolation=cv2.INTER_AREA,
                ))
                self.assertEqual(reward, raw_reward)
                self.assertEqual(info["episode_frame_number"], step * 4)
                self.assertEqual(info["episode_frame_number"], raw_info["episode_frame_number"])
                self.assertFalse(terminated)
                self.assertEqual(truncated, step == 3)
                true_score += raw_reward
            self.assertEqual(extract_episode_stats(info), [(true_score, 3)])
            self.assertEqual(env.render().shape, (210, 160, 3))

    def test_seeded_spaces_and_noops(self):
        with closing(make_montezuma_env(seed=9)) as first, closing(make_montezuma_env(seed=9)) as second:
            obs_first, info_first = first.reset()
            obs_second, info_second = second.reset()
            np.testing.assert_array_equal(obs_first, obs_second)
            frames = info_first["episode_frame_number"]
            self.assertIn(frames // 4, range(1, 31))
            self.assertEqual(frames, info_second["episode_frame_number"])
            self.assertEqual([first.action_space.sample() for _ in range(8)],
                             [second.action_space.sample() for _ in range(8)])
            np.testing.assert_array_equal(first.observation_space.sample(), second.observation_space.sample())

    def test_noop_reset_recovers_from_truncation(self):
        base = ScoringEnv()
        with closing(NoopResetWrapper(gym.wrappers.TimeLimit(base, 1), noop_max=1)) as env:
            obs, info = env.reset(seed=10)
            self.assertEqual(base.resets, 2)
            self.assertEqual(base.steps, 0)
            self.assertEqual(info["lives"], 2)
            self.assertEqual(obs[0, 0, 0], 100)

    def test_raw_score_and_life_loss(self):
        name = "MonteTest/Scoring-v0"
        gym.register(name, entry_point=ScoringEnv)
        with closing(make_montezuma_env(name, noop_max=0)) as env:
            env.reset()
            _, reward, terminated, truncated, info = env.step(1)
            self.assertEqual(reward, 100)
            self.assertFalse(terminated or truncated)
            self.assertEqual(info["lives"], 1)
            self.assertFalse(extract_episode_stats(info))
            _, reward, terminated, _, info = env.step(1)
            self.assertEqual(reward, 300)
            self.assertTrue(terminated)
            self.assertEqual(extract_episode_stats(info), [(400, 2)])

    def test_sync_and_async_same_step_episode_info(self):
        factory = AtariEnvFactory(ENV_ID, 4, 2, 0, 0.25)
        self.assertEqual(pickle.loads(pickle.dumps(factory)), factory)
        contexts = [("sync", None), ("async", None)]
        contexts += [
            ("async", mode) for mode in ("spawn", "forkserver")
            if mode in multiprocessing.get_all_start_methods()
        ]
        for vec_mode, context in contexts:
            with self.subTest(vec_mode=vec_mode, context=context), closing(make_vec_env(
                2, 4, max_episode_steps=2, noop_max=0, vec_mode=vec_mode, context=context,
            )) as envs:
                obs, _ = envs.reset(seed=4)
                self.assertEqual(obs.shape, (2, *OBS_SHAPE))
                np.testing.assert_array_equal(obs.dtype, np.uint8)
                actions = np.zeros(2, dtype=int)
                _, first_rewards, _, _, infos = envs.step(actions)
                self.assertFalse(extract_episode_stats(infos))
                obs, rewards, term, trunc, infos = envs.step(actions)
                self.assertEqual(set(final_observations(infos, term | trunc)), {0, 1})
                self.assertEqual(extract_episode_stats(infos), [(float(r), 2) for r in first_rewards + rewards])
                self.assertTrue(trunc.all())
                self.assertFalse(term.any())
                np.testing.assert_array_equal(obs[:, 0], obs[:, -1])
                _, _, term, trunc, infos = envs.step(actions)
                self.assertFalse(np.any(term | trunc))
                self.assertFalse(extract_episode_stats(infos))
                self.assertTrue(np.all(infos["episode_frame_number"] == 4))

    def test_async_default_context_and_scratch(self):
        for temp_env, methods, expected_context in (
            ({}, ["fork", "spawn", "forkserver"], "forkserver"),
            ({"TMPDIR": "/tmp"}, ["spawn"], "spawn"),
        ):
            with (
                self.subTest(context=expected_context),
                patch.dict(os.environ, temp_env, clear=True),
                patch.object(tempfile, "tempdir", "/tmp"),
                patch.object(multiprocessing, "get_all_start_methods", return_value=methods),
                patch.object(gym.vector, "AsyncVectorEnv") as vector,
            ):
                make_vec_env(1, seed=0)
                self.assertEqual(vector.call_args.kwargs["context"], expected_context)
                for variable in ("TMPDIR", "TMP", "TEMP"):
                    self.assertEqual(os.environ[variable], SCRATCH_DIR)
                self.assertEqual(tempfile.gettempdir(), SCRATCH_DIR)

    def test_legacy_and_direct_episode_stats_masks(self):
        old = np.array([
            {"episode": {"r": np.array([100.0]), "l": np.array([12])}},
            None,
            {"episode": {"r": -25.0, "l": 5}},
        ], dtype=object)
        infos = {
            "final_info": old,
            "_final_info": np.array([True, True, False]),
            "episode": {"r": np.array([0.0, 42.0, 0.0]), "l": np.array([0, 6, 0])},
            "_episode": np.array([False, True, False]),
        }
        self.assertEqual(extract_episode_stats(infos), [(100.0, 12), (42.0, 6)])
        info = {"final_info": dict(episode=infos["episode"], _episode=infos["_episode"]),
                "_final_info": np.array([True, False, True])}
        self.assertEqual(extract_episode_stats(info), [])

    def test_next_step_only_vector_compatibility(self):
        # Gymnasium 1.0 defaults to NextStep and has no AutoresetMode enum.
        with patch.object(gym.vector, "AutoresetMode", None), patch.object(gym, "__version__", "1.0.0"):
            for mode in ("sync", "async"):
                with self.subTest(mode=mode), closing(make_vec_env(
                    2, 0, max_episode_steps=1, noop_max=0, vec_mode=mode,
                )) as envs:
                    envs.reset(seed=0)
                    for _ in range(2):
                        _, _, terminated, truncated, infos = envs.step(np.zeros(2, dtype=int))
                        self.assertTrue(truncated.all())
                        self.assertEqual(extract_episode_stats(infos), [(0, 1)] * 2)
                        self.assertEqual(set(final_observations(infos, terminated | truncated)), {0, 1})


class StatisticsTests(unittest.TestCase):
    def test_running_moments_and_round_trip(self):
        samples = np.arange(36, dtype=np.uint8).reshape(12, 3)
        rms = RunningMeanStd((3,), epsilon=0)
        rms.update(samples[:4])
        rms.update_from_moments(samples[4:8].mean(0), samples[4:8].var(0), 4)
        resumed = RunningMeanStd((3,))
        resumed.load_state_dict(rms.state_dict())
        for item in (rms, resumed):
            item.update(samples[8:])
            np.testing.assert_allclose(item.mean, samples.mean(0))
            np.testing.assert_allclose(item.var, samples.var(0))
            self.assertEqual(item.count, 12)
        np.testing.assert_array_equal(rms.mean, resumed.mean)
        scalar = RunningMeanStd()
        scalar.update(np.array([10.0, 20.0]))
        self.assertEqual(scalar.mean.shape, ())
        self.assertAlmostEqual(scalar.mean.item(), 30 / 2.0001)

    def test_reward_filter_round_trip(self):
        forward = RewardForwardFilter(0.9)
        values = np.array([1.0, 2.0])
        np.testing.assert_allclose(forward.update(values), [1, 2])
        values[:] = -9.0
        np.testing.assert_allclose(forward.update(np.array([3.0, 0.0])), [3.9, 1.8])
        resumed = RewardForwardFilter(0.0)
        resumed.load_state_dict(forward.state_dict())
        next_rewards = np.array([2.0, -1.0])
        np.testing.assert_allclose(resumed.update(next_rewards), [5.51, 0.62])
        np.testing.assert_array_equal(resumed.rewems, forward.update(next_rewards))


class AlgorithmTests(unittest.TestCase):
    def test_predictor_update_proportion_defaults_and_override(self):
        for num_envs, expected in ((32, 1.0), (128, 0.25)):
            with self.subTest(num_envs=num_envs):
                args, _ = parse_args(["--num-envs", str(num_envs)])
                self.assertEqual(args.update_proportion, expected)
        args, _ = parse_args(["--num-envs", "128", "--update-proportion", "0.5"])
        self.assertEqual(args.update_proportion, 0.5)
        checkpoint = {"version": 1, "config": vars(args)}
        with patch("hw4_montezuma.train_ppo_rnd.torch.load", return_value=checkpoint):
            inherited, _ = parse_args(["--resume", "latest_model.pt"])
            self.assertEqual(inherited.update_proportion, 0.5)
            overridden, _ = parse_args(["--resume", "latest_model.pt", "--update-proportion", "0.0"])
            self.assertEqual(overridden.update_proportion, 0.0)

    def test_policy_shapes_consistent_scaling_and_determinism(self):
        agent = PPOAgent(18)
        obs = torch.randint(0, 256, (3, *OBS_SHAPE), dtype=torch.uint8)
        with torch.no_grad():
            action, log_prob, entropy, ext, intr = agent.get_action_and_value(obs, deterministic=True)
            self.assertEqual(action.shape, (3,))
            self.assertEqual(log_prob.shape, (3,))
            self.assertEqual(entropy.shape, (3,))
            self.assertEqual(ext.shape, (3, 1))
            self.assertEqual(intr.shape, (3, 1))
            torch.testing.assert_close(agent.get_value(obs.float()), (ext, intr))
            torch.testing.assert_close(agent.get_action_and_value(obs, action)[1], log_prob)
            best = agent.actor(agent.network(obs.float() / 255.0)).argmax(dim=1)
            torch.testing.assert_close(action, best)

    def test_rnd_shapes_frozen_target_and_predictor_gradients(self):
        rnd = RNDModel(output_dim=32)
        frames = torch.randn(3, 1, 84, 84, requires_grad=True)
        prediction, target = rnd(frames)
        self.assertEqual(prediction.shape, (3, 32))
        self.assertEqual(target.shape, (3, 32))
        self.assertFalse(target.requires_grad)
        (prediction - target).square().mean().backward()
        self.assertTrue(all(p.grad is not None for p in rnd.predictor.parameters()))
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in rnd.target.parameters()))

    def test_empty_predictor_mask_skips_adam_update(self):
        args, _ = parse_args(["--update-proportion", "1.0", "--update-epochs", "1", "--num-minibatches", "2"])
        device = torch.device("cpu")
        agent = PPOAgent(2)
        intrinsic = IntrinsicReward(RNDModel(output_dim=32), args.int_gamma)
        predictor = list(intrinsic.model.predictor.parameters())
        parameters = [*agent.parameters(), *predictor]
        optimizer = torch.optim.Adam(parameters, lr=args.learning_rate, eps=1e-5)
        observations = torch.randint(0, 256, (2, 2, *OBS_SHAPE), dtype=torch.uint8)
        with torch.no_grad():
            actions, log_probs, _, _, _ = agent.get_action_and_value(observations.flatten(0, 1))
        rollout = Rollout(
            observations, actions.reshape(2, 2), log_probs.reshape(2, 2), torch.ones(2, 2),
            torch.tensor([[1.0, 0.0], [0.0, 1.0]]), torch.ones(2, 2), observations[:, :, -1:], 0.0,
        )
        losses = optimize(agent, intrinsic, optimizer, parameters, rollout, args, device)
        self.assertGreater(losses["rnd_loss"], 0.0)
        self.assertTrue(any(torch.count_nonzero(optimizer.state[p]["exp_avg"]) > 0 for p in predictor))
        before = [p.detach().clone() for p in predictor]

        args.update_proportion = 0.0
        with patch.object(intrinsic.model, "forward", wraps=intrinsic.model.forward) as forward:
            losses = optimize(agent, intrinsic, optimizer, parameters, rollout, args, device)
        forward.assert_not_called()
        self.assertEqual(losses["rnd_loss"], 0.0)
        for actual, expected in zip(predictor, before, strict=True):
            self.assertIsNone(actual.grad)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_rnd_uses_autoreset_frames(self):
        args, _ = parse_args(["--num-envs", "2", "--obs-norm-init-steps", "1"])
        device = torch.device("cpu")
        reset_obs = np.stack([np.full(OBS_SHAPE, value, dtype=np.uint8) for value in (10, 20)])
        final_obs = np.full_like(reset_obs, 200)
        env = SimpleNamespace(
            single_action_space=gym.spaces.Discrete(2),
            step=lambda actions: (
                reset_obs.copy(), np.zeros(2), np.array([True, False]), np.array([False, True]),
                {"final_obs": final_obs},
            ),
        )
        intrinsic = IntrinsicReward(RNDModel(output_dim=32), args.int_gamma)
        expected_frames = torch.from_numpy(reset_obs[:, -1:])
        expected_rms = RunningMeanStd(expected_frames.shape[1:])
        expected_rms.update(expected_frames.numpy())
        warm_up_observations(env, intrinsic, args)
        np.testing.assert_array_equal(intrinsic.obs_rms.mean, expected_rms.mean)

        normalizer = observation_normalizer(intrinsic.obs_rms, device)
        with patch.object(intrinsic.model, "forward", wraps=intrinsic.model.forward) as forward:
            rollout, _, _ = collect_rollout(env, PPOAgent(2), intrinsic, reset_obs, 1, args, device)
        forward.assert_called_once()
        torch.testing.assert_close(forward.call_args.args[0], normalize_frames(expected_frames, normalizer))
        torch.testing.assert_close(rollout.next_frames[0], expected_frames)
        expected_rms.update(expected_frames.numpy())
        np.testing.assert_array_equal(intrinsic.obs_rms.mean, expected_rms.mean)

    def test_extrinsic_bootstrap_uses_only_valid_final_observations(self):
        def frames(values):
            return np.stack([np.full(OBS_SHAPE, value, dtype=np.uint8) for value in values])

        class Critic:
            def get_value(self, obs):
                values = obs[:, 0, 0, 0].float().unsqueeze(1)
                return values, values

            def get_action_and_value(self, obs):
                ext, intr = self.get_value(obs)
                z = torch.zeros(len(obs))
                return z.long(), z, z, ext, intr

        class VecEnv:
            def step(self, actions):
                return next(self.transitions)

        env = VecEnv()
        final = [frames([5])[0], frames([7])[0], None, frames([9])[0]]
        env.transitions = iter([
            (frames([30, 31, 32, 33]), np.array([8, -8, 3, 4]),
             np.array([True, False, False, True]), np.array([False, True, True, True]),
             {"final_obs": final, "_final_obs": np.array([True, True, False, True])}),
            (frames([40, 41, 42, 43]), np.zeros(4), np.zeros(4, bool), np.zeros(4, bool), {}),
        ])
        args = SimpleNamespace(num_envs=4, no_clip_ext_reward=False, gamma=0.5, gae_lambda=0.95)
        rollout, _, _ = collect_rollout(env, Critic(), None, frames([2] * 4), 2, args, torch.device("cpu"))
        torch.testing.assert_close(rollout.returns_ext, torch.tensor([
            [1.0, 2.5, 1.0, 1.0], [20.0, 20.5, 21.0, 21.5],
        ]))

    def test_intrinsic_trace_crosses_episode_boundaries(self):
        rewards = torch.tensor([[1.0], [2.0]])
        values = torch.zeros_like(rewards)
        next_values = torch.tensor([[4.0], [5.0]])
        continuing = compute_gae(rewards, values, next_values, torch.ones_like(rewards), 0.5, 1.0)
        episodic = compute_gae(rewards, values, next_values, torch.tensor([[False], [True]]), 0.5, 1.0)
        torch.testing.assert_close(continuing, torch.tensor([[5.25], [4.5]]))
        torch.testing.assert_close(episodic, torch.tensor([[3.0], [4.5]]))


class EvaluationTests(unittest.TestCase):
    def test_invalid_scoring_frame_does_not_replace_visible_gameplay(self):
        blank = np.zeros((210, 160, 3), dtype=np.uint8)
        visible = blank.copy()
        visible[60:80, 50:70] = (80, 160, 240)
        color_flash = np.empty_like(visible)
        color_flash[:] = (160, 0, 0)

        class ScreenshotEnv(ScoringEnv):
            def __init__(self, final_frame, death, first_reward):
                super().__init__(render_mode="rgb_array")
                self.ale = self
                self.frames = (blank, visible, final_frame)
                self.death = death
                self.first_reward = first_reward

            def render(self):
                return self.frames[self.steps]

            def step(self, action):
                obs, reward, terminated, truncated, info = super().step(action)
                if self.steps == 1:
                    reward = self.first_reward
                return obs, reward, terminated, truncated, info

            def getRAM(self):
                ram = np.zeros(128, dtype=np.uint8)
                ram[55] = self.death and self.steps == 2
                return ram

        with tempfile.TemporaryDirectory(dir=SCRATCH_DIR) as directory:
            root = Path(directory)
            checkpoint = root / "model.pt"
            torch.save({"agent": PPOAgent(2).state_dict()}, checkpoint)
            for label, env_id, frame, death, first_reward in (
                ("black", ENV_ID, blank, False, 100.0),
                ("color flash", ENV_ID, color_flash, False, 100.0),
                ("death", ENV_ID, np.flip(visible, axis=0), True, 100.0),
                ("progress", ENV_ID, blank, False, 0.0),
                ("fallback", "MonteTest/Scoring-v0", blank, False, 0.0),
            ):
                with self.subTest(frame=label):
                    env = AtariPreprocessWrapper(gym.wrappers.RecordEpisodeStatistics(
                        ScreenshotEnv(frame, death, first_reward),
                    ))
                    args = SimpleNamespace(
                        checkpoint=checkpoint, env_id=env_id, max_episode_steps=None, output_dir=root / label,
                        eval_episodes=1, torch_threads=1, seed=42, device="cpu", deterministic=True,
                    )
                    with (
                        patch("hw4_montezuma.eval_and_plot.make_montezuma_env", return_value=env),
                        redirect_stdout(io.StringIO()),
                    ):
                        summary = evaluate(args)
                    self.assertEqual(summary["max_episode_return"], first_reward + 300.0)
                    with Image.open(args.output_dir / "best_screenshot.png") as picture:
                        np.testing.assert_array_equal(np.asarray(picture)[::3, ::3], visible)


class SmokeTests(unittest.TestCase):
    def run_cli(self, *arguments):
        env = {
            **os.environ, "TMPDIR": SCRATCH_DIR, "TMP": SCRATCH_DIR, "TEMP": SCRATCH_DIR,
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        result = subprocess.run(
            [sys.executable, *map(str, arguments)], cwd=ROOT, env=env,
            capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotIn("is multi-threaded, use of fork()", result.stderr)
        return result.stdout

    @staticmethod
    def read_csv(path):
        with path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            return tuple(reader.fieldnames or ()), list(reader)

    def test_training_both_modes_resume_and_evaluation(self):
        with tempfile.TemporaryDirectory(dir=SCRATCH_DIR) as directory:
            root = Path(directory)
            for mode in ("rnd", "vanilla"):
                with self.subTest(mode=mode):
                    run = root / mode
                    entrypoint = (
                        ("-m", "hw4_montezuma.train_ppo_rnd") if mode == "rnd"
                        else ("hw4_montezuma/train_ppo_rnd.py",)
                    )
                    settings = (
                        "--mode", mode, "--num-envs", 2, "--num-steps", 3,
                        "--vec-mode", "async" if mode == "rnd" else "sync",
                        "--max-episode-steps", 4, "--noop-max", 1, "--device", "cpu",
                        "--obs-norm-init-steps", 2, "--update-epochs", 1, "--num-minibatches", 2,
                        "--update-proportion", 1.0, "--save-interval", 1,
                    )
                    self.run_cli(*entrypoint, *settings, "--output-dir", run, "--total-timesteps", 6)
                    latest = run / "latest_model.pt"
                    initial = torch.load(latest, map_location="cpu", weights_only=True)
                    self.assertEqual(initial["update"], 1)
                    self.assertEqual(initial["global_step"], 6)
                    # Simulate an interrupted run with a CSV row newer than latest_model.pt.
                    with (run / "metrics.csv").open("a", encoding="utf-8") as stream:
                        stream.write("2,8,9,1,0,0,0,1,1,1,1\n")
                    self.run_cli(*entrypoint, "--resume", latest, "--total-timesteps", 12)
                    header, episodes = self.read_csv(run / "episodes.csv")
                    self.assertEqual(header, EPISODE_COLUMNS)
                    self.assertEqual([int(row["episode_idx"]) for row in episodes], [1, 2, 3, 4])
                    self.assertEqual({int(row["episode_length"]) for row in episodes}, {4})
                    self.assertEqual([int(row["global_step"]) for row in episodes], [6, 6, 12, 12])
                    header, metrics = self.read_csv(run / "metrics.csv")
                    self.assertEqual(header, METRIC_COLUMNS)
                    self.assertEqual([int(row["update"]) for row in metrics], [1, 2])
                    self.assertEqual([int(row["global_step"]) for row in metrics], [6, 12])
                    for row in metrics:
                        for key in ("pg_loss", "v_loss", "rnd_loss", "entropy", "mean_int_reward"):
                            self.assertTrue(math.isfinite(float(row[key])), (key, row))
                    self.assertEqual(json.loads((run / "config.json").read_text())["mode"], mode)
                    self.assertTrue((run / "best_model.pt").is_file())
                    resumed = torch.load(latest, map_location="cpu", weights_only=True)
                    self.assertTrue(all(parameter.isfinite().all() for parameter in resumed["agent"].values()))
                    if mode == "vanilla":
                        self.assertIsNone(resumed["intrinsic"])
                        self.assertEqual(float(metrics[1]["rnd_loss"]), 0.0)
                        self.assertEqual(float(metrics[1]["mean_int_reward"]), 0.0)
                        continue

                    self.assertGreater(float(metrics[1]["rnd_loss"]), 0.0)
                    self.assertGreater(float(metrics[1]["mean_int_reward"]), 0.0)
                    self.assertEqual(resumed["intrinsic"]["obs_rms"]["count"], 16.0001)
                    self.assertTrue(all(p.isfinite().all() for p in resumed["intrinsic"]["model"].values()))
                    uninterrupted_dir = root / "uninterrupted"
                    self.run_cli(
                        *entrypoint, *settings, "--output-dir", uninterrupted_dir, "--total-timesteps", 12,
                    )
                    uninterrupted = torch.load(
                        uninterrupted_dir / "latest_model.pt", map_location="cpu", weights_only=True,
                    )
                    torch.testing.assert_close(resumed["agent"], uninterrupted["agent"], atol=0, rtol=0)
                    torch.testing.assert_close(resumed["intrinsic"], uninterrupted["intrinsic"], atol=0, rtol=0)
                    self.assertEqual(resumed["environments"], uninterrupted["environments"])

            screenshot = root / "best_screenshot.png"
            plot = root / "learning_curve.png"
            stdout = self.run_cli(
                "-m", "hw4_montezuma.eval_and_plot", "--checkpoint", root / "rnd/latest_model.pt",
                "--eval-episodes", 2, "--device", "cpu", "--deterministic", "--output-dir", root,
                "--run", f"RND:{root / 'rnd/episodes.csv'}",
                "--run", f"PPO:{root / 'vanilla/episodes.csv'}", "--plot-out", plot,
            )
            summary = json.loads((root / "eval_summary.json").read_text())
            self.assertEqual(summary, json.loads(stdout))
            self.assertEqual(summary["eval_episodes"], 2)
            self.assertTrue(summary["deterministic"])
            self.assertEqual({episode["episode_length"] for episode in summary["episodes"]}, {4})
            with Image.open(screenshot) as picture:
                self.assertEqual(picture.mode, "RGB")
                self.assertEqual(picture.size, (480, 630))
                pixels = np.asarray(picture)
                self.assertTrue(np.any(pixels != pixels[0, 0]))
                np.testing.assert_array_equal(pixels, np.repeat(np.repeat(pixels[::3, ::3], 3, 0), 3, 1))
            with Image.open(plot) as picture:
                self.assertAlmostEqual(picture.info["dpi"][0], 300, delta=0.01)
                pixels = np.asarray(picture)
                self.assertTrue(np.any(pixels != pixels[0, 0]))

    def test_empty_and_short_learning_curves(self):
        np.testing.assert_allclose(rolling_mean(np.array([1.0, 3.0, 7.0]), 2), [1, 2, 5])
        with tempfile.TemporaryDirectory(dir=SCRATCH_DIR) as directory:
            root = Path(directory)
            empty = root / "empty.csv"
            empty.touch()
            short = root / "short.csv"
            short.write_text(",".join(EPISODE_COLUMNS) + "\n4,1,100,2,2.2\n", encoding="utf-8")
            plot = root / "empty.png"
            with patch.dict(os.environ, {"MPLCONFIGDIR": "/tmp/montezuma-matplotlib"}):
                plot_runs([("Empty", empty)], plot)
                self.assertEqual(os.environ["MPLCONFIGDIR"], str(Path(SCRATCH_DIR) / "montezuma-matplotlib"))
            with Image.open(plot) as picture:
                self.assertEqual(picture.format, "PNG")
            for axis in ("steps", "episodes", "time"):
                plot = root / f"{axis}.png"
                plot_runs([("Empty", empty), ("Short", short)], plot, x_axis=axis)
                with Image.open(plot) as picture:
                    self.assertEqual(picture.format, "PNG")


if __name__ == "__main__":
    unittest.main()
