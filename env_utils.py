"""Atari environment construction, vector info handling, and running statistics."""

from collections import deque
from dataclasses import dataclass
import multiprocessing
import os
from pathlib import Path
import tempfile
from time import perf_counter

import ale_py
import cv2
import gymnasium as gym
import numpy as np

ENV_ID = "ALE/MontezumaRevenge-v5"
OBS_SHAPE = (4, 84, 84)
FRAME_SHAPE = (1, 84, 84)
SCRATCH_DIR = Path("/mnt/public2/suheng/tmp")


class NoopResetWrapper(gym.Wrapper):
    """Randomize episode starts with uniformly sampled no-op actions."""

    def __init__(self, env: gym.Env, noop_max: int = 30):
        super().__init__(env)
        if noop_max < 1:
            raise ValueError("noop_max must be positive")
        self.noop_max = noop_max

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        count = int(self.unwrapped.np_random.integers(1, self.noop_max + 1))
        for _ in range(count):
            obs, _, terminated, truncated, step_info = self.env.step(0)
            if terminated or truncated:
                obs, info = self.env.reset(options=options)
            else:
                info.update(step_info)
        return obs, info


class AtariPreprocessWrapper(gym.ObservationWrapper):
    """Resize an RGB observation and retain the latest four frames."""

    def __init__(self, env: gym.Env, *, initial_seed: int | None = None):
        super().__init__(env)
        self.observation_space = gym.spaces.Box(0, 255, OBS_SHAPE, dtype=np.uint8)
        self.frames = deque(maxlen=OBS_SHAPE[0])
        self._initial_seed = initial_seed

    @staticmethod
    def _frame(rgb: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        return cv2.resize(gray, (84, 84), interpolation=cv2.INTER_AREA)

    def reset(self, *, seed=None, options=None):
        if seed is None:
            seed = self._initial_seed
        rgb, info = self.env.reset(seed=seed, options=options)
        self._initial_seed = None
        frame = self._frame(rgb)
        self.frames.clear()
        self.frames.extend([frame] * self.frames.maxlen)
        return np.stack(self.frames), info

    def observation(self, observation: np.ndarray) -> np.ndarray:
        self.frames.append(self._frame(observation))
        return np.stack(self.frames)

    def _episode_wrappers(self):
        env = self.env
        wrappers = []
        while isinstance(env, gym.Wrapper):
            if isinstance(env, (gym.wrappers.TimeLimit, gym.wrappers.RecordEpisodeStatistics)):
                wrappers.append(env)
            env = env.env
        return wrappers

    @property
    def training_state(self) -> dict:
        """Snapshot the emulator, frame stack, and in-flight episode bookkeeping."""
        base = self.unwrapped
        counters = []
        for wrapper in self._episode_wrappers():
            if isinstance(wrapper, gym.wrappers.TimeLimit):
                counters.append({"_elapsed_steps": wrapper._elapsed_steps})
            else:
                counters.append({
                    "episode_returns": float(np.asarray(wrapper.episode_returns).item()),
                    "episode_lengths": int(np.asarray(wrapper.episode_lengths).item()),
                    "episode_count": wrapper.episode_count,
                })
        return {
            "ale": base.ale.cloneSystemState().serialize(),
            "rng": base.np_random.bit_generator.state,
            "observation": np.stack(self.frames).tobytes(),
            "counters": counters,
        }

    @training_state.setter
    def training_state(self, state: dict) -> None:
        base = self.unwrapped
        base.ale.restoreSystemState(ale_py.ALEState(state["ale"]))
        base.np_random.bit_generator.state = state["rng"]
        self.frames.clear()
        self.frames.extend(np.frombuffer(state["observation"], dtype=np.uint8).reshape(OBS_SHAPE))
        for wrapper, counters in zip(self._episode_wrappers(), state["counters"], strict=True):
            for key, value in counters.items():
                previous = getattr(wrapper, key)
                # Gymnasium 0.29 stores statistics for single environments in length-one arrays.
                if isinstance(previous, np.ndarray):
                    previous.fill(value)
                else:
                    setattr(wrapper, key, value)
            if isinstance(wrapper, gym.wrappers.RecordEpisodeStatistics):
                start_times = getattr(wrapper, "episode_start_times", None)
                if start_times is None:
                    wrapper.episode_start_time = perf_counter()
                else:
                    start_times.fill(perf_counter())


def make_montezuma_env(
    env_id: str = ENV_ID,
    seed: int = 0,
    render_mode: str | None = None,
    max_episode_steps: int = 4500,
    noop_max: int = 30,
    repeat_action_probability: float = 0.25,
) -> gym.Env:
    if hasattr(gym, "register_envs"):
        gym.register_envs(ale_py)
    # ALE v5 sets frameskip=4 itself.
    env = gym.make(env_id, render_mode=render_mode, repeat_action_probability=repeat_action_probability)
    if max_episode_steps > 0:
        env = gym.wrappers.TimeLimit(env, max_episode_steps=max_episode_steps)
    env = gym.wrappers.RecordEpisodeStatistics(env)
    if noop_max > 0:
        env = NoopResetWrapper(env, noop_max)
    env = AtariPreprocessWrapper(env, initial_seed=seed)
    env.action_space.seed(seed)
    env.observation_space.seed(seed)
    return env


@dataclass(frozen=True)
class AtariEnvFactory:
    """Callable used in vector workers, including under spawn and forkserver."""

    env_id: str
    seed: int
    max_episode_steps: int
    noop_max: int
    repeat_action_probability: float
    manual_autoreset: bool = False

    def __call__(self) -> gym.Env:
        env = make_montezuma_env(
            self.env_id, seed=self.seed, max_episode_steps=self.max_episode_steps,
            noop_max=self.noop_max, repeat_action_probability=self.repeat_action_probability,
        )
        return _SameStepEnv(env) if self.manual_autoreset else env


class _SameStepEnv(gym.Wrapper):
    """Provide SameStep on Gymnasium 1.0, whose vectors only offer NextStep."""

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if terminated or truncated:
            reset_obs, reset_info = self.env.reset()
            info = dict(
                reset_info, final_obs=obs, final_info=info,
                same_step_terminated=terminated, same_step_truncated=truncated,
            )
            obs = reset_obs
        # The vector must not schedule a second reset on its next step.
        return obs, reward, False, False, info


def _restore_done_flags(transition):
    obs, rewards, terminated, truncated, infos = transition
    for flag, array in (("same_step_terminated", terminated), ("same_step_truncated", truncated)):
        if flag in infos:
            array[:] = infos.pop(flag)
            infos.pop(f"_{flag}")
    return obs, rewards, terminated, truncated, infos


class _SameStepSyncVectorEnv(gym.vector.SyncVectorEnv):
    def step(self, actions):
        return _restore_done_flags(super().step(actions))


class _SameStepAsyncVectorEnv(gym.vector.AsyncVectorEnv):
    def step_wait(self, timeout=None):
        return _restore_done_flags(super().step_wait(timeout))


def make_vec_env(
    num_envs: int,
    seed: int,
    env_id: str = ENV_ID,
    max_episode_steps: int = 4500,
    noop_max: int = 30,
    repeat_action_probability: float = 0.25,
    vec_mode: str = "async",
    *,
    context: str | None = None,
) -> gym.vector.VectorEnv:
    if num_envs < 1:
        raise ValueError("num_envs must be positive")
    # Gymnasium 0.29 uses SameStep implicitly. Gymnasium 1.1+ lets us select it.
    mode = getattr(gym.vector, "AutoresetMode", None)
    kwargs = {"autoreset_mode": mode.SAME_STEP} if mode is not None else {}
    manual_autoreset = mode is None and gym.__version__.split(".")[:2] == ["1", "0"]
    factories = [
        AtariEnvFactory(
            env_id, seed + index, max_episode_steps, noop_max,
            repeat_action_probability, manual_autoreset,
        )
        for index in range(num_envs)
    ]
    if vec_mode == "async":
        if context is None:
            context = "forkserver" if "forkserver" in multiprocessing.get_all_start_methods() else "spawn"
        tmpdir = Path(os.environ.get("TMPDIR") or "/tmp").resolve()
        if tmpdir.is_relative_to(Path("/tmp").resolve()) and SCRATCH_DIR.is_dir():
            for variable in ("TMPDIR", "TMP", "TEMP"):
                os.environ[variable] = str(SCRATCH_DIR)
            # tempfile may have cached its directory before the environment changed.
            tempfile.tempdir = None
        vector = _SameStepAsyncVectorEnv if manual_autoreset else gym.vector.AsyncVectorEnv
        return vector(factories, context=context, **kwargs)
    if vec_mode == "sync":
        vector = _SameStepSyncVectorEnv if manual_autoreset else gym.vector.SyncVectorEnv
        return vector(factories, **kwargs)
    raise ValueError(f"Unknown vector environment mode: {vec_mode}")


def extract_episode_stats(infos: dict) -> list[tuple[float, int]]:
    """Return completed episode (score, length) pairs in environment index order."""
    episodes = {}

    def read_arrays(info, outer_mask=True):
        if "episode" in info:
            episode = info["episode"]
            returns = np.atleast_1d(episode["r"])
            lengths = np.atleast_1d(episode["l"])
            mask = np.asarray(info.get("_episode", True), dtype=bool) & outer_mask
            for index in np.flatnonzero(np.broadcast_to(mask, returns.shape)):
                episodes[int(index)] = float(returns[index]), int(lengths[index])

    read_arrays(infos)
    final_info = infos.get("final_info")
    final_mask = np.asarray(infos.get("_final_info", True), dtype=bool)
    if isinstance(final_info, dict):
        read_arrays(final_info, final_mask)
    elif final_info is not None:
        for index in np.flatnonzero(np.broadcast_to(final_mask, (len(final_info),))):
            info = final_info[index]
            if info is not None and "episode" in info:
                episode = info["episode"]
                episodes[int(index)] = (
                    float(np.asarray(episode["r"]).item()),
                    int(np.asarray(episode["l"]).item()),
                )
    return [episodes[index] for index in sorted(episodes)]


def final_observations(infos: dict, done: np.ndarray) -> dict[int, np.ndarray]:
    """Get actual last observations for completed same-step autoreset transitions."""
    observations = {}
    for key in ("final_observation", "final_obs"):
        if key in infos:
            mask = done & np.asarray(infos.get(f"_{key}", True), dtype=bool)
            observations.update({
                int(index): infos[key][index]
                for index in np.flatnonzero(mask)
                if infos[key][index] is not None
            })
    return observations


class RunningMeanStd:
    """Float64 population moments updated with the parallel Chan formula."""

    def __init__(self, shape=(), epsilon: float = 1e-4):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = float(epsilon)

    def update(self, x: np.ndarray) -> None:
        x = np.asarray(x)
        if x.ndim != self.mean.ndim + 1 or x.shape[1:] != self.mean.shape:
            raise ValueError(f"Expected samples of shape {self.mean.shape}, got {x.shape}")
        if len(x):
            self.update_from_moments(
                x.mean(axis=0, dtype=np.float64), x.var(axis=0, dtype=np.float64), len(x)
            )

    def update_from_moments(self, batch_mean, batch_var, batch_count: float) -> None:
        if batch_count == 0:
            return
        total = self.count + batch_count
        delta = batch_mean - self.mean
        mean = self.mean + delta * (batch_count / total)
        m2 = self.var * self.count + batch_var * batch_count
        m2 += delta**2 * (self.count * batch_count / total)
        self.mean = np.asarray(mean, dtype=np.float64)
        self.var = np.asarray(m2 / total, dtype=np.float64)
        self.count = total

    def state_dict(self) -> dict:
        return {"mean": self.mean.copy(), "var": self.var.copy(), "count": self.count}

    def load_state_dict(self, state: dict) -> None:
        mean = np.array(state["mean"], dtype=np.float64, copy=True)
        var = np.array(state["var"], dtype=np.float64, copy=True)
        if mean.shape != self.mean.shape or var.shape != self.var.shape:
            raise ValueError(f"Running statistics require shape {self.mean.shape}")
        self.mean, self.var, self.count = mean, var, float(state["count"])


class RewardForwardFilter:
    """Maintain a discounted sum across transitions for each environment."""

    def __init__(self, gamma: float):
        self.gamma = float(gamma)
        self.rewems: np.ndarray | None = None

    def update(self, rews: np.ndarray) -> np.ndarray:
        rews = np.asarray(rews, dtype=np.float64)
        if self.rewems is None:
            self.rewems = rews.copy()
        else:
            if self.rewems.shape != rews.shape:
                raise ValueError("Reward shape changed during filtering")
            self.rewems = self.rewems * self.gamma + rews
        return self.rewems

    def state_dict(self) -> dict:
        return {"gamma": self.gamma, "rewems": None if self.rewems is None else self.rewems.copy()}

    def load_state_dict(self, state: dict) -> None:
        self.gamma = float(state["gamma"])
        rews = state["rewems"]
        self.rewems = None if rews is None else np.array(rews, dtype=np.float64, copy=True)
