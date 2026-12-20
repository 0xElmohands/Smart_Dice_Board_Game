"""Tests for DRL training: SB3 truncation handling, budget, evaluation and reproducibility."""

import inspect

import numpy as np
import pytest
from stable_baselines3 import DQN
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.on_policy_algorithm import OnPolicyAlgorithm
from stable_baselines3.common.vec_env import DummyVecEnv

from environments.board import Board
from environments.snakes_ladders_env import SnakesLaddersEnv
from training.drl_callback import policy_table
from training.train_drl import ALGOS, train_drl

ALGO_NAMES = list(ALGOS)


def tiny_board():
    return Board("t", 7, {}, {})  # goal reached from square 1 only with dice 6


# ------------------------------------------------- SB3 termination/truncation handling
def test_sb3_source_handles_time_limit_truncation():
    """If this fails, the SB3 layout differs from what the code assumes: inspect the source."""
    assert "TimeLimit.truncated" in inspect.getsource(DummyVecEnv.step_wait)
    assert "TimeLimit.truncated" in inspect.getsource(OnPolicyAlgorithm.collect_rollouts)
    assert "TimeLimit.truncated" in inspect.getsource(ReplayBuffer.add)
    assert "timeouts" in inspect.getsource(ReplayBuffer._get_samples)


def test_vecenv_marks_truncation_but_not_termination():
    vec = DummyVecEnv([lambda: SnakesLaddersEnv(tiny_board(), max_episode_steps=2)])
    vec.reset()
    _, _, dones, _ = vec.step(np.array([0]))
    assert not dones[0]
    _, _, dones, infos = vec.step(np.array([0]))  # 2nd step -> truncation
    assert dones[0] and infos[0]["TimeLimit.truncated"] and "terminal_observation" in infos[0]
    _, _, dones, infos = vec.step(np.array([5]))  # 1 + 6 = goal -> termination
    assert dones[0] and not infos[0]["TimeLimit.truncated"]


def test_dqn_replay_buffer_separates_truncation_from_termination():
    env = SnakesLaddersEnv(tiny_board(), max_episode_steps=3)
    model = DQN(
        "MlpPolicy", env, buffer_size=1000, learning_starts=10**6, seed=0, device="cpu",
        exploration_initial_eps=1.0, exploration_final_eps=1.0,
    )
    model.learn(total_timesteps=400)
    buf = model.replay_buffer
    n = buf.size()
    dones, timeouts, rewards = buf.dones[:n, 0], buf.timeouts[:n, 0], buf.rewards[:n, 0]
    done_idx = np.flatnonzero(dones == 1)
    terminated = done_idx[rewards[done_idx] == 100.0]
    truncated = done_idx[rewards[done_idx] != 100.0]
    assert len(terminated) > 0 and len(truncated) > 0
    assert np.all(timeouts[terminated] == 0)  # real terminal: no bootstrapping
    assert np.all(timeouts[truncated] == 1)  # time limit: bootstrapping kept


# ------------------------------------------------------------------ policy table
@pytest.mark.parametrize("algo", ALGO_NAMES)
def test_policy_table_matches_per_step_predict(algo):
    env = SnakesLaddersEnv("small")
    model = ALGOS[algo]("MlpPolicy", env, seed=0, device="cpu")
    table = policy_table(model, 30)
    for s in range(30):
        action, _ = model.predict(np.int64(s), deterministic=True)
        assert int(action) == int(table[s])


# ------------------------------------------------------------------ training runs
@pytest.mark.parametrize("algo", ALGO_NAMES)
def test_budget_is_exact(algo):
    history, _ = train_drl(algo, "small", total_steps=2000, eval_interval=500, seed=0)
    assert history["env_steps"] == history["callback_steps"] == 2000
    assert sum(history["episodes"]["length"]) <= 2000


def test_history_structure_and_timing():
    history, _ = train_drl("a2c", "small", total_steps=1000, eval_interval=250, seed=0)
    steps = [e["step"] for e in history["evals"]]
    assert steps == [0, 250, 500, 750, 1000, 1000]
    assert [bool(e.get("final")) for e in history["evals"]] == [False] * 5 + [True]
    n = len(history["episodes"]["length"])
    assert all(len(v) == n for v in history["episodes"].values())
    assert history["train_time_seconds"] >= 0 and history["eval_time_seconds"] >= 0
    assert history["hyperparameters"]["n_steps"] == 5


def test_identical_policies_reuse_evaluation():
    history, _ = train_drl("dqn", "small", total_steps=1000, eval_interval=100, seed=0)
    evals = history["evals"]
    for prev, cur in zip(evals, evals[1:]):
        assert cur["reused"] == (cur["policy_hash"] == prev["policy_hash"])
        if cur["reused"]:
            assert cur["success_rate"] == prev["success_rate"]
            assert cur["avg_reward"] == prev["avg_reward"]


@pytest.mark.parametrize("algo", ALGO_NAMES)
def test_same_seed_is_reproducible(algo):
    a, _ = train_drl(algo, "small", total_steps=1000, eval_interval=500, seed=3)
    b, _ = train_drl(algo, "small", total_steps=1000, eval_interval=500, seed=3)
    assert a["episodes"] == b["episodes"]
    assert [e["policy_hash"] for e in a["evals"]] == [e["policy_hash"] for e in b["evals"]]


@pytest.mark.parametrize("algo", ALGO_NAMES)
def test_save_and_load_model(algo, tmp_path):
    path = tmp_path / "model"
    _, model = train_drl(algo, "small", total_steps=1000, eval_interval=500, seed=0, model_path=path)
    loaded = ALGOS[algo].load(str(path) + ".zip", device="cpu")
    assert np.array_equal(policy_table(model, 30), policy_table(loaded, 30))