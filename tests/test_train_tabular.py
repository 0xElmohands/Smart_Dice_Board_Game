"""Smoke and consistency tests for the tabular training loop."""

import json

import pytest

from algorithms.q_learning import QLearningAgent
from algorithms.sarsa import SarsaAgent
from environments.snakes_ladders_env import load_board
from training.train_tabular import save_history, train_tabular

CLASSES = [QLearningAgent, SarsaAgent]


def make(cls, seed=0, board="small"):
    n = load_board(board).num_squares
    return cls(n_states=n, epsilon_decay_steps=500, seed=seed)


def run(cls, seed=0, steps=1000, interval=250):
    return train_tabular(make(cls, seed), "small", total_steps=steps,
                         eval_interval=interval, seed=seed)


@pytest.mark.parametrize("cls", CLASSES)
def test_budget_is_exact(cls):
    agent = make(cls)
    history = train_tabular(agent, "small", total_steps=1000, eval_interval=250)
    assert agent.total_steps == history["total_steps"] == 1000
    assert sum(history["episodes"]["length"]) <= 1000


def test_history_structure():
    h = run(QLearningAgent)
    n = len(h["episodes"]["length"])
    assert all(len(v) == n for v in h["episodes"].values())
    assert [e["step"] for e in h["evals"]] == [0, 250, 500, 750, 1000]
    assert h["evals"][0]["episodes"] == 0
    assert h["train_time_seconds"] >= 0 and h["eval_time_seconds"] >= 0
    assert h["agent_config"]["algorithm"] == "QLearningAgent"


def test_final_eval_added_when_budget_not_a_multiple():
    h = run(SarsaAgent, steps=1000, interval=300)
    assert [e["step"] for e in h["evals"]] == [0, 300, 600, 900, 1000]


@pytest.mark.parametrize("cls", CLASSES)
def test_same_seed_is_reproducible(cls):
    a, b = run(cls, seed=5), run(cls, seed=5)
    assert a["episodes"] == b["episodes"] and a["evals"] == b["evals"]


def test_different_seeds_differ():
    assert run(QLearningAgent, seed=1)["episodes"] != run(QLearningAgent, seed=2)["episodes"]


def test_state_count_mismatch_raises():
    with pytest.raises(ValueError):
        train_tabular(QLearningAgent(n_states=10), "small", total_steps=10)


def test_save_history_is_valid_json(tmp_path):
    path = save_history(run(QLearningAgent), tmp_path / "h.json")
    with open(path, encoding="utf-8") as f:
        loaded = json.load(f)
    assert loaded["total_steps"] == 1000
