"""Tests for the shared tabular agent logic."""

import numpy as np
import pytest

from algorithms.tabular_agent import TabularAgent


class DummyAgent(TabularAgent):
    """Minimal concrete agent: bootstraps with the max Q of the next state."""

    def _bootstrap_value(self, next_state, next_action):
        return float(self.q_table[next_state].max())


class OtherAgent(DummyAgent):
    pass


@pytest.mark.parametrize(
    "kwargs",
    [
        {"alpha": 0.0},
        {"alpha": 1.5},
        {"gamma": -0.1},
        {"gamma": 1.1},
        {"epsilon_start": 0.01, "epsilon_min": 0.05},
        {"epsilon_decay_steps": 0},
        {"epsilon_schedule": "cosine"},
        {"epsilon_min": 0.0},  # exponential schedule needs epsilon_min > 0
    ],
)
def test_invalid_hyperparameters_rejected(kwargs):
    with pytest.raises(ValueError):
        DummyAgent(n_states=5, **kwargs)


def test_q_table_shape_and_initial_value():
    agent = DummyAgent(n_states=30)
    assert agent.q_table.shape == (30, 6) and np.all(agent.q_table == 0.0)
    optimistic = DummyAgent(n_states=4, initial_q=2.5)
    assert np.all(optimistic.q_table == 2.5)


def test_epsilon_exponential_schedule():
    agent = DummyAgent(n_states=5, epsilon_decay_steps=1000)
    assert agent.epsilon_at(0) == pytest.approx(1.0)
    assert agent.epsilon_at(500) == pytest.approx(0.05 ** 0.5)
    assert agent.epsilon_at(1000) == pytest.approx(0.05)
    assert agent.epsilon_at(10_000) == pytest.approx(0.05)
    values = [agent.epsilon_at(t) for t in range(0, 1001, 100)]
    assert all(a > b for a, b in zip(values, values[1:]))


def test_epsilon_linear_schedule():
    agent = DummyAgent(n_states=5, epsilon_decay_steps=100, epsilon_schedule="linear")
    assert agent.epsilon_at(0) == pytest.approx(1.0)
    assert agent.epsilon_at(50) == pytest.approx(0.525)
    assert agent.epsilon_at(100) == pytest.approx(0.05)
    assert agent.epsilon_at(500) == pytest.approx(0.05)


def test_epsilon_follows_environment_steps():
    agent = DummyAgent(
        n_states=3, epsilon_start=1.0, epsilon_min=0.0,
        epsilon_decay_steps=10, epsilon_schedule="linear",
    )
    assert agent.epsilon == pytest.approx(1.0)
    for _ in range(5):
        agent.update(0, 0, -1.0, 1, None, False)
    assert agent.total_steps == 5 and agent.epsilon == pytest.approx(0.5)
    for _ in range(5):
        agent.update(0, 0, -1.0, 1, None, False)
    assert agent.epsilon == pytest.approx(0.0)


def test_greedy_tie_breaking():
    agent = DummyAgent(n_states=2, seed=0)
    assert agent.greedy_action(0) == 0  # deterministic: lowest index
    chosen = {agent.greedy_action(0, random_ties=True) for _ in range(300)}
    assert chosen == set(range(6))  # random among tied actions
    agent.q_table[0, 4] = 1.0
    assert agent.greedy_action(0) == 4
    assert all(agent.greedy_action(0, random_ties=True) == 4 for _ in range(50))


def test_select_action_fully_greedy():
    agent = DummyAgent(
        n_states=2, epsilon_start=0.0, epsilon_min=0.0, epsilon_schedule="linear", seed=0
    )
    agent.q_table[0, 3] = 1.0
    assert all(agent.select_action(0) == 3 for _ in range(50))


def test_select_action_fully_random():
    agent = DummyAgent(
        n_states=2, epsilon_start=1.0, epsilon_min=1.0, epsilon_schedule="linear", seed=0
    )
    agent.q_table[0, 3] = 1.0
    chosen = {agent.select_action(0) for _ in range(600)}
    assert chosen == set(range(6))


def test_update_terminated_has_no_bootstrap():
    agent = DummyAgent(n_states=3, alpha=0.5, gamma=0.9)
    agent.q_table[1] = [0, 0, 4.0, 0, 0, 0]  # must be ignored
    agent.update(0, 1, -1.0, 1, None, terminated=True)
    assert agent.q_table[0, 1] == pytest.approx(0.5 * -1.0)


def test_update_truncated_bootstraps():
    agent = DummyAgent(n_states=3, alpha=0.5, gamma=0.9)
    agent.q_table[1] = [0, 0, 4.0, 0, 0, 0]
    td_error = agent.update(0, 1, -1.0, 1, None, terminated=False)
    target = -1.0 + 0.9 * 4.0  # 2.6
    assert td_error == pytest.approx(target)
    assert agent.q_table[0, 1] == pytest.approx(0.5 * target)


def test_seed_reproducibility():
    a = DummyAgent(n_states=5, seed=3)
    b = DummyAgent(n_states=5, seed=3)
    c = DummyAgent(n_states=5, seed=4)
    seq_a = [a.select_action(0) for _ in range(50)]
    seq_b = [b.select_action(0) for _ in range(50)]
    seq_c = [c.select_action(0) for _ in range(50)]
    assert seq_a == seq_b and seq_a != seq_c


def test_save_and_load_roundtrip(tmp_path):
    agent = DummyAgent(
        n_states=5, alpha=0.3, gamma=0.9, epsilon_decay_steps=123,
        epsilon_schedule="linear", initial_q=1.0, seed=11,
    )
    for s in range(4):
        agent.update(s, s % 6, -1.0, s + 1, None, False)
    path = agent.save(tmp_path / "agent")
    assert path.suffix == ".npz" and path.exists()
    loaded = DummyAgent.load(path)
    assert np.array_equal(loaded.q_table, agent.q_table)
    assert loaded.total_steps == agent.total_steps == 4
    assert loaded.config() == agent.config()
    assert loaded.epsilon == pytest.approx(agent.epsilon)


def test_load_rejects_wrong_algorithm(tmp_path):
    path = DummyAgent(n_states=5).save(tmp_path / "agent.npz")
    with pytest.raises(ValueError):
        OtherAgent.load(path)
