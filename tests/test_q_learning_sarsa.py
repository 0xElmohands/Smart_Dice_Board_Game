"""Tests for Q-Learning and SARSA, including the hand-computed difference."""

import numpy as np
import pytest

from algorithms.q_learning import QLearningAgent
from algorithms.sarsa import SarsaAgent


def prepared(cls):
    agent = cls(n_states=3, alpha=0.5, gamma=0.9)
    agent.q_table[1] = [0, 0, 4.0, 0, 2.0, 0]
    return agent


def test_q_learning_uses_max_of_next_state():
    agent = prepared(QLearningAgent)
    agent.update(0, 1, -1.0, 1, next_action=4, terminated=False)
    assert agent.q_table[0, 1] == pytest.approx(0.5 * (-1.0 + 0.9 * 4.0))  # 1.3


def test_q_learning_ignores_next_action():
    a, b = prepared(QLearningAgent), prepared(QLearningAgent)
    a.update(0, 1, -1.0, 1, next_action=4, terminated=False)
    b.update(0, 1, -1.0, 1, next_action=None, terminated=False)
    assert a.q_table[0, 1] == b.q_table[0, 1]


def test_sarsa_uses_actual_next_action():
    agent = prepared(SarsaAgent)
    agent.update(0, 1, -1.0, 1, next_action=4, terminated=False)
    assert agent.q_table[0, 1] == pytest.approx(0.5 * (-1.0 + 0.9 * 2.0))  # 0.4


def test_sarsa_requires_next_action_when_not_terminated():
    agent = prepared(SarsaAgent)
    with pytest.raises(ValueError):
        agent.update(0, 1, -1.0, 1, next_action=None, terminated=False)


def test_sarsa_terminated_needs_no_next_action():
    agent = prepared(SarsaAgent)
    agent.update(0, 1, 100.0, 1, next_action=None, terminated=True)
    assert agent.q_table[0, 1] == pytest.approx(50.0)


@pytest.mark.parametrize("cls", [QLearningAgent, SarsaAgent])
def test_terminated_ignores_next_state_values(cls):
    agent = prepared(cls)
    agent.update(0, 1, -1.0, 1, next_action=2, terminated=True)
    assert agent.q_table[0, 1] == pytest.approx(-0.5)


@pytest.mark.parametrize("cls", [QLearningAgent, SarsaAgent])
def test_truncated_bootstraps(cls):
    agent = prepared(cls)
    agent.update(0, 1, -1.0, 1, next_action=2, terminated=False)  # a'=2 has Q=4
    assert agent.q_table[0, 1] == pytest.approx(0.5 * (-1.0 + 0.9 * 4.0))


def test_algorithms_differ_when_next_action_is_not_greedy():
    q, s = prepared(QLearningAgent), prepared(SarsaAgent)
    q.update(0, 1, -1.0, 1, next_action=4, terminated=False)
    s.update(0, 1, -1.0, 1, next_action=4, terminated=False)
    assert q.q_table[0, 1] != s.q_table[0, 1]


def test_sarsa_equals_q_learning_when_next_action_is_greedy():
    q, s = prepared(QLearningAgent), prepared(SarsaAgent)
    q.update(0, 1, -1.0, 1, next_action=2, terminated=False)
    s.update(0, 1, -1.0, 1, next_action=2, terminated=False)
    assert q.q_table[0, 1] == pytest.approx(s.q_table[0, 1])


@pytest.mark.parametrize("cls", [QLearningAgent, SarsaAgent])
def test_save_load_and_class_check(cls, tmp_path):
    agent = prepared(cls)
    agent.update(0, 1, -1.0, 1, next_action=2, terminated=False)
    path = agent.save(tmp_path / "m")
    loaded = cls.load(path)
    assert np.array_equal(loaded.q_table, agent.q_table)
    other = SarsaAgent if cls is QLearningAgent else QLearningAgent
    with pytest.raises(ValueError):
        other.load(path)
