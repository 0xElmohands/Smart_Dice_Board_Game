"""SARSA: on-policy TD control.

Update: Q(s,a) <- Q(s,a) + alpha * [r + gamma * Q(s',a') - Q(s,a)]
where a' is the action the epsilon-greedy policy actually selects in s'.
"""

from __future__ import annotations

from algorithms.tabular_agent import TabularAgent


class SarsaAgent(TabularAgent):
    def _bootstrap_value(self, next_state: int, next_action: int | None) -> float:
        if next_action is None:
            raise ValueError("SARSA needs next_action (the action it will actually take).")
        return float(self.q_table[next_state, next_action])
