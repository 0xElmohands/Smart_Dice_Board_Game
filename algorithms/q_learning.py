"""Q-Learning: off-policy TD control.

Update: Q(s,a) <- Q(s,a) + alpha * [r + gamma * max_a' Q(s',a') - Q(s,a)]
The target uses the greedy action in s', regardless of the action actually taken.
"""

from __future__ import annotations

from algorithms.tabular_agent import TabularAgent


class QLearningAgent(TabularAgent):
    def _bootstrap_value(self, next_state: int, next_action: int | None) -> float:
        return float(self.q_table[next_state].max())
