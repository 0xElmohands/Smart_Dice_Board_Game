"""Registered paired-seed reward experiment for the original large board."""

import argparse
import json
import tempfile
from pathlib import Path

import pandas as pd

from algorithms.bfs_agent import BFSAgent
from algorithms.q_learning import QLearningAgent
from environments.rewards import ORIGINAL_REWARD, RewardConfig, compute_reward
from environments.snakes_ladders_env import SnakesLaddersEnv, load_board
from evaluation.aggregate_final import ROOT, SEEDS, STANDARD_GAP, convergence
from evaluation.trace_cycles import find_cycle, trace_policy
from game.policies import MODEL_ROOT, discover, load_policy
from training.run_drl_final import EVAL_INTERVAL, FROZEN_OVERRIDES, STEPS
from training.train_drl import train_drl
from training.train_tabular import save_history, train_tabular

OPTIMIZED = RewardConfig(goal=100, ladder=-1, normal=-1, snake=-1, invalid=-1)
ALGORITHMS = {"qlearning": "Q-Learning", "ppo": "PPO", "a2c": "A2C"}
OUTPUT = ROOT / "results" / "reward_optimization"


def validate_rewards(board):
    """Check every possible edge and replay the known loop in both conditions."""
    edges = 0
    for square in range(board.start_square, board.goal_square):
        for die in range(1, 7):
            invalid = not board.is_valid_move(square, die)
            target, event = (square, "normal") if invalid else board.resolve_landing(square + die)
            goal = target == board.goal_square
            reward = compute_reward(OPTIMIZED, invalid=invalid, reached_goal=goal, landing_event=event)
            if reward != (100 if goal else -1):
                raise ValueError(f"Unexpected reward for square {square}, die {die}: {reward}")
            edges += 1

    for config, expected in ((ORIGINAL_REWARD, 19), (OPTIMIZED, -4)):
        env = SnakesLaddersEnv(board, config)
        env.reset()
        # Reach square 94 through the real environment before replaying the loop.
        agent = BFSAgent(board)
        for die in agent.solution.dice_sequence[:-1]:
            _, _, _, _, info = env.step(die - 1)
        start = info["position"]
        rewards = []
        positions = [start]
        for die in (5, 5, 5, 6):
            _, reward, _, _, info = env.step(die - 1)
            rewards.append(reward)
            positions.append(info["position"])
        if positions != [94, 41, 46, 72, 94] or sum(rewards) != expected:
            raise ValueError(f"Unexpected known cycle: {positions}, rewards {rewards}")
    return edges


def model_name(algo):
    return "model.npz" if algo == "qlearning" else "model.zip"


def run_one(algo, seed, board, folder):
    folder.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(prefix=".pending-", dir=folder.parent) as staging:
        stage = Path(staging) / "completed"
        stage.mkdir()
        model = stage / model_name(algo)
        settings = dict(total_steps=STEPS, eval_interval=EVAL_INTERVAL, reward_config=OPTIMIZED, seed=seed)
        if algo == "qlearning":
            agent = QLearningAgent(n_states=board.num_squares, alpha=0.05, gamma=0.99,
                                   epsilon_start=1, epsilon_min=0.05, epsilon_decay_steps=50_000,
                                   epsilon_schedule="exponential", seed=seed)
            history = train_tabular(agent, board, **settings)
            agent.save(model)
        else:
            history, _ = train_drl(algo, board, **settings, algo_kwargs=FROZEN_OVERRIDES[algo], model_path=model)
        if history.get("env_steps", history.get("total_steps")) != STEPS or not model.is_file():
            raise RuntimeError(f"Incomplete run: {algo}, seed {seed}")
        history["reward_config"] = vars(OPTIMIZED)
        save_history(history, stage / "history.json")
        try:
            stage.rename(folder)
        except OSError:
            if not folder.is_dir():
                raise


def confirmed_cycle(board, algo, model, config, expected_success):
    env = SnakesLaddersEnv(board, config)
    squares, rewards, won = trace_policy(env, load_policy(algo, board, model))
    if won != bool(expected_success):
        raise ValueError(f"Replay did not match logged success for {model}")
    cycle = None if won else find_cycle(squares, rewards)
    return bool(cycle and cycle[1] > 0)


def report(board, plan):
    baseline = pd.read_csv(ROOT / "results" / "final_all_runs.csv")
    baseline = baseline[baseline.board == "large"].set_index(["algo", "seed"])
    rows = []
    for algo, seed, folder in plan:
        if not folder.is_dir():
            continue
        history = json.loads((folder / "history.json").read_text(encoding="utf-8"))
        final = history["evals"][-1]
        std = convergence(history["evals"], STANDARD_GAP)
        strict = convergence(history["evals"], 0)
        name = ALGORITHMS[algo]
        before = baseline.loc[name, seed]
        original_model = discover(board.name, algo, MODEL_ROOT)[seed]
        for condition, success, moves, gap, std_steps, strict_steps, elapsed, config, model in (
            ("original", before.success, before.moves, before.bfs_gap, before.conv_std_steps,
             before.conv_strict_steps, before.train_time, ORIGINAL_REWARD, original_model),
            ("optimized", final["success_rate"], final["avg_moves_success"], final["bfs_gap"],
             std[0] if std else None, strict[0] if strict else None,
             history["train_time_seconds"], OPTIMIZED, folder / model_name(algo)),
        ):
            rows.append(dict(algo=name, seed=seed, condition=condition, success=success, moves=moves,
                             bfs_gap=gap, convergence_standard_steps=std_steps,
                             convergence_strict_steps=strict_steps,
                             convergence_standard=pd.notna(std_steps), convergence_strict=pd.notna(strict_steps),
                             positive_cycle=confirmed_cycle(board, algo, model, config, success),
                             training_seconds=elapsed))
    if not rows:
        print("No completed treatment runs. Paired results are pending.")
        return
    pairs = pd.DataFrame(rows)
    summary = pairs.groupby(["algo", "condition"], sort=False).agg(
        paired_seeds=("seed", "count"), success_rate=("success", "mean"),
        winning_moves=("moves", "mean"), bfs_gap=("bfs_gap", "mean"),
        standard_convergence_rate=("convergence_standard", "mean"),
        standard_convergence_steps=("convergence_standard_steps", "mean"),
        strict_convergence_rate=("convergence_strict", "mean"),
        strict_convergence_steps=("convergence_strict_steps", "mean"),
        confirmed_positive_cycles=("positive_cycle", "sum"),
        mean_training_seconds=("training_seconds", "mean"),
    )
    pairs.to_csv(OUTPUT / "paired_runs.csv", index=False, na_rep="N/A")
    summary.to_csv(OUTPUT / "paired_summary.csv", na_rep="N/A")
    print(summary.to_string(na_rep="N/A"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--train", action="store_true")
    mode.add_argument("--report-only", action="store_true")
    args = parser.parse_args()

    board = load_board("large")
    print(f"Validated {validate_rewards(board)} transitions; known cycle reward +19 -> -4.")
    plan = [(algo, seed, OUTPUT / "runs" / f"{algo}_large_seed{seed}")
            for algo in ALGORITHMS for seed in SEEDS]
    complete = sum(folder.is_dir() for _, _, folder in plan)
    print(f"{len(plan)} paired seeds | {complete} treatment runs complete | {len(plan) - complete} pending")
    if args.dry_run:
        return
    if args.train:
        for algo, seed, folder in plan:
            if folder.is_dir():
                print(f"[skip] {folder.name}", flush=True)
                continue
            print(f"[run] {folder.name}", flush=True)
            run_one(algo, seed, board, folder)
            print(f"[done] {folder.name}", flush=True)
    report(board, plan)


if __name__ == "__main__":
    main()
