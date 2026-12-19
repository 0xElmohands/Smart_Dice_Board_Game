"""Verify that the development environment is ready for the project."""

import importlib
import sys

REQUIRED = [
    "numpy",
    "gymnasium",
    "stable_baselines3",
    "torch",
    "pygame",
    "matplotlib",
    "seaborn",
    "pandas",
    "pytest",
]


def main() -> int:
    print(f"Python: {sys.version.split()[0]}")
    failed = []
    for name in REQUIRED:
        try:
            module = importlib.import_module(name)
            print(f"[OK]   {name:<18} {getattr(module, '__version__', 'n/a')}")
        except ImportError as exc:
            print(f"[FAIL] {name:<18} {exc}")
            failed.append(name)

    if "torch" not in failed:
        import torch

        print(f"CUDA available: {torch.cuda.is_available()} (CPU training is used by default)")

    if not failed:
        # Tiny Stable-Baselines3 run on a built-in environment.
        import gymnasium as gym
        from stable_baselines3 import PPO

        env = gym.make("CartPole-v1")
        model = PPO("MlpPolicy", env, device="cpu", verbose=0)
        model.learn(total_timesteps=1_000)
        print("SB3 smoke test: OK")

    if failed:
        print(f"\nMissing packages: {failed}")
        return 1
    print("\nSetup looks good.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
