from __future__ import annotations

import argparse
from pathlib import Path

from .pipeline import run_all


def main() -> None:
    parser = argparse.ArgumentParser(description="一键运行 B 题四个问题的全部实验。")
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="包含 config、outputs 和 paper 的项目根目录。",
    )
    args = parser.parse_args()
    summary = run_all(args.project_root)
    print("四个问题的实验已全部完成。")
    print(f"问题二最优策略：{[row['policy'] for row in summary['problem2']]}")
    print(f"问题三最优策略：{summary['problem3']['policy']}")


if __name__ == "__main__":
    main()
