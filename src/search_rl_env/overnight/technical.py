"""Изолированная проверка API на неполном индексе, только калибровка."""

import argparse
import asyncio
from . import run


async def technical(name, execute=False):
    index = run.DATA / "partial" / f"{name}.sqlite"
    if not index.is_file():
        raise FileNotFoundError(index)
    old_root, old_paths = run.ROOT, run.PATHS[name]
    try:
        run.ROOT = old_root / "technical"
        run.PATHS[name] = (index, old_paths[1])
        await run.main(
            argparse.Namespace(stage="smoke", benchmark=name, budget="medium", n=2, repeat=0, execute=execute)
        )
    finally:
        run.ROOT, run.PATHS[name] = old_root, old_paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=("trust", "hotpot"))
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    asyncio.run(technical(args.name, args.execute))
