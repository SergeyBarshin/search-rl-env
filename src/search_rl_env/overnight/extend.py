"""Расширение живой оценки без агента с паузами между запросами."""

import argparse
import json
import time

from .standalone import ROOT, TRUST, LocalAgentSearch, evaluate, live_order, read_questions


def extend(target, cooldown):
    if target < 10 or cooldown < 0:
        raise ValueError("Проверьте размер панели и паузу")
    for name in ("trust", "hotpot"):
        manifest = json.loads((ROOT / f"{name}-manifest.json").read_text())
        if len(manifest["sampled"]["calibration"]) != 10:
            raise ValueError("В серии должна быть калибровка на десяти вопросах")
    for n in range(20, target + 1, 10):
        for name, folder in (("trust", TRUST), ("hotpot", ROOT / "hotpot")):
            saved = json.loads((ROOT / f"{name}-manifest.json").read_text())
            if len(saved["sampled"]["evaluation"]) >= n and (ROOT / f"{name}-summary.csv").exists():
                import csv

                with (ROOT / f"{name}-summary.csv").open() as stream:
                    if any(int(r["n"]) >= n and r["split"] == "evaluation" for r in csv.DictReader(stream)):
                        continue
            index = LocalAgentSearch(ROOT / f"{name}.sqlite")
            ids = json.loads((ROOT / f"{name}.json").read_text())["evaluation"]
            questions = read_questions(folder / "queries.tsv")
            for task in ids[:n]:
                if (ROOT.parent / "STOP").exists():
                    return
                start = time.monotonic()
                live_order(index, name, questions[task])
                if time.monotonic() - start > 0.1:
                    time.sleep(cooldown)
            evaluate(name, n, 10)
            print(name, n, "готово", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=int, default=100, choices=range(10, 101, 10))
    parser.add_argument("--cooldown", type=int, default=25)
    args = parser.parse_args()
    extend(args.target, args.cooldown)
