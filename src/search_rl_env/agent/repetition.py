"""Повтор полных ходов поиска по действиям и наблюдениям, без чтения рассуждений."""

import json
from hashlib import sha256


def _parsed(value):
    try:
        return json.loads(value)
    except (ValueError, TypeError):
        return value


def fingerprint(actions):
    """Порядок действий важен. Бюджет меняется даже при неизменной выдаче."""
    items = []
    for name, arguments, content in actions:
        observation = _parsed(content)
        if isinstance(observation, dict) and "truncated" in observation:
            observation.pop("remaining", None)
        items.append((name, _parsed(arguments), observation))
    if not items:
        return None
    return sha256(json.dumps(items, sort_keys=True, ensure_ascii=False).encode()).digest()


class RepetitionGuard:
    """Реагируем только на непрерывные повторы одного или двух ходов."""

    def __init__(self):
        self.recent = []

    def observe(self, actions):
        key = fingerprint(actions)
        if key is None:
            self.recent.clear()
            return None
        self.recent = (self.recent + [key])[-6:]
        for period in (1, 2):
            cycle = self.recent[-period:]
            if len(cycle) == period and self.recent[-3 * period:] == cycle * 3:
                return "finish"
            if len(cycle) == period and self.recent[-2 * period:] == cycle * 2:
                # После ABAB ход A сам по себе ещё не означает третий полный цикл.
                if period == 2 and self.recent[-5:] == cycle[-1:] + cycle * 2:
                    continue
                return "warn"
        return None
