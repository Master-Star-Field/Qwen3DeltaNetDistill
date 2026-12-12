"""Independent solvers for the procedural tasks, using only the rendered question."""

import re
from collections import Counter


def solve_math(family, prompt):
    numbers = list(map(int, re.findall(r"\d+", prompt)))
    if family == "balance":
        trays, per_tray, loose, sold = numbers
        answer = trays * per_tray - sold + loose
    elif family == "pack":
        cases, per_case, bag = numbers
        answer = divmod(cases * per_case, bag)[1]
    elif family == "rate":
        first, minutes, second, period, time = numbers
        answer = time * (first * period + second * minutes) // (minutes * period)
    elif family == "reverse_amount":
        end, gain, groups, count = numbers
        answer = groups * count - gain + end
    elif family == "fraction_left":
        n, top, bottom, sold = numbers
        answer = n - sold - n * top // bottom
    elif family == "discount":
        count, price, pct, delivery = numbers
        answer = count * price - count * price * pct // 100 + delivery
    elif family == "travel":
        speed, duration, speed2, duration2, remaining = numbers
        answer = remaining + speed2 * duration2 + speed * duration
    elif family == "target_average":
        a, b, c, avg = numbers
        answer = sum(avg - x for x in (a, b, c)) + avg
    elif family == "ratio":
        total, blue, red = numbers
        answer = total * blue // (red + blue)
    elif family == "elapsed":
        h1, m1, h2, m2, gap = numbers
        answer = 60 * (h2 - h1) + m2 - m1 - gap
    elif family == "change":
        paid, n1, cost1, n2, cost2 = numbers
        answer = paid - cost2 * n2 - cost1 * n1
    elif family == "overlap":
        swim, run, both, neither = numbers
        answer = (swim - both) + (run - both) + both + neither
    elif family == "area":
        height, width, path = numbers
        answer = 2 * path * (height + width + 2 * path)
    elif family == "two_rates":
        first, time, second, period, rejects = numbers
        answer = time * first + period * second - rejects
    elif family == "exchange":
        red, blue, gold_count, blue_count = numbers
        answer = red * blue_count + red * blue * gold_count
    elif family == "round_up":
        bundles, per_bundle, singles, capacity = numbers
        answer = (bundles * per_bundle + singles + capacity - 1) // capacity
    else:
        raise ValueError(family)
    return str(answer)


def solve_order(prompt):
    edges = dict(re.findall(r"(\w+) arrived before (\w+)\.", prompt))
    options = dict(re.findall(r"([ABCDE])\) (\w+)", prompt))
    (start,) = set(edges) - set(edges.values())
    people = [start]
    for _ in range(4):
        people.append(edges[people[-1]])
    if len(set(people)) != 5 or set(people) != set(options.values()):
        raise ValueError("Ambiguous order")
    position = re.search(r"Who arrived (\w+)\?", prompt)[1]
    index = ("first", "second", "third", "fourth", "last").index(position)
    (label,) = (label for label, name in options.items() if name == people[index])
    return label


def solve_ledger(family, prompt):
    lines = prompt.splitlines()
    data, question = lines[1:-2], lines[-2]
    values = [re.findall(r"\d+", line) for line in data]
    if family == "count_tags":
        counts = Counter(v for _, v in values)
        common = counts.most_common(4)
        if not common[0][1] > common[1][1] > common[2][1] > common[3][1]:
            raise ValueError("Frequency task contains a tie")
        return [v for v, _ in common[:3]]
    (target,) = re.findall(r"\d+", question)
    if family == "ordered_ids":
        return [v for v, k in values if k == target]
    if family in ("key_lookup", "follow_links"):
        records = dict(values)
        if len(records) != len(data):
            raise ValueError("Ambiguous ledger")
        for _ in range(8):
            target = records[target]
            if len(target) == 8:
                return [target]
        raise ValueError("Cyclic or incomplete links")
    raise ValueError(family)


def solve(kind, family, prompt):
    if kind == "math":
        return solve_math(family, prompt)
    if kind == "ordering":
        return solve_order(prompt)
    return solve_ledger(family, prompt)
