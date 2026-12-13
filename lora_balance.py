"""Layer-wise LoRA comparisons. Only small Gram matrices survive each layer."""
import math
from itertools import combinations
from pathlib import Path

import torch

from amutil import Progress, t


def parse_priorities(text, count):
    if not text.strip():
        return [1.] * count
    try:
        values = [float(x) for x in text.split(",")]
    except ValueError:
        values = []
    if len(values) != count or not all(0 < x <= 100 for x in values):
        raise SystemExit(t("Укажи по одному приоритету (0–100, без нуля) на LoRA через запятую.",
                           "Supply one comma-separated priority per adapter, above 0 and up to 100."))
    return values


def _layer_gram(base, entries, load):
    # A single adapter can contribute multiple modules to the same destination.
    parts = {}
    for entry in entries:
        i = entry.adapter
        delta = load(base, entry) * entry.factor
        if i in parts:
            parts[i].add_(delta)
        else:
            parts[i] = delta
    ids = sorted(parts)
    gram = torch.zeros((len(ids), len(ids)), dtype=torch.float64)
    for row, i in enumerate(ids):
        x = parts[i].reshape(-1)
        for col in range(row + 1):
            y = parts[ids[col]].reshape(-1)
            # Accumulate in double precision, bounding temporary storage for wide MLPs.
            products = (torch.dot(u.double(), v.double()).item()
                        for u, v in zip(x.split(1 << 20), y.split(1 << 20)))
            gram[row, col] = gram[col, row] = math.fsum(products)
    return ids, gram


def _combined(layers, scales, cap):
    total = 0.
    clipped = 0
    for ids, gram, base_sq in layers:
        s = scales[ids]
        value = max(0., float(s @ gram @ s))
        if cap:
            limit = (cap * (math.sqrt(base_sq) + 1e-12)) ** 2
            if value > limit:
                clipped += 1
                value = limit
        total += value
    return math.sqrt(total), clipped


def analyze(model, plan, adapters, target_pct, priorities, cap, load):
    """Compare signed contributions on shared keys before the optional layer cap."""
    n = len(adapters)
    layers = []
    norms = [0.] * n
    hits = [0] * n
    pairs = {(i, j): [0., 0., 0., 0, 0, None] for i, j in combinations(range(n), 2)}
    prog = Progress(len(plan), t("Сравнение LoRA", "Comparing adapters"))
    for key, entries in plan.items():
        base = model.get(key)
        base_sq = float(base.float().norm()) ** 2
        ids, gram = _layer_gram(base, entries, load)
        if not math.isfinite(base_sq) or not torch.isfinite(gram).all():
            raise ValueError(f"NaN/Inf: {key}")
        layers.append((ids, gram, base_sq))
        for row, i in enumerate(ids):
            norm_sq = float(gram[row, row])
            if not norm_sq:
                continue
            hits[i] += 1
            norms[i] += norm_sq
            for col in range(row):
                other = float(gram[col, col])
                if not other:
                    continue
                dot = float(gram[row, col])
                p = pairs[ids[col], i]
                p[0] += dot
                p[1] += other
                p[2] += norm_sq
                p[3] += 1
                if dot < 0:
                    p[4] += 1
                    if p[5] is None or dot < p[5][0]:
                        p[5] = (dot, key)
        prog.step()

    base_norm = math.sqrt(sum(x[2] for x in layers))
    if not base_norm or not any(norms):
        raise SystemExit(t("Нулевая норма модели или всех дельт. Баланс не рассчитан.",
                           "Zero model norm or no active deltas. Cannot balance."))
    # Split the squared budget by squared priority. Never raise an input strength.
    budget = base_norm * target_pct / 100
    length = math.hypot(*(p for p, norm in zip(priorities, norms) if norm))
    scales = torch.ones(n, dtype=torch.float64)
    for i, norm_sq in enumerate(norms):
        if norm_sq:
            scales[i] = min(1., budget * (priorities[i] / length) / math.sqrt(norm_sq))
    # Positive alignment can push the sum above the budget. Shrink all equally.
    projected, _ = _combined(layers, scales, 0)
    if projected > budget:
        scales *= budget / projected
    before, before_clipped = _combined(layers, torch.ones_like(scales), cap)
    after, after_clipped = _combined(layers, scales, cap)

    strengths = []
    rows = []
    for i, (path, strength) in enumerate(adapters):
        proposed = strength * float(scales[i])
        strengths.append(proposed)
        rows.append([i + 1, Path(path).name, hits[i], strength,
                     round(100 * math.sqrt(norms[i]) / base_norm, 6), proposed])
    comparisons = []
    for (i, j), (dot, a, b, count, opposed, worst) in pairs.items():
        cosine = max(-1., min(1., dot / math.sqrt(a * b))) if count else None
        comparisons.append([i + 1, j + 1, count, opposed,
                            round(cosine, 6) if count else None, worst[1] if worst else ""])
    comparisons.sort(key=lambda row: row[4] if row[4] is not None else 2.)
    return dict(rows=rows, pairs=comparisons, strengths=strengths,
                before_pct=100 * before / base_norm, after_pct=100 * after / base_norm,
                clipped_before=before_clipped, clipped_after=after_clipped,
                target_pct=target_pct, priorities=priorities, cap=cap)
