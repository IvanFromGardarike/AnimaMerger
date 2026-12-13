"""Pure coefficient scaling, also used by the UI without loading PyTorch."""


def scale_auto_m(measurements, target_pct):
    """Recalculate coefficients from full precision block measurements."""
    from statistics import median
    if not 0 < target_pct <= 100:
        raise ValueError("0 < target_pct <= 100")
    ratios = dict(measurements)
    target = target_pct / 100
    m = min(1., target / median(r for r in ratios.values() if r > 0))
    rows = []
    factors = []
    for i in sorted(ratios):
        ratio = ratios.get(i, 0.)
        local = min(1., target / ratio) if ratio else 0.
        factors.append(f"{i}:{local / m:.9g}")
        rows.append([i, round(100 * ratio, 6), round(local, 8)])
    return dict(m=m, block_m=",".join(factors), rows=rows, target_pct=target_pct)
