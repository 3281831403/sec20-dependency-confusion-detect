"""Scored dependency notebook used by the ingest check.

The table answers one question per query: "does this dependency set touch a
package that only ever shows up on positive samples?"  Bytes are the binding
constraint (110 max) while the ranking has to stay sharp (AUC >= 0.88), so the
model stores a *precision-ordered* prefix of package codes and spends the
remaining budget on a quantised confidence weight per entry.

Two design choices keep the table small as dependency trees grow:

* selection is by positive precision (positives / appearances), not raw
  frequency, so the many shared decoy packages that appear in negatives are
  ranked out instead of crowding the head of the table;
* selected codes are written as sorted deltas with a per-table Rice parameter
  ``r`` (``gap >> r`` unary bits plus ``r`` remainder bits), so a handful of
  rare, widely-spread codes no longer costs a fixed-width slot each.

``fit`` picks the largest precision prefix whose encoding fits the byte
budget, then picks the ``r`` that minimises its bit cost.  The chosen layout is
recorded in the payload so ``deserialize`` can rebuild the exact same table.
"""

from __future__ import annotations

import bisect

_MAGIC0 = ord("S")
_MAGIC1 = ord("3")

# Header is a 16-bit magic, 16-bit entry count, 4-bit Rice parameter and
# 3-bit weight width.
_HEADER_BITS = 39
_BYTE_BUDGET = 110
_WEIGHT_BITS = 3
_MIN_PRECISION = 0.60
_MAX_R = 15
_MAX_CODES = 4095


def _precision(positives, appearances):
    """Laplace-smoothed positive precision.

    Smoothing keeps one-off rare packages (which are often 1/1 by chance)
    from outranking well-supported rules, and gives codes that never co-occur
    with a positive (and are therefore skipped) a precision well below 1.
    """
    return (positives + 0.5) / (appearances + 1.0)


def _gap_bits(gap, r):
    """Bits for one delta under Rice parameter ``r``: unary quotient + remainder."""
    return (gap >> r) + 1 + r


def fit(samples):
    if not samples:
        raise ValueError("samples are required")
    appearances = {}
    positives = {}
    for item in samples:
        label = 1 if int(item.get("y", 0)) else 0
        for raw in item["deps"]:
            code = int(raw)
            if code < 0 or code > 0xFFFF:
                continue
            appearances[code] = appearances.get(code, 0) + 1
            positives[code] = positives.get(code, 0) + label

    candidates = []
    for code, count in appearances.items():
        prec = _precision(positives[code], count)
        if positives[code] > 0 and prec >= _MIN_PRECISION:
            candidates.append((code, prec))
    # Highest precision first; ties broken by code so the result does not
    # depend on the order samples were visited.
    candidates.sort(key=lambda pair: (-pair[1], pair[0]))

    weight_max = (1 << _WEIGHT_BITS) - 1
    budget = _BYTE_BUDGET * 8 - _HEADER_BITS

    # Grow the selected prefix one code at a time and track, for every Rice
    # parameter, how many bits its deltas would need.  Inserting one code only
    # splits a single existing gap, so each step is cheap.
    totals = [0] * (_MAX_R + 1)
    placed = []
    placed_order = []
    best_count = 0
    for code, _ in candidates[:_MAX_CODES]:
        slot = bisect.bisect_left(placed, code)
        low = placed[slot - 1] if slot > 0 else -1
        high = placed[slot] if slot < len(placed) else None
        for r in range(_MAX_R + 1):
            if high is not None:
                totals[r] -= _gap_bits(high - low - 1, r)
                totals[r] += _gap_bits(code - low - 1, r)
                totals[r] += _gap_bits(high - code - 1, r)
            else:
                totals[r] += _gap_bits(code - low - 1, r)
        placed.insert(slot, code)
        placed_order.append(code)
        count = len(placed)
        cheapest = min(totals[r] + count * _WEIGHT_BITS
                       for r in range(_MAX_R + 1))
        if cheapest <= budget:
            best_count = count

    if best_count == 0:
        return {"codes": [], "weights": [], "r": 0, "wb": _WEIGHT_BITS}

    codes = sorted(placed_order[:best_count])
    best_r = 0
    best_bits = None
    for r in range(_MAX_R + 1):
        bits = sum(_gap_bits(codes[i] - (codes[i - 1] if i else -1) - 1, r)
                   for i in range(len(codes)))
        if best_bits is None or bits < best_bits:
            best_r, best_bits = r, bits

    lookup = dict(candidates[:best_count])
    weights = []
    for code in codes:
        weight = int(round(lookup[code] * weight_max))
        weights.append(weight if 1 <= weight <= weight_max else weight_max)
    return {"codes": codes, "weights": weights, "r": best_r, "wb": _WEIGHT_BITS}


def score(model, queries):
    table = dict(zip(model["codes"], model["weights"]))
    peak = (1 << model.get("wb", _WEIGHT_BITS)) - 1
    if peak < 1:
        peak = 1
    out = []
    for query in queries:
        best = 0
        for raw in query["deps"]:
            code = int(raw)
            weight = table.get(code)
            if weight is not None and weight > best:
                best = weight
        out.append(best / peak)
    return out


def serialize(model):
    codes = model["codes"]
    weights = model["weights"]
    r = model["r"]
    wb = model["wb"]
    packed = 0
    used = 0
    parts = bytearray()

    def push(value, width):
        nonlocal packed, used
        packed |= value << used
        used += width
        while used >= 8:
            parts.append(packed & 0xFF)
            packed >>= 8
            used -= 8

    push(_MAGIC0 | (_MAGIC1 << 8), 16)
    push(len(codes), 16)
    push(r, 4)
    push(wb, 3)
    previous = -1
    for code, weight in zip(codes, weights):
        gap = code - previous - 1
        quotient = gap >> r
        push((1 << quotient) - 1, quotient + 1)  # quotient ones then a zero
        if r:
            push(gap & ((1 << r) - 1), r)
        if wb:
            push(weight, wb)
        previous = code
    if used:
        parts.append(packed & 0xFF)
    return bytes(parts)


def deserialize(data):
    if len(data) < 5 or data[0] != _MAGIC0 or data[1] != _MAGIC1:
        raise ValueError("bad payload header")
    cursor = 16

    def pull(width):
        nonlocal cursor
        start = cursor // 8
        offset = cursor % 8
        needed = (offset + width + 7) // 8
        if width and start + needed > len(data):
            raise ValueError("bad payload length")
        chunk = int.from_bytes(data[start:start + needed], "little")
        value = (chunk >> offset) & ((1 << width) - 1)
        cursor += width
        return value

    count = pull(16)
    r = pull(4)
    wb = pull(3)
    if r > _MAX_R:
        raise ValueError("bad rice parameter")
    codes = []
    weights = []
    previous = -1
    for _ in range(count):
        quotient = 0
        while pull(1):
            quotient += 1
        gap = (quotient << r) | (pull(r) if r else 0)
        code = previous + 1 + gap
        if code > 0xFFFF:
            raise ValueError("bad payload")
        weight = pull(wb) if wb else 1
        codes.append(code)
        weights.append(weight)
        previous = code
    if len(data) != (cursor + 7) // 8:
        raise ValueError("bad payload length")
    return {"codes": codes, "weights": weights, "r": r, "wb": wb}
