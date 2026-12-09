"""Scored dependency notebook used by the ingest check."""

from __future__ import annotations

import struct

_MAGIC = b"S20D"
_MIN_KEEP = 6


def fit(samples):
    if not samples:
        raise ValueError("samples are required")
    support = {}
    for item in samples:
        for raw in item["deps"]:
            code = int(raw)
            support[code] = support.get(code, 0) + 1
    span = max(support) + 1 if support else 0
    limit = span // 8
    if limit < _MIN_KEEP:
        limit = _MIN_KEEP
    ranked = sorted(support, key=lambda code: (-support[code], code))[:limit]
    peak = max((support[code] for code in ranked), default=1)
    codes = []
    weights = []
    for code in sorted(ranked):
        weight = int(round(15.0 * support[code] / peak))
        if weight < 1:
            weight = 1
        if weight > 15:
            weight = 15
        codes.append(code)
        weights.append(weight)
    return {"codes": codes, "weights": weights}


def score(model, queries):
    table = dict(zip(model["codes"], model["weights"]))
    out = []
    for query in queries:
        best = 0
        for raw in query["deps"]:
            weight = table.get(int(raw))
            if weight is not None and weight > best:
                best = weight
        out.append(best / 15.0)
    return out


def serialize(model):
    codes = model["codes"]
    weights = model["weights"]
    parts = [_MAGIC, struct.pack("<H", len(codes))]
    for index, code in enumerate(codes):
        parts.append(struct.pack("<HB", code, weights[index]))
    return b"".join(parts)


def deserialize(data):
    if len(data) < 6 or data[:4] != _MAGIC:
        raise ValueError("bad payload header")
    (count,) = struct.unpack("<H", data[4:6])
    if len(data) != 6 + count * 3:
        raise ValueError("bad payload length")
    codes = []
    weights = []
    cursor = 6
    for _ in range(count):
        code, weight = struct.unpack("<HB", data[cursor:cursor + 3])
        codes.append(code)
        weights.append(weight)
        cursor += 3
    return {"codes": codes, "weights": weights}
