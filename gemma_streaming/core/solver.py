"""Memory budget -> which layers live on SSD. Trailing layers stream first
(matches the research sweep; keeps the resident prefix contiguous)."""
import re

_UNIT = re.compile(r"^(\d+(?:\.\d+)?)\s*(GB?|MB?)?$", re.IGNORECASE)
_MULT = {"G": 1_000_000_000, "GB": 1_000_000_000,
         "M": 1_000_000, "MB": 1_000_000, None: 1}


def parse_budget(s: str) -> int:
    m = _UNIT.match(s.strip())
    if not m:
        raise SystemExit(f"cannot parse memory budget {s!r} (try e.g. 2G, 1.9GB)")
    unit = m.group(2).upper() if m.group(2) else None
    return int(float(m.group(1)) * _MULT[unit])


def plan_residency(dissection: dict, budget_bytes: int,
                   overhead_bytes: int = 350_000_000) -> list[int]:
    layers = {int(k): v for k, v in dissection["layers"].items()}
    fixed = (dissection["embed_bytes"] + dissection["head_bytes"]
             + dissection["other_bytes"] + dissection["vision_bytes"])
    floor = fixed + overhead_bytes
    if budget_bytes < floor:
        raise SystemExit(
            f"budget {budget_bytes} B is below the resident floor {floor} B "
            "(embeddings + head + norms + runtime overhead)")
    resident = floor + sum(layers.values())
    ssd: list[int] = []
    for idx in sorted(layers, reverse=True):
        if resident <= budget_bytes:
            break
        ssd.append(idx)
        resident -= layers[idx]
    return sorted(ssd)
