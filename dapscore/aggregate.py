"""Stage 6 (Section 3.4.4): dependency masking + scale-faithful aggregation."""
from __future__ import annotations

from .schema import ALL_CRITERIA, CREDIT, DEPENDS_ON


def mask_dependencies(decisions: dict) -> tuple[dict, list]:
    """Set to 0 every criterion whose prerequisites are not credited.
    Repeats until nothing changes, so chains (pupil -> eyes -> head) resolve.
    Returns the masked decisions and the list of criteria that were masked."""
    d = {c: int(decisions.get(c, 0)) for c in ALL_CRITERIA}
    masked = []
    changed = True
    while changed:
        changed = False
        for c, reqs in DEPENDS_ON.items():
            if d[c] == 1 and any(d[r] == 0 for r in reqs):
                d[c] = 0
                masked.append(c)
                changed = True
    return d, masked


def count_inconsistencies(decisions: dict) -> int:
    """How many credited items have an uncredited prerequisite (before masking)."""
    return sum(1 for c, reqs in DEPENDS_ON.items()
               if decisions.get(c, 0) == 1 and any(decisions.get(r, 0) == 0 for r in reqs))


def raw_total(decisions: dict) -> int:
    return int(sum(CREDIT[c] * int(decisions.get(c, 0)) for c in ALL_CRITERIA))


def naive_count(decisions: dict) -> int:
    """The baseline used by earlier systems: unweighted count, no masking."""
    return int(sum(int(decisions.get(c, 0)) for c in ALL_CRITERIA))


def aggregate(decisions: dict) -> dict:
    inconsistent = count_inconsistencies(decisions)
    masked, which = mask_dependencies(decisions)
    return {"decisions": masked, "masked_items": which,
            "inconsistencies_before_masking": inconsistent,
            "raw_total": raw_total(masked), "naive_count": naive_count(decisions)}
