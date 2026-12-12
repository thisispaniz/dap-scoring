"""Tier A presence checks and the Tier B geometric rule engine (Section 3.5).

Every function returns a decision AND a trace (what was measured, the value,
the allowed range), because the trace is the explanation shown to the clinician.

Input `dets` is a list of dicts: {"label": str, "box": [x1,y1,x2,y2], "score": float}
with the y axis pointing DOWN (image coordinates). Detections must already be
filtered with the per-class confidence thresholds.
"""
from __future__ import annotations

import math
from typing import Dict, List

from .schema import TIER_A, TIER_B

# ------------------------------------------------------------------ helpers

def w(b): return b[2] - b[0]
def h(b): return b[3] - b[1]
def area(b): return max(w(b), 0) * max(h(b), 0)
def cx(b): return (b[0] + b[2]) / 2
def cy(b): return (b[1] + b[3]) / 2
def long_side(b): return max(w(b), h(b))
def short_side(b): return min(w(b), h(b))


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = area(a) + area(b) - inter
    return inter / u if u > 0 else 0.0


def contained_frac(inner, outer):
    """Share of `inner`'s area that lies inside `outer`."""
    ix = max(0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    iy = max(0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    a = area(inner)
    return (ix * iy) / a if a > 0 else 0.0


def expand(b, frac):
    dx, dy = w(b) * frac, h(b) * frac
    return [b[0] - dx, b[1] - dy, b[2] + dx, b[3] + dy]


def gap(a, b):
    """Shortest distance between two box boundaries, 0 if they overlap."""
    dx = max(0, max(a[0], b[0]) - min(a[2], b[2]))
    dy = max(0, max(a[1], b[1]) - min(a[3], b[3]))
    return math.hypot(dx, dy)


def nms(dets, thr):
    """Class-wise greedy non-maximum suppression."""
    out = []
    for d in sorted(dets, key=lambda d: -d["score"]):
        if all(o["label"] != d["label"] or iou(o["box"], d["box"]) < thr for o in out):
            out.append(d)
    return out


def boxes(dets, label):
    return [d["box"] for d in dets if d["label"] == label]


def biggest(bs):
    return max(bs, key=area) if bs else None


def in_range(v, lo_hi):
    return lo_hi[0] <= v <= lo_hi[1]


def trace(crit, measured, value, allowed, decision, evidence=None):
    return {"criterion": crit, "measured": measured,
            "value": None if value is None else round(float(value), 3),
            "allowed": allowed, "decision": int(bool(decision)),
            "evidence": evidence or []}

# ------------------------------------------------------------------ Tier A

def tier_a(dets) -> List[dict]:
    out = []
    eyes, noses, mouths = boxes(dets, "eye"), boxes(dets, "nose"), boxes(dets, "mouth")
    for crit, cls in TIER_A.items():
        found = boxes(dets, cls)
        if crit == "A_pupil":        # pupil must sit inside an eye
            ok = [p for p in found if any(contained_frac(p, expand(e, .1)) > .5 for e in eyes)]
            out.append(trace(crit, "pupils inside an eye box", len(ok), ">= 1", len(ok) >= 1, ok))
        elif crit == "A_nostril":    # nostril inside the nose
            ok = [n for n in found if any(contained_frac(n, expand(z, .2)) > .5 for z in noses)]
            out.append(trace(crit, "nostrils inside the nose box", len(ok), ">= 1", len(ok) >= 1, ok))
        elif crit == "A_two_lips":   # two lips within the mouth region
            m = biggest(mouths)
            ok = [l for l in found if m and contained_frac(l, expand(m, .25)) > .5]
            out.append(trace(crit, "lips inside the mouth region", len(ok), ">= 2", len(ok) >= 2, ok))
        else:
            out.append(trace(crit, f"'{cls}' detections", len(found), ">= 1", len(found) >= 1, found))
    return out

# ------------------------------------------------------------------ Tier B

def _attach_point_rel_y(limb, trunk, tol):
    """Relative height (0 = top of trunk, 1 = bottom) of the region where
    the limb box meets the trunk box (limb expanded by the tolerance)."""
    e = [limb[0] - tol, limb[1] - tol, limb[2] + tol, limb[3] + tol]
    y1, y2 = max(e[1], trunk[1]), min(e[3], trunk[3])
    if y2 < y1:                       # no vertical overlap: use nearest edge
        y = trunk[1] if limb[3] < trunk[1] else trunk[3]
    else:
        y = (y1 + y2) / 2
    return (y - trunk[1]) / max(h(trunk), 1e-6)


def _pair(bs, mid):
    """Pick the two largest boxes and order them left / right of the midline."""
    two = sorted(sorted(bs, key=area, reverse=True)[:2], key=cx)
    return two if len(two) == 2 else None


def tier_b(dets, stroke_w: float, t: Dict) -> List[dict]:
    T = []
    head, trunk = biggest(boxes(dets, "head")), biggest(boxes(dets, "trunk"))
    arms, legs = boxes(dets, "arm"), boxes(dets, "leg")
    hands, fingers = boxes(dets, "hand"), boxes(dets, "finger")
    eyes, noses, mouths = boxes(dets, "eye"), boxes(dets, "nose"), boxes(dets, "mouth")
    mid = cx(trunk) if trunk else (cx(head) if head else None)

    # counting rules
    T.append(trace("B_two_arms", "arm count", len(arms), "== 2", len(arms) == 2, arms))
    T.append(trace("B_two_legs", "leg count", len(legs), "== 2", len(legs) == 2, legs))

    # fingers assigned to the nearest hand (containment first, then distance)
    per_hand = [0] * len(hands)
    for f in fingers:
        if not hands:
            break
        scores = [(contained_frac(f, expand(hb, .5)), -math.dist((cx(f), cy(f)), (cx(hb), cy(hb))))
                  for hb in hands]
        per_hand[max(range(len(hands)), key=lambda i: scores[i])] += 1
    ok5 = len(hands) >= 1 and all(n == 5 for n in per_hand)
    T.append(trace("B_five_fingers", "fingers per hand", None, "5 on every hand", ok5,
                   hands) | {"value": per_hand})

    # proportions
    if head and trunk:
        r = area(head) / max(area(trunk), 1e-6)
        T.append(trace("B_head_trunk_prop", "A(head) / A(trunk)", r, t["head_trunk_ratio"],
                       in_range(r, t["head_trunk_ratio"]), [head, trunk]))
    else:
        T.append(trace("B_head_trunk_prop", "A(head) / A(trunk)", None, t["head_trunk_ratio"], 0))

    if trunk:
        T.append(trace("B_trunk_longer", "h(trunk) - w(trunk)", h(trunk) - w(trunk), "> 0",
                       h(trunk) > w(trunk), [trunk]))
    else:
        T.append(trace("B_trunk_longer", "h(trunk) - w(trunk)", None, "> 0", 0))

    for crit, limbs, key in (("B_arm_prop", arms, "arm_trunk_ratio"),
                             ("B_leg_prop", legs, "leg_trunk_ratio")):
        if limbs and trunk:
            ratios = [long_side(l) / max(h(trunk), 1e-6) for l in limbs]
            ok = all(in_range(x, t[key]) for x in ratios)
            lo, hi = t[key]
            worst = max(ratios, key=lambda x: max(lo - x, x - hi))  # furthest from the interval
            T.append(trace(crit, "L(limb) / h(trunk), worst limb", worst,
                           t[key], ok, limbs + [trunk]) | {"all_values": [round(x, 3) for x in ratios]})
        else:
            T.append(trace(crit, "L(limb) / h(trunk)", None, t[key], 0))

    # attachment
    for crit, limbs, rule in (("B_arm_attach", arms, "arm"), ("B_leg_attach", legs, "leg")):
        if limbs and trunk:
            tol = t["attach_gap"] * w(trunk)
            gaps = [gap(l, trunk) / max(w(trunk), 1e-6) for l in limbs]
            rel = [_attach_point_rel_y(l, trunk, tol) for l in limbs]
            touch = all(g <= t["attach_gap"] for g in gaps)
            if rule == "arm":
                place = all(y <= t["arm_attach_upper"] for y in rel)
                allowed = f"gap <= {t['attach_gap']}, joint in top {t['arm_attach_upper']:.2f} of trunk"
            else:
                place = all(y >= t["leg_attach_lower"] for y in rel)
                allowed = f"gap <= {t['attach_gap']}, joint below {t['leg_attach_lower']:.2f} of trunk"
            T.append(trace(crit, "max gap / w(trunk); joint height", max(gaps), allowed,
                           touch and place, limbs + [trunk]) | {"joint_rel_y": [round(y, 3) for y in rel]})
        else:
            T.append(trace(crit, "gap / w(trunk)", None, "attached", 0))

    # two-dimensional limbs
    for crit, limbs in (("B_arms_2d", arms), ("B_legs_2d", legs)):
        if limbs:
            ratios = [short_side(l) / max(stroke_w, 1e-6) for l in limbs]
            T.append(trace(crit, "short side / stroke width (min)", min(ratios),
                           f"> {t['two_d_factor']}", min(ratios) > t["two_d_factor"], limbs))
        else:
            T.append(trace(crit, "short side / stroke width", None, f"> {t['two_d_factor']}", 0))

    # symmetry
    pair = _pair(arms, mid) if (mid is not None and trunk) else None
    if pair:
        L, R = pair
        off = abs(abs(cx(L) - mid) - abs(cx(R) - mid)) / max(w(trunk), 1e-6)
        size = abs(long_side(L) - long_side(R)) / max(long_side(L), long_side(R))
        ok = off < t["sym_offset"] and size < t["sym_size"]
        T.append(trace("B_arm_symmetry", "offset imbalance; size imbalance", off,
                       f"offset < {t['sym_offset']}, size < {t['sym_size']}", ok, pair)
                 | {"size_imbalance": round(size, 3)})
    else:
        T.append(trace("B_arm_symmetry", "offset; size imbalance", None, "two arms + trunk", 0))

    epair = _pair(eyes, None) if head else None
    if epair:
        L, R = epair
        hm = cx(head)
        off = abs(abs(cx(L) - hm) - abs(cx(R) - hm)) / max(w(head), 1e-6)
        size = abs(long_side(L) - long_side(R)) / max(long_side(L), long_side(R))
        ok = off < t["eye_sym_offset"] and size < t["eye_sym_size"]
        T.append(trace("B_eye_symmetry", "offset imbalance; size imbalance", off,
                       f"offset < {t['eye_sym_offset']}, size < {t['eye_sym_size']}", ok, epair)
                 | {"size_imbalance": round(size, 3)})
    else:
        T.append(trace("B_eye_symmetry", "offset; size imbalance", None, "two eyes + head", 0))

    # facial ordering
    if head and eyes and noses and mouths:
        e_y = sum(cy(e) for e in eyes) / len(eyes)
        n, m = biggest(noses), biggest(mouths)
        hb = expand(head, t["face_tolerance"])
        inside = all(contained_frac(b, hb) > .9 for b in eyes + [n, m])
        ok = e_y < cy(n) < cy(m) and inside
        T.append(trace("B_face_order", "y(eye) < y(nose) < y(mouth), inside head",
                       None, "ordered and contained", ok, eyes + [n, m, head])
                 | {"value": [round(e_y, 1), round(cy(n), 1), round(cy(m), 1)]})
    else:
        T.append(trace("B_face_order", "facial order", None, "eyes, nose, mouth present", 0))

    assert [x["criterion"] for x in T] == TIER_B
    return T


def score_geometry(dets, stroke_w, thresholds, nms_iou=0.5):
    """Run Tier A and Tier B. Returns ({criterion: 0/1}, [traces])."""
    dets = nms(dets, nms_iou)
    traces = tier_a(dets) + tier_b(dets, stroke_w, thresholds)
    return {x["criterion"]: x["decision"] for x in traces}, traces
