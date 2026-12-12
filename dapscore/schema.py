"""Fixed definitions shared by every script: detector classes, criteria, tiers,
dependencies and credit values.

Edit this file ONCE, after checking item wording against the Harris (1963)
manual, and before annotation starts. Changing it later means re-annotating.
"""

# ---------------------------------------------------------------------------
# Detector classes (Table 3.2). Category ids in the COCO file must use these
# exact names. Ids are assigned in this order, starting at 1 (0 = background).
# "finger" is one box PER FINGER, so that Tier B can count fingers per hand.
# ---------------------------------------------------------------------------
DETECTOR_CLASSES = [
    "head", "trunk", "arm", "leg", "neck", "eye", "nose", "mouth", "ear",
    "hair", "hand", "foot", "finger", "pupil", "eyebrow", "nostril", "lip",
    "clothing",
]
CLASS_TO_ID = {c: i + 1 for i, c in enumerate(DETECTOR_CLASSES)}
ID_TO_CLASS = {v: k for k, v in CLASS_TO_ID.items()}

# ---------------------------------------------------------------------------
# Tier A: presence criteria -> detector class they read from (Table 3.2)
# ---------------------------------------------------------------------------
TIER_A = {
    "A_head": "head", "A_trunk": "trunk", "A_arms": "arm", "A_legs": "leg",
    "A_neck": "neck", "A_eyes": "eye", "A_nose": "nose", "A_mouth": "mouth",
    "A_ears": "ear", "A_hair": "hair", "A_hands": "hand", "A_feet": "foot",
    "A_fingers": "finger", "A_pupil": "pupil", "A_eyebrow": "eyebrow",
    "A_nostril": "nostril", "A_two_lips": "lip", "A_clothing": "clothing",
}

# Tier B: geometric criteria (Table 3.3), computed in rules.py
TIER_B = [
    "B_two_arms", "B_two_legs", "B_five_fingers", "B_head_trunk_prop",
    "B_trunk_longer", "B_arm_prop", "B_leg_prop", "B_arm_attach",
    "B_leg_attach", "B_arms_2d", "B_legs_2d", "B_arm_symmetry",
    "B_eye_symmetry", "B_face_order",
]

# Tier C: quality criteria (Table 3.4), predicted by the quality head
TIER_C = [
    "C_clothing_opaque", "C_clothing_2plus", "C_clothing_4plus",
    "C_hair_detail", "C_motor_coord", "C_integration",
]

ALL_CRITERIA = list(TIER_A) + TIER_B + TIER_C  # 18 + 14 + 6 = 38

def tier_of(criterion: str) -> str:
    return criterion[0]

# ---------------------------------------------------------------------------
# Dependency graph (Section 3.4.4). A criterion can only be credited if ALL
# its prerequisites are credited. Fixed from the manual, never learned.
# ---------------------------------------------------------------------------
DEPENDS_ON = {
    # facial details need a head
    "A_eyes": ["A_head"], "A_nose": ["A_head"], "A_mouth": ["A_head"],
    "A_ears": ["A_head"], "A_hair": ["A_head"], "A_eyebrow": ["A_eyes"],
    "A_pupil": ["A_eyes"], "A_nostril": ["A_nose"], "A_two_lips": ["A_mouth"],
    "A_neck": ["A_head", "A_trunk"],
    "A_hands": ["A_arms"], "A_fingers": ["A_arms"], "A_feet": ["A_legs"],
    # geometric items need the structures they measure
    "B_two_arms": ["A_arms"], "B_two_legs": ["A_legs"],
    "B_five_fingers": ["A_fingers"],
    "B_head_trunk_prop": ["A_head", "A_trunk"],
    "B_trunk_longer": ["A_trunk"],
    "B_arm_prop": ["A_arms", "A_trunk"], "B_leg_prop": ["A_legs", "A_trunk"],
    "B_arm_attach": ["A_arms", "A_trunk"], "B_leg_attach": ["A_legs", "A_trunk"],
    "B_arms_2d": ["A_arms"], "B_legs_2d": ["A_legs"],
    "B_arm_symmetry": ["B_two_arms"], "B_eye_symmetry": ["A_eyes"],
    "B_face_order": ["A_eyes", "A_nose", "A_mouth"],
    # quality items
    "C_clothing_opaque": ["A_clothing"], "C_clothing_2plus": ["A_clothing"],
    "C_clothing_4plus": ["C_clothing_2plus"], "C_hair_detail": ["A_hair"],
    "C_integration": ["A_head", "A_trunk"],
}

# ---------------------------------------------------------------------------
# Credit values (Section 3.4.4). Default 1 point per item, which is how the
# Goodenough-Harris point scale credits items. Check every value against the
# manual and edit here if an item differs.
# ---------------------------------------------------------------------------
CREDIT = {c: 1 for c in ALL_CRITERIA}
