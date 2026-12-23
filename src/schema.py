
# 18 detector classes (Table 3.2)
CLASSES = ["head", "trunk", "arm", "leg", "neck", "eye", "nose", "mouth",
            "ear", "hair", "hand", "foot", "finger", "pupil", "eyebrow",
            "nostril", "lip", "clothing"]

# Tier A: criterion -> the class it reads (Table 3.2)
TIER_A = {
    "A_head": "head", "A_trunk": "trunk", "A_arms": "arm", "A_legs": "leg",
    "A_neck": "neck", "A_eyes": "eye", "A_nose": "nose", "A_mouth": "mouth",
    "A_ears": "ear", "A_hair": "hair", "A_hands": "hand", "A_feet": "foot",
    "A_fingers": "finger", "A_pupil": "pupil", "A_eyebrow": "eyebrow",
    "A_nostril": "nostril", "A_lips": "lip", "A_clothing": "clothing",
}

# Tier B: geometric rules (Table 3.3)
TIER_B = ["B_arm_count", "B_leg_count", "B_finger_count",
            "B_head_trunk_prop", "B_trunk_long", "B_arm_prop", "B_leg_prop",
            "B_arm_attach", "B_leg_attach", "B_arm_2d", "B_leg_2d",
            "B_arm_symmetry", "B_eye_symmetry", "B_face_order"]

# Tier C: quality items (Table 3.4)
TIER_C = ["C_clothing_opaque", "C_clothing_2plus", "C_clothing_4plus",
            "C_hair_detail", "C_motor_coord", "C_integration"]

# criterion -> criteria that must be credited first
DEPENDS_ON = {
    "A_neck": ["A_head", "A_trunk"],
    "A_eyes": ["A_head"], "A_nose": ["A_head"], "A_mouth": ["A_head"],
    "A_ears": ["A_head"], "A_hair": ["A_head"], "A_eyebrow": ["A_head"],
    "A_pupil": ["A_eyes"], "A_nostril": ["A_nose"], "A_lips": ["A_mouth"],
    "A_hands": ["A_arms"], "A_fingers": ["A_arms"], "A_feet": ["A_legs"],
    "B_arm_count": ["A_arms"], "B_leg_count": ["A_legs"],
    "B_finger_count": ["A_fingers"],
    "B_head_trunk_prop": ["A_head", "A_trunk"], "B_trunk_long": ["A_trunk"],
    "B_arm_prop": ["A_arms", "A_trunk"], "B_leg_prop": ["A_legs", "A_trunk"],
    "B_arm_attach": ["A_arms", "A_trunk"], "B_leg_attach": ["A_legs", "A_trunk"],
    "B_arm_2d": ["A_arms"], "B_leg_2d": ["A_legs"],
    "B_arm_symmetry": ["B_arm_count"], "B_eye_symmetry": ["A_eyes"],
    "B_face_order": ["A_eyes", "A_nose", "A_mouth"],
    "C_clothing_opaque": ["A_clothing"], "C_clothing_2plus": ["A_clothing"],
    "C_clothing_4plus": ["C_clothing_2plus"], "C_hair_detail": ["A_hair"],
}

ALL_CRITERIA = list(TIER_A) + TIER_B + TIER_C

# points per criterion: one point per item
CREDIT = {c: 1 for c in ALL_CRITERIA}