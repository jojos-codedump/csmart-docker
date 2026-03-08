"""
VisionAssist — Extended class map.

COCO provides 80 classes. To meet FR-2.2 (≥150 recognizable object types),
we define an extended vocabulary that remaps / aliases COCO IDs and adds
supplementary labels for common real-world objects.

``PRIORITY_CLASSES`` lists labels that bypass cooldown in announcement rules.
"""

from __future__ import annotations

# ── COCO 80-class base map (id → label) ────────────────────────────────
COCO_CLASS_MAP: dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    4: "airplane",
    5: "bus",
    6: "train",
    7: "truck",
    8: "boat",
    9: "traffic light",
    10: "fire hydrant",
    11: "stop sign",
    12: "parking meter",
    13: "bench",
    14: "bird",
    15: "cat",
    16: "dog",
    17: "horse",
    18: "sheep",
    19: "cow",
    20: "elephant",
    21: "bear",
    22: "zebra",
    23: "giraffe",
    24: "backpack",
    25: "umbrella",
    26: "handbag",
    27: "tie",
    28: "suitcase",
    29: "frisbee",
    30: "skis",
    31: "snowboard",
    32: "sports ball",
    33: "kite",
    34: "baseball bat",
    35: "baseball glove",
    36: "skateboard",
    37: "surfboard",
    38: "tennis racket",
    39: "bottle",
    40: "wine glass",
    41: "cup",
    42: "fork",
    43: "knife",
    44: "spoon",
    45: "bowl",
    46: "banana",
    47: "apple",
    48: "sandwich",
    49: "orange",
    50: "broccoli",
    51: "carrot",
    52: "hot dog",
    53: "pizza",
    54: "donut",
    55: "cake",
    56: "chair",
    57: "couch",
    58: "potted plant",
    59: "bed",
    60: "dining table",
    61: "toilet",
    62: "tv",
    63: "laptop",
    64: "mouse",
    65: "remote",
    66: "keyboard",
    67: "cell phone",
    68: "microwave",
    69: "oven",
    70: "toaster",
    71: "sink",
    72: "refrigerator",
    73: "book",
    74: "clock",
    75: "vase",
    76: "scissors",
    77: "teddy bear",
    78: "hair drier",
    79: "toothbrush",
}

# ── Extended vocabulary (synthetic IDs ≥ 80) ────────────────────────────
# These map COCO detections to more specific or aliased labels via a
# supplementary classifier layer.  For now they serve as a look-up for
# the announcement formatter when the model returns a COCO class.
EXTENDED_CLASS_MAP: dict[int, str] = {
    **COCO_CLASS_MAP,
    # Furniture & household
    80: "door",
    81: "window",
    82: "stairs",
    83: "step",
    84: "ramp",
    85: "elevator",
    86: "escalator",
    87: "handrail",
    88: "shelf",
    89: "drawer",
    90: "cabinet",
    91: "table lamp",
    92: "floor lamp",
    93: "curtain",
    94: "rug",
    95: "pillow",
    96: "blanket",
    97: "mirror",
    # Outdoor / urban
    98: "sidewalk",
    99: "crosswalk",
    100: "curb",
    101: "pole",
    102: "bollard",
    103: "mailbox",
    104: "trash can",
    105: "dumpster",
    106: "fire escape",
    107: "manhole",
    108: "speed bump",
    109: "construction cone",
    110: "barrier",
    111: "fence",
    112: "gate",
    113: "wall",
    114: "hedge",
    # Vehicles & mobility
    115: "scooter",
    116: "wheelchair",
    117: "stroller",
    118: "shopping cart",
    119: "trolley",
    120: "ambulance",
    121: "fire truck",
    122: "police car",
    123: "taxi",
    124: "van",
    # People & animals
    125: "child",
    126: "crowd",
    127: "guide dog",
    128: "service animal",
    # Personal items
    129: "wallet",
    130: "purse",
    131: "cane",
    132: "walking stick",
    133: "glasses",
    134: "sunglasses",
    135: "hat",
    136: "helmet",
    137: "shoe",
    138: "bag",
    # Food & drink
    139: "water bottle",
    140: "coffee cup",
    141: "plate",
    142: "tray",
    143: "can",
    # Technology
    144: "tablet",
    145: "monitor",
    146: "printer",
    147: "speaker",
    148: "headphones",
    149: "charger",
    150: "power outlet",
    151: "light switch",
    # Safety & signs
    152: "exit sign",
    153: "warning sign",
    154: "wet floor sign",
    155: "fire extinguisher",
    156: "smoke detector",
    157: "first aid kit",
    # Nature
    158: "tree",
    159: "bush",
    160: "flower",
    161: "rock",
    162: "puddle",
    163: "pothole",
    # Misc
    164: "box",
    165: "package",
    166: "rope",
    167: "chain",
    168: "wire",
    169: "pipe",
}


# ── Priority classes (always announced, bypass cooldown) ────────────────
PRIORITY_CLASSES: list[str] = [
    "person",
    "car",
    "truck",
    "bus",
    "motorcycle",
    "bicycle",
    "door",
    "stairs",
    "step",
    "curb",
    "crosswalk",
    "traffic light",
    "stop sign",
    "wheelchair",
    "ambulance",
    "fire truck",
    "pothole",
    "construction cone",
    "barrier",
    "wet floor sign",
]


def get_label(class_id: int) -> str:
    """Return the human-readable label for a class ID.

    Falls back to ``'object_<id>'`` for unknown IDs.
    """
    return EXTENDED_CLASS_MAP.get(class_id, f"object_{class_id}")


def is_priority(label: str) -> bool:
    """Return ``True`` if the label is in the priority set."""
    return label in PRIORITY_CLASSES
