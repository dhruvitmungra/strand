"""Invented men for the training set.

The image model tends to repeat a few faces, so each description combines many
independent traits. Skin tones take turns, so every tone gets an equal share.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

#: Pictures made from one description. Reading a description costs more memory
#: than it is worth to have a new one for every picture.
PER_DESCRIPTION = 4
#: One description in this many is held back for checking progress in training.
HELD_BACK = 25

# Skin tone, home regions, and the share of tightly coiled hair.
TONES = (
    ("very dark brown", ("Nigerian", "South Sudanese", "Senegalese", "Haitian", "Ugandan", "Papuan"), 0.95),
    ("dark brown", ("Ghanaian", "Ethiopian", "Jamaican", "Tamil", "Bengali", "Fijian", "Black American"), 0.6),
    ("medium brown", ("Punjabi", "Mexican", "Filipino", "Egyptian", "Brazilian", "Samoan", "Indonesian"), 0.25),
    ("light brown", ("Thai", "Peruvian", "Turkish", "Iranian", "Vietnamese", "Pakistani", "Moroccan"), 0.1),
    ("light olive", ("Italian", "Greek", "Chinese", "Korean", "Japanese", "Spanish", "Lebanese"), 0.05),
    ("very fair", ("Irish", "Swedish", "Polish", "Scottish", "Russian", "German", "Canadian"), 0.03),
)  # fmt: skip

# No buns, ponytails, tied hair or box braids: the image model often leaves them in place,
# and the hair model cannot see them well enough to catch it. Training never sees the old
# hair, only the shape of the area it covered, so loose long hair teaches the same thing.
LENGTHS = (("short", 0.42), ("medium", 0.4), ("long", 0.18))
COILED = {
    "short": ("a short afro", "a low fade with a coily top", "short twists", "cornrows", "a coily high top", "short waves"),
    "medium": ("a round afro", "a large afro", "finger-length dreadlocks", "chunky twists", "a blown-out afro", "a frohawk"),
    "long": ("shoulder-length dreadlocks", "long thick dreadlocks", "a long loose afro"),
}  # fmt: skip
LOOSE = {
    "short": ("a side parting", "a grown-out crew cut", "a textured crop", "a short fringe", "slicked-back hair", "a quiff", "spiky hair", "thinning hair", "a receding hairline", "an undercut with a longer top"),
    "medium": ("a messy mop of hair", "ear-length wavy hair", "chin-length straight hair", "loose curls", "thick curls", "a middle parting", "a bowl cut", "a shaggy layered cut"),
    "long": ("shoulder-length wavy hair", "long straight hair over his shoulders", "long curly hair", "shoulder-length straight hair", "a mullet"),
}  # fmt: skip
FEATURES = (
    "a round face", "a long narrow face", "a square jaw", "high cheekbones", "a broad nose", "a hooked nose",
    "a small nose", "full lips", "thin lips", "deep-set eyes", "hooded eyes", "heavy eyebrows", "thin eyebrows",
    "freckles", "old acne scars", "a double chin", "hollow cheeks", "wide-set eyes", "large ears", "a cleft chin",
    "a heavy brow", "a pointed chin", "crow's feet", "a crooked nose", "a mole on his cheek",
)  # fmt: skip
BEARDS = (
    ("a clean-shaven face", 40), ("light stubble", 16), ("heavy stubble", 8), ("a moustache", 7), ("a goatee", 6),
    ("a short trimmed beard", 11), ("a full thick beard", 8), ("a long beard", 4),
)  # fmt: skip
EXTRAS = (
    "an earring", "headphones around his neck", "earbuds in his ears", "a hearing aid", "a nose ring",
    "a scarf", "one hand resting on his chin", "a neck tattoo", "a chain necklace",
)  # fmt: skip
BUILDS = ("slim", "average", "average", "heavy", "muscular", "very thin", "stocky")
EXPRESSIONS = (
    "neutral", "neutral", "smiling with his mouth closed", "smiling broadly", "mid-sentence", "frowning slightly",
    "laughing", "raising his eyebrows", "tired", "serious",
)  # fmt: skip
ANGLES = (
    "looking straight at the camera", "looking straight at the camera", "looking straight at the camera",
    "with his head turned slightly left", "with his head turned slightly right",
    "with his head turned halfway left", "with his head turned halfway right",
    "with his chin raised", "looking slightly down", "with his head tilted left", "with his head tilted right",
    "seen from slightly above", "seen from slightly below",
)  # fmt: skip
PLACES = (
    (("in a kitchen", "in a living room", "in a bedroom", "in a hallway", "in a bathroom", "on a sofa", "at a desk", "in a home office"),
     ("warm ceiling light", "soft window light from one side", "a dim lamp", "bright daylight", "cool screen light", "mixed lamp and window light")),
    (("in an office", "in a barbershop", "in a cafe", "in a supermarket", "in a gym", "on a train", "in a lift", "in a classroom", "in a car", "in a workshop"),
     ("fluorescent light", "bright even light", "dim warm light", "daylight from a window", "harsh overhead light")),
    (("on a city street", "in a park", "on a balcony", "at a bus stop", "on a beach", "in a car park", "in a garden", "by a brick wall", "on a hiking trail"),
     ("an overcast sky", "hard midday sun", "low evening sun", "open shade", "street lights at night", "sun behind him")),
)  # fmt: skip
CAMERAS = (
    "Ordinary phone selfie", "Ordinary phone selfie", "Front-camera selfie with a slightly wide lens",
    "Slightly grainy laptop webcam photo", "Phone photo taken by a friend", "Slightly blurry low-light phone photo",
    "Cheap phone camera photo", "Sharp modern phone portrait",
)  # fmt: skip
CLOTHES = (
    "a plain t-shirt", "a white shirt", "a hoodie", "a denim jacket", "a suit and tie", "a polo shirt", "a wool jumper",
    "a tank top", "a football shirt", "a checked shirt", "a rain jacket", "a leather jacket", "a turtleneck",
    "work overalls", "a kurta", "a linen shirt", "a puffer jacket", "a striped t-shirt", "a cardigan", "scrubs",
)  # fmt: skip


@dataclass(frozen=True)
class Person:
    id: str
    split: str
    tone: str
    length: str
    glasses: bool
    prompt: str
    seed: int


def _hair(rng: random.Random, coiled_share: float, age: int, tone: str) -> tuple[str, str]:
    length = rng.choices([name for name, _ in LENGTHS], [share for _, share in LENGTHS])[0]
    style = rng.choice((COILED if rng.random() < coiled_share else LOOSE)[length])
    if age >= 45 and rng.random() < 0.6:
        colour = rng.choice(("greying", "grey", "white", "salt-and-pepper"))
    elif tone == "very fair":
        colour = rng.choice(("blond", "light brown", "red", "dark brown", "brown"))
    else:
        colour = rng.choice(("black", "black", "black", "dark brown", "brown"))
    return length, f"{colour} hair, {style}"


def person(number: int) -> Person:
    """Always the same person for the same number."""
    group = number // PER_DESCRIPTION
    rng = random.Random(f"strand-person-{group}")
    tone, homes, coiled = TONES[group % len(TONES)]
    age = rng.randint(21, 72)
    length, hair = _hair(rng, coiled, age, tone)
    beard = rng.choices([name for name, _ in BEARDS], [weight for _, weight in BEARDS])[0]
    glasses = rng.random() < 0.18
    extra = f", with {rng.choice(EXTRAS)}" if rng.random() < 0.12 else ""
    where, lights = rng.choice(PLACES)
    first, second = rng.sample(FEATURES, 2)
    prompt = (
        f"{rng.choice(CAMERAS)} of a {age}-year-old {rng.choice(homes)} man with {tone} skin, "
        f"{first}, {second} and a {rng.choice(BUILDS)} build. He has {hair}, and has {beard}"
        f"{', and wears glasses' if glasses else ''}{extra}. His expression is "
        f"{rng.choice(EXPRESSIONS)}, {rng.choice(ANGLES)}. He is {rng.choice(where)} under "
        f"{rng.choice(lights)}, wearing {rng.choice(CLOTHES)}. Head and shoulders, his whole head in "
        "the picture with space above his hair. Natural skin texture, unretouched, realistic."
    )
    split = "val" if group % HELD_BACK == 0 else "train"
    return Person(f"p{number:05}", split, tone, length, glasses, prompt, 20_000 + number)
