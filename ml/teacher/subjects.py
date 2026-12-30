"""Who appears in the test set, and which styles they are given."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

PHOTO_LIST = Path(__file__).with_name("photos.csv")

KEEP = (
    "Keep his face, expression, skin tone, ears, clothes, pose, lighting, camera "
    "angle and background exactly the same. Realistic unretouched photo."
)


@dataclass(frozen=True)
class Style:
    id: str
    name: str
    prompt: str
    #: Where the change belongs, for the automatic checks.
    region: str

    def prompt_for(self, glasses: bool) -> str:
        """Naming glasses puts them on men who have none, so only name them when worn."""
        return f"{self.prompt} Keep his glasses." if glasses else self.prompt


STYLES = (
    Style(
        "buzz",
        "Buzz cut",
        "Give this man a buzz cut: his head hair clipped to an even 6 millimetres all over, in "
        "his natural hair colour, with a natural hairline and the scalp faintly visible through "
        f"the hair. Do not change his facial hair. {KEEP}",
        "top",
    ),
    Style(
        "stubble",
        "Short stubble",
        "Give this man short, even beard stubble, 3 millimetres long, on his jaw, chin, cheeks "
        "and upper lip, in his natural beard colour. If he has a longer beard or moustache, trim "
        f"it down to that stubble. Do not change the hair on his head. {KEEP}",
        "jaw",
    ),
)


# The usual buzz cut wording leaves shoulder-length hair hanging at the back. "Cut off"
# removed it for all eight of the hardest cases in a side-by-side test at full size.
# "Everywhere" worked for about half of them, so it is only a fallback.
BUZZ_EVERYWHERE = (
    "Give this man a buzz cut: every hair on his head, on the top, the sides and the back, is "
    "clipped to an even 6 millimetres, in his natural hair colour, with a natural hairline and "
    "the scalp faintly visible through the hair. His ears, neck and shoulders are bare. Do not "
    f"change his facial hair. {KEEP}"
)
BUZZ_CUT_OFF = (
    "Cut off all of this man's long hair and give him a buzz cut: his head hair clipped to an "
    "even 6 millimetres all over, in his natural hair colour, with a natural hairline and the "
    "scalp faintly visible through the hair. No hair hangs behind his ears or over his neck and "
    "shoulders. The background and his clothes show there instead. Do not change his facial "
    f"hair. {KEEP}"
)


@dataclass(frozen=True)
class Photo:
    """A square head crop of an openly licensed photo."""

    id: str
    split: str
    left: int
    top: int
    size: int
    glasses: bool
    author: str
    source: str
    licence: str

    @property
    def url(self) -> str:
        return f"https://open-images-dataset.s3.amazonaws.com/{self.split}/{self.id}.jpg"


def photos() -> list[Photo]:
    with PHOTO_LIST.open(newline="", encoding="utf-8") as file:
        return [
            Photo(
                row["id"],
                row["split"],
                int(row["left"]),
                int(row["top"]),
                int(row["size"]),
                row["glasses"] == "yes",
                row["author"],
                row["source"],
                row["licence"],
            )
            for row in csv.DictReader(file)
        ]


# Invented people fill the gaps in the real photos. Every skin tone gets the same
# number of portraits and its own spread of hair, light and angles.
SKIN = ("very dark brown", "dark brown", "medium brown", "light brown", "light olive", "very fair")
HAIR = {
    "very dark brown": ("a short afro", "a coily high top", "shoulder-length dreadlocks", "cornrows", "a large round afro", "short twists"),
    "dark brown": ("thick wavy black hair", "a medium afro", "long straight black hair", "curly black hair", "a side-parted black haircut", "short dreadlocks"),
    "medium brown": ("curly dark hair", "straight black hair with a fringe", "slicked-back black hair", "a messy black mop of hair", "shoulder-length wavy hair", "thick greying hair"),
    "light brown": ("a dark quiff", "straight black chin-length hair", "loose dark curls", "a textured crop", "thinning black hair", "a man bun"),
    "light olive": ("dark wavy hair", "a long dark ponytail", "salt-and-pepper hair", "spiky black hair", "dense dark curls", "a middle parting with chin-length hair"),
    "very fair": ("messy blond hair", "ginger curls", "grey swept-back hair", "long light brown hair", "a receding brown hairline", "a brown bowl cut"),
}  # fmt: skip
AGE = (24, 31, 38, 46, 55, 67)
BEARD = (
    "clean shaven",
    "a full thick beard",
    "clean shaven",
    "a moustache",
    "a long beard",
    "patchy short facial hair",
)
ANGLE = (
    "looking straight at the camera",
    "head turned slightly to his left",
    "looking straight at the camera and smiling",
    "head turned a quarter to his right",
    "chin slightly raised",
    "head tilted to one side",
)
PLACE = (
    "in a kitchen under warm ceiling light",
    "beside a window in soft daylight",
    "outdoors on an overcast street",
    "in a dim living room lit by one lamp",
    "in an office under fluorescent light",
    "outdoors in hard midday sun",
    "in a barbershop",
)


@dataclass(frozen=True)
class Portrait:
    """An invented person."""

    prompt: str
    glasses: bool


def portraits(count: int) -> list[Portrait]:
    """Descriptions of invented people, balanced across skin tones."""
    people = []
    for n in range(count):
        skin = SKIN[n % len(SKIN)]
        round_ = n // len(SKIN)
        # Offsets keep one trait from always appearing with another.
        pick = n + round_
        glasses = n % 5 == 3
        wearing = ", wearing glasses" if glasses else ""
        prompt = (
            f"Ordinary phone selfie of a {AGE[(pick * 5 + 1) % len(AGE)]}-year-old man with {skin} "
            f"skin and {HAIR[skin][round_ % 6]}, {BEARD[(pick + round_) % len(BEARD)]}{wearing}, "
            f"{ANGLE[(pick + 2 * round_) % len(ANGLE)]}, {PLACE[n % len(PLACE)]}. Head and "
            "shoulders with space above his hair, natural skin texture, unretouched, realistic."
        )
        people.append(Portrait(prompt, glasses))
    return people
