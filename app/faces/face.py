"""One detected face, and how people are labelled Person A, B, C ..."""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class Face:
    index: int                                  # position after left-to-right sort (0-based)
    label: str                                  # "Person A", ...
    letter: str                                 # "A", ...
    x: int
    y: int
    w: int
    h: int
    score: float                                # YuNet detection confidence (0-1)
    landmarks: list[tuple[float, float]] = field(default_factory=list)  # 5 points
    photo: int = 0                              # which uploaded photo (0-based) in multi-photo mode

    @property
    def cx(self) -> float:
        return self.x + self.w / 2

    @property
    def cy(self) -> float:
        return self.y + self.h / 2

    @property
    def area(self) -> int:
        return self.w * self.h


def person_letter(index: int) -> str:
    """0 -> A, 25 -> Z, 26 -> AA, 27 -> AB ... (spreadsheet-style)."""
    if index < 0:
        raise ValueError("index must be non-negative")
    letters = ""
    n = index + 1
    while n:
        n, rem = divmod(n - 1, 26)
        letters = chr(65 + rem) + letters
    return letters


def label_across_photos(per_photo: list[list[Face]]) -> list[Face]:
    """Give faces from several photos one continuous labelling: photo 1's faces
    left to right (Person A, B, ...), then photo 2's, and so on."""
    faces: list[Face] = []
    for p, photo_faces in enumerate(per_photo):
        for f in photo_faces:
            f.photo = p
            f.index = len(faces)
            f.letter = person_letter(f.index)
            f.label = f"Person {f.letter}"
            faces.append(f)
    return faces


def roll_angle(face: Face) -> float | None:
    """In-plane head tilt in degrees from the two eye landmarks (0 = level)."""
    if len(face.landmarks) < 2:
        return None
    (ax, ay), (bx, by) = sorted(face.landmarks[:2])  # sort by x: image-left eye first
    if bx - ax < 1e-6:
        return None
    return float(math.degrees(math.atan2(by - ay, bx - ax)))
