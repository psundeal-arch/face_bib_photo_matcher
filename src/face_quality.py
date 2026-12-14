"""How much face is actually in a face.

A detector will happily find a face on a projection screen, in a poster, or
in the blurred background of a group shot. Those faces are real -- they are
genuinely pictures of someone -- but they carry almost no identity: washed
out, low contrast, barely sharper than noise. Their embeddings end up weak
and generic, which has two consequences, and we saw both in one evening:

  * weak faces look like each other, so they gather into one enormous
    "person" that is nobody, dragging a real person in with them;
  * weak faces look like nobody in particular, so the rest of them form
    hundreds of two-face "people" who can never be joined to their owner.

The measure here is the variance of the Laplacian over a fixed-size grey
crop -- the standard cheap focus measure. It is deliberately computed on a
112x112 resize so that a big face and a small one are judged on the detail
they hold, not on how many pixels they happen to span.

Measured on the gala (1,407 faces sampled from 300 photographs), the two
populations separate with a gap between them:

      0-5     11.0%  all unusable: the projection screen, smears
      5-10     4.1%  mostly screen faces and blown-out highlights
     10-20     5.5%  mixed: dark but real faces, and one hand
     20-40     8.7%  real, recognisable people
     40+        70%  clean

so MIN_SHARPNESS sits at 10, where almost everything below is screen or
smear and real faces have not yet started to appear.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover - the website does not need OpenCV
    cv2 = None

# Below this, a face is not allowed to start a person of its own. It is still
# indexed, still searchable, and can still be attached to a person it clearly
# belongs to -- the gate is on seeding a cluster, not on remembering the face.
MIN_SHARPNESS = 10.0

# The crop every face is judged at, so that sharpness means the same thing
# for a face 40 pixels wide and one 400 wide.
JUDGE_SIZE = 112


def sharpness_of(image, bbox: Optional[Sequence[float]]) -> Optional[float]:
    """The variance of the Laplacian over this face, or None if it cannot be had.

    `image` is a BGR array as OpenCV reads them; `bbox` is (left, top, right,
    bottom) in that image's own pixels.
    """
    if cv2 is None or image is None or bbox is None or len(bbox) < 4:
        return None
    height, width = image.shape[:2]
    left, top, right, bottom = (int(round(float(v))) for v in bbox[:4])
    left, top = max(0, left), max(0, top)
    right, bottom = min(width, right), min(height, bottom)
    if right - left < 8 or bottom - top < 8:
        return None
    crop = image[top:bottom, left:right]
    if crop.size == 0:
        return None
    small = cv2.resize(crop, (JUDGE_SIZE, JUDGE_SIZE), interpolation=cv2.INTER_AREA)
    grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
    return float(cv2.Laplacian(grey, cv2.CV_64F).var())


def is_sharp_enough(sharpness: Optional[float], minimum: float = MIN_SHARPNESS) -> bool:
    """Whether this face may start a person of its own.

    A face we have never measured is given the benefit of the doubt: every
    face scanned before this measure existed would otherwise vanish from the
    gallery the moment the gate was switched on.
    """
    if sharpness is None:
        return True
    return float(sharpness) >= minimum
