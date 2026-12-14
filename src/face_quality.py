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

Measured on the gala -- all 47,030 faces, not a sample:

      0-10    6.7%  nothing usable: faces on the projection screen, smears
     10-20    1.9%  still the screen, with the odd badly underexposed face
     20-40    3.2%  mixed: real people appear, and screen faces still do
     40+       88%  real faces, almost without exception

so MIN_SHARPNESS sits at 20, the point below which nothing real has yet
appeared. It is a bar on starting a person, not on being remembered: a
face below it is still indexed, still searchable, and may still be hung
on a person it plainly belongs to.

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
MIN_SHARPNESS = 20.0

# The largest crop a face is judged at, so a 400-pixel face and a 112-pixel
# one are judged on the detail they hold rather than on how many pixels they
# span. A smaller face is measured at its own size and never enlarged:
# enlarging invents pixels, and the variance of invented pixels says more
# about the interpolation than about the face. (cv2's INTER_AREA, correct for
# shrinking, degenerates to nearest-neighbour when it enlarges -- it hands
# back block edges, which read as detail. Measured against the honest method
# on the same 1,407 faces, that inflated small faces by up to five times and
# moved one face in twenty across the bar.)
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
    longest = max(crop.shape[0], crop.shape[1])
    if longest > JUDGE_SIZE:
        scale = JUDGE_SIZE / float(longest)
        crop = cv2.resize(
            crop,
            (max(1, int(round(crop.shape[1] * scale))),
             max(1, int(round(crop.shape[0] * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    grey = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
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
