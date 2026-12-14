"""One burst of shooting is one moment, not forty photographs.

A photographer holding the shutter down produces nine frames a second. On a
person's page that reads as the same picture over and over: one person's 814
photographs are 143 moments. So the page shows the moment, with the rest of
the frames folded behind it.

Nothing is thrown away -- every frame stays in the list, stays selectable and
stays in the download.

Telling one camera's burst from two photographers who happened to fire in the
same second would be a job for a camera id, and there is none to be had:
Google Photos strips the EXIF from what a share link serves (the original
comes back with zero tags, the resized copy with only `Software: Google`),
the album listing carries no camera field, and 9,574 of the gala's 9,593
photographs have an opaque Google id where a file name would be.

The photograph answers it better anyway. Measured over two people's pages,
for consecutive frames shot within three seconds the face moves 0.08 of its
own width (median, p90 0.45) and changes size by a factor of 1.01; for frames
further apart it moves 1.65 to 2.30 widths. A twentyfold gap, so a face that
stays put is the same camera on the same subject, and a face that jumps is
somebody else's angle.
"""
from __future__ import annotations

import datetime as dt
from typing import Any, Dict, List, Optional, Sequence

# Nine frames a second is what a burst looks like; three seconds holds a burst
# together without swallowing the next pose.
BURST_SECONDS = 3.0
# How far the face may drift between two frames, in multiples of its own
# width. Within a burst the p90 is 0.45, so 1.5 is generous on purpose: the
# point is to catch another camera's angle, not to split a real burst.
MAX_FACE_DRIFT = 1.5
# And how much it may change size. Within a burst the p90 is 1.07.
MAX_FACE_SIZE_RATIO = 1.6


def _when(photo: Dict[str, Any]) -> Optional[dt.datetime]:
    text = str(photo.get("taken_at") or "").strip()
    if not text:
        return None
    try:
        return dt.datetime.fromisoformat(text)
    except ValueError:
        return None


def _face(photo: Dict[str, Any]):
    """The face box as (centre x, centre y, width), or None."""
    left, top = photo.get("face_left"), photo.get("face_top")
    right, bottom = photo.get("face_right"), photo.get("face_bottom")
    if None in (left, top, right, bottom):
        return None
    width = float(right) - float(left)
    if width <= 0:
        return None
    return ((float(left) + float(right)) / 2.0,
            (float(top) + float(bottom)) / 2.0,
            width)


def _face_stayed_put(before: Dict[str, Any], after: Dict[str, Any]) -> bool:
    """Did this person's face hold its place and its size between the two?

    With no box on either side the question cannot be asked, and the answer
    is yes: better to fold two frames that belong apart than to break a real
    burst into forty cards because a box is missing.
    """
    a, b = _face(before), _face(after)
    if a is None or b is None:
        return True
    drift = ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5 / max(a[2], b[2])
    ratio = max(a[2], b[2]) / min(a[2], b[2])
    return drift <= MAX_FACE_DRIFT and ratio <= MAX_FACE_SIZE_RATIO


def _same_moment(before: Dict[str, Any], after: Dict[str, Any]) -> bool:
    if before.get("album_id") != after.get("album_id"):
        return False  # two albums are two photographers
    first, second = _when(before), _when(after)
    if first is None or second is None:
        return False  # an undated photograph stands alone
    if abs((second - first).total_seconds()) > BURST_SECONDS:
        return False
    return _face_stayed_put(before, after)


def pick_representative(photos: Sequence[Dict[str, Any]],
                        indexes: Sequence[int]) -> int:
    """The frame to show for this moment: the one where the face is sharpest.

    A burst always holds a few frames that did not catch focus. Where nothing
    was measured -- an album whose sharpness has not been filled in -- the
    first frame stands, which is the order the page already had.
    """
    best, best_sharpness = indexes[0], None
    for i in indexes:
        sharpness = photos[i].get("face_sharpness")
        if sharpness is None:
            continue
        if best_sharpness is None or float(sharpness) > best_sharpness:
            best, best_sharpness = i, float(sharpness)
    return best


def group_into_moments(photos: Sequence[Dict[str, Any]]) -> List[List[int]]:
    """Group consecutive photographs into moments, representative first.

    `photos` arrives in the order the page shows it. Each is a dict carrying
    `album_id`, `taken_at`, this person's `face_sharpness`, and that face's
    `face_left/top/right/bottom`.
    """
    moments: List[List[int]] = []
    for i, photo in enumerate(photos):
        if i and _same_moment(photos[i - 1], photo):
            moments[-1].append(i)
        else:
            moments.append([i])
    ordered: List[List[int]] = []
    for group in moments:
        if len(group) == 1:
            ordered.append(group)
            continue
        lead = pick_representative(photos, group)
        ordered.append([lead] + [i for i in group if i != lead])
    return ordered


def newest_first(photos: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Newest first, with the undated keeping the order they arrived in.

    A RunSignup race records no times at all, and a search page's own order
    is its relevance. Sorting those to the back by their missing date would
    throw that away, so they fall in behind instead.
    """
    dated = [p for p in photos if _when(p) is not None]
    undated = [p for p in photos if _when(p) is None]
    dated.sort(key=lambda p: _when(p), reverse=True)  # stable: ties keep order
    return dated + undated


def fold_into_cards(photos: Sequence[Dict[str, Any]]):
    """The page's list, with each burst behind one card.

    Returns the same photographs, none added and none dropped, each marked
    with the moment it belongs to; the frame that leads a moment carries
    `moment_size`, and the ones folded behind it carry `extra`. Also returns
    how many moments there are, which is how many cards the page shows.
    """
    moments = group_into_moments(photos)
    folded: List[Dict[str, Any]] = []
    for number, group in enumerate(moments):
        for place, index in enumerate(group):
            photo = photos[index]
            photo["moment"] = number
            if place == 0:
                if len(group) > 1:
                    photo["moment_size"] = len(group)
            else:
                # A frame the page keeps but shows no card for: still picked
                # over, still downloadable, just behind its moment.
                photo["extra"] = True
            folded.append(photo)
    return folded, len(moments)
