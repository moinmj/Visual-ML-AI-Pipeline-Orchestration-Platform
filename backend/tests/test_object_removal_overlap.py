"""Overlap handling of the Object Removal recipe (no model / GPU needed: the outlines are drawn by hand)."""
import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from backend.app.recipes.vision.object_removal import ObjectRemovalRecipe as R  # noqa: E402

H, W = 600, 900


def rect(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.int32)


def obj(label, poly, conf=0.9, action=None):
    return {"label": label, "confidence": conf, "poly": poly, "action": action,
            "x_min": poly[:, 0].min(), "y_min": poly[:, 1].min(), "x_max": poly[:, 0].max(), "y_max": poly[:, 1].max()}


def pixels(poly):
    z = np.zeros((H, W), np.uint8)
    cv2.fillPoly(z, [poly], 255)
    return z > 0


def test_bag_on_kept_bench_is_removed_even_when_bench_outline_covers_it():
    bench = obj("bench", rect(250, 300, 650, 420), action="kept")
    bag = obj("handbag", rect(400, 270, 470, 330), action="removed")  # rows 300-330 are inside the bench outline
    dog = obj("dog", rect(40, 330, 200, 480), action="removed")
    mask = R._build_removal_mask(H, W, [bench, bag, dog], 10)
    assert (mask[pixels(bag["poly"])] > 0).all()
    assert (mask[pixels(dog["poly"])] > 0).all()
    body = cv2.erode((pixels(bench["poly"]) & ~pixels(bag["poly"])).astype(np.uint8) * 255, np.ones((9, 9), np.uint8)) > 0
    assert not (mask[body] > 0).any()  # the bench itself is untouched


def test_halo_never_grows_into_a_kept_object():
    bench = obj("bench", rect(250, 300, 650, 420), action="kept")
    bag = obj("handbag", rect(400, 250, 470, 298), action="removed")  # next to the bench, not overlapping
    assert not (R._build_removal_mask(H, W, [bench, bag], 10)[300:420, 250:650] > 0).any()


def test_crowd_person_in_front_stays_whole_and_person_behind_is_erased():
    front = obj("person", rect(300, 100, 400, 500), action="kept")   # feet lower in the photo = closer
    behind = obj("person", rect(360, 110, 460, 470), action="removed")
    mask = R._build_removal_mask(H, W, [front, behind], 10)
    assert not (mask[pixels(front["poly"])] > 0).any()
    assert (mask[110:470, 402:460] > 0).all()


def test_crowd_removed_person_in_front_takes_the_overlap():
    kept = obj("person", rect(300, 100, 400, 500), action="kept")
    removed = obj("person", rect(360, 110, 460, 540), action="removed")  # closer than the kept one
    mask = R._build_removal_mask(H, W, [kept, removed], 10)
    assert (mask[120:500, 370:395] > 0).all()
    assert not (mask[150:450, 300:350] > 0).any()


def test_duplicate_detections_are_merged_keeping_the_most_confident():
    objs = [obj("person", rect(300, 100, 400, 500), 0.9), obj("person", rect(305, 104, 402, 498), 0.6),
            obj("person", rect(600, 100, 700, 500), 0.5)]
    out = R._merge_duplicates(objs, H, W)
    assert len(out) == 2 and out[0]["confidence"] == 0.9


def test_small_objects_get_a_smaller_halo():
    tiny = obj("person", rect(100, 100, 120, 150), action="removed")
    xs = np.where(R._build_removal_mask(H, W, [tiny], 10) > 0)[1]
    assert 100 - xs.min() < 10


def test_one_bag_detected_as_two_classes_is_merged():
    # real case: 'handbag' 0.38 and 'backpack' 0.54 with almost the same box
    bag_a = obj("handbag", rect(960, 368, 1076, 521), 0.38)
    bag_b = obj("backpack", rect(961, 367, 1077, 521), 0.54)
    bench = obj("bench", rect(899, 340, 1269, 665), 0.94)
    out = R._merge_duplicates([bag_a, bag_b, bench], 768, 1376)
    assert sorted(o["label"] for o in out) == ["backpack", "bench"]


def test_different_objects_that_only_touch_are_not_merged():
    person = obj("person", rect(300, 100, 400, 500), 0.9)
    backpack = obj("backpack", rect(330, 150, 380, 260), 0.6)  # on the person's back: much smaller, not a duplicate
    assert len(R._merge_duplicates([person, backpack], H, W)) == 2