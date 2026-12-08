import numpy as np
import pytest

from clickdetect.detect import Params
from clickdetect.evaluate import (CLICK_PICTURE_MIN_BOXES, Picture, centres, click_picture, draw_clicks, label_spacing,
                                  passes, run_once, summarise, total)
from clickdetect.match import Score

from synthetic import field, live


def test_click_picture_is_the_first_with_enough_boxes():
    assert click_picture([5, 30, 40]) == 1
    assert click_picture([CLICK_PICTURE_MIN_BOXES, 3]) == 0
    assert click_picture([4, 9, 7]) == 1          # none has enough: the one with the most


def test_clicks_are_box_centres_and_nested_over_k():
    boxes = np.array([[0, 0, 10, 20], [100, 100, 20, 20], [50, 60, 8, 8], [7, 7, 2, 2]], float)
    assert centres(boxes)[0].tolist() == [5.0, 10.0]
    five, three = draw_clicks(boxes, 3, 1), draw_clicks(boxes, 2, 1)
    assert np.array_equal(five[:2], three)
    assert not np.array_equal(draw_clicks(boxes, 3, 1), draw_clicks(boxes, 3, 2))
    assert np.array_equal(draw_clicks(boxes, 3, 1), draw_clicks(boxes, 3, 1))


def test_label_spacing_is_the_nearest_neighbour_distance():
    boxes = np.array([[0, 0, 2, 2], [10, 0, 2, 2], [20, 0, 2, 2], [0, 50, 2, 2]], float)
    assert label_spacing(boxes) == pytest.approx(np.median([10.0, 10.0, 10.0, 50.0]))


def test_the_pass_marks():
    assert passes(Score(tp=92, fp=8, fn=8))                 # F1 0.92, count 0
    assert not passes(Score(tp=89, fp=11, fn=11))           # F1 0.89
    assert not passes(Score(tp=95, fp=20, fn=5))            # F1 high enough, count 15% over
    assert passes(Score(tp=90, fp=9, fn=10))                # F1 0.9047, count -1%


def make_pictures(n=3):
    out, images = [], {}
    for i in range(n):
        img, _, boxes = field(seed=10 + i)
        pid = f"s/p{i}.png"
        images[pid] = img
        out.append(Picture(f"p{i}.png", pid, boxes, img.shape[0] * img.shape[1] / 1e6))
    return out, images


def test_a_run_scores_every_picture_and_finds_most_plants():
    pics, images = make_pictures()
    params = Params(engine="shuffle-s2", step=0.4, thr=0.4)
    run = run_once(pics, live(images), params, 5, 0, keep_points=True)
    assert [r["name"] for r in run["pictures"]] == ["p0.png", "p1.png", "p2.png"]
    assert run["clicked"] == "p0.png"
    assert total(run).f1 > 0.9
    assert len(run["pictures"][0]["points"]) == run["pictures"][0]["tp"] + run["pictures"][0]["fp"]
    assert total(run, skip_clicked=True).labelled == total(run).labelled - len(pics[0].boxes)


def test_seeds_change_the_clicks_and_summary_reports_the_spread():
    pics, images = make_pictures(2)
    params = Params(engine="shuffle-s2", step=0.4, thr=0.4)
    runs = [run_once(pics, live(images), params, 5, s) for s in range(4)]
    s = summarise(runs)
    assert s["runs"] == 4 and 0 <= s["passed_seeds"] <= 4
    assert s["f1_min"] <= s["f1_mean"] <= s["f1_max"]
    assert s["count_error_min"] <= s["count_error_max"]
