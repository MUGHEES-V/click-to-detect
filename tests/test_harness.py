import json

import cv2
import numpy as np
import pytest

from clickdetect.detect import Params
from clickdetect.harness import Harness, at_k, headline, pictures_of

from synthetic import FakeBackbone, field


def make_dataset(root, sessions=(("maize", "1_a_2019_1"), ("maize", "2_b_2019_1"), ("sugarbeet", "1_c_2018_1"))):
    """A tiny dataset in the layout of the real one: crop/session/*.png and crop/session.json with COCO boxes."""
    for n, (crop, name) in enumerate(sessions):
        folder = root / crop / name
        folder.mkdir(parents=True)
        images, annotations = [], []
        for i in range(3):
            img, _, boxes = field(seed=100 * n + i)
            fn = f"pic{i}.png"
            cv2.imencode(".png", img)[1].tofile(str(folder / fn))
            images.append({"id": i, "file_name": fn, "width": img.shape[1], "height": img.shape[0]})
            annotations += [{"image_id": i, "bbox": [float(v) for v in b]} for b in boxes]
        (root / crop / f"{name}.json").write_text(json.dumps({"images": images, "annotations": annotations}))


@pytest.fixture
def harness(tmp_path):
    make_dataset(tmp_path / "data")
    return Harness(tmp_path / "data", tmp_path / "cache", lambda key: FakeBackbone())


PARAMS = Params(engine="shuffle-s2", step=0.4, thr=0.4)


def test_sessions_and_split_follow_the_names(harness):
    assert sorted(harness.sessions) == ["maize/1_a_2019_1", "maize/2_b_2019_1", "sugarbeet/1_c_2018_1"]
    assert harness.split == {"maize/1_a_2019_1": "tune", "maize/2_b_2019_1": "held-out", "sugarbeet/1_c_2018_1": "tune"}
    pics = pictures_of(harness.sessions["maize/1_a_2019_1"])
    assert [p.name for p in pics] == ["pic0.png", "pic1.png", "pic2.png"]
    assert pics[0].megapixels == pytest.approx(960 * 400 / 1e6)


def test_features_are_extracted_once_and_then_read_from_the_cache(harness):
    keys = ["maize/1_a_2019_1"]
    harness.evaluate(keys, PARAMS, [5], [0], workers=1)
    first = len(harness.timings)
    assert first > 0 and harness.cache.size_bytes() > 0
    harness.evaluate(keys, PARAMS, [5], [0], workers=1)
    assert len(harness.timings) == first


def test_sizes_do_not_depend_on_the_settings_and_are_kept_on_disk(harness, tmp_path):
    keys = ["maize/1_a_2019_1"]
    a = harness.sizes(keys, [5], [0, 1])
    b = Harness(tmp_path / "data", tmp_path / "cache", None).sizes(keys, [5], [0, 1])      # no backbone: must come from the file
    assert a == b and all(v > 0 for v in a.values())


def test_results_have_the_expected_shape_and_a_good_score(harness):
    keys = ["maize/1_a_2019_1", "sugarbeet/1_c_2018_1"]
    res = harness.evaluate(keys, PARAMS, [3, 5], [0, 1], workers=2, keep_points=True)
    assert set(res) == set(keys) and all(len(v) == 4 for v in res.values())
    run = res[keys[0]][0]
    assert {"k", "seed", "clicked", "size_px", "step_px", "rung", "pictures", "seconds"} <= set(run)
    assert "points" in run["pictures"][0]
    h = headline(res, 5)
    assert h["sessions"] == 2 and h["seeds"] == 2 and len(h["passed_per_seed"]) == 2
    assert h["f1_mean_over_sessions"] > 0.85
    assert all(r["k"] == 3 for r in at_k(res, 3)[keys[0]])


def test_the_same_run_twice_gives_the_same_result(harness):
    keys = ["maize/1_a_2019_1"]
    a = harness.evaluate(keys, PARAMS, [5], [3], workers=1)
    b = harness.evaluate(keys, PARAMS, [5], [3], workers=1)
    strip = lambda r: [{k: v for k, v in run.items() if k != "seconds"} for run in r[keys[0]]]
    assert strip(a) == strip(b)


def test_a_fixed_step_overrides_the_planned_one(harness):
    from clickdetect.harness import session_spacing
    key = "maize/1_a_2019_1"
    spacing = session_spacing(harness.pics(key))
    assert spacing == pytest.approx(60.0, rel=0.1)           # drawn 60 pixels apart
    res = harness.evaluate([key], PARAMS, [5], [0], workers=1, steps={key: spacing / 3})
    assert res[key][0]["step_px"] == pytest.approx(spacing / 3, rel=0.01)
    other = harness.evaluate([key], PARAMS, [5], [0], workers=1)
    assert other[key][0]["step_px"] != res[key][0]["step_px"]
