import numpy as np
import pytest

from clickdetect.detect import Params, detect, estimate_size, find_peaks, fit, plan
from clickdetect.evaluate import centres
from clickdetect.features import extract
from clickdetect.match import score

from synthetic import FakeBackbone, field, live


def blobs(shape=(60, 120), spots=((20, 20), (20, 60), (40, 100)), height=5.0):
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    z = np.full(shape, -2.0, np.float32)
    for r, c in spots:
        z += (height * np.exp(-((yy - r) ** 2 + (xx - c) ** 2) / 8.0)).astype(np.float32)
    return z


def test_peaks_are_found_where_the_blobs_are():
    z = blobs()
    pts, s = find_peaks(z, np.ones(z.shape, bool), 8.0, 8.0, 0.0, 40.0)
    assert len(pts) == 3
    found = sorted(map(tuple, np.round(pts / 8.0 - 0.5).astype(int)))
    assert found == [(20, 20), (60, 20), (100, 40)]         # x, y in cells
    assert list(s) == sorted(s, reverse=True)


def test_the_threshold_drops_weak_peaks():
    z = blobs(spots=((20, 20), (20, 60)))
    z[15:25, 55:65] -= 4.0
    pts, _ = find_peaks(z, np.ones(z.shape, bool), 8.0, 8.0, 1.0, 40.0)
    assert len(pts) == 1


def test_peaks_closer_than_the_distance_are_merged():
    z = blobs(spots=((20, 20), (20, 25)))
    near, _ = find_peaks(z, np.ones(z.shape, bool), 8.0, 8.0, 0.0, 12.0, smooth=0)
    far, _ = find_peaks(blobs(spots=((20, 20), (20, 25))), np.ones(z.shape, bool), 8.0, 8.0, 0.0, 12.0, smooth=1.5)
    assert len(near) in (1, 2) and len(far) == 1
    wide, _ = find_peaks(z, np.ones(z.shape, bool), 8.0, 8.0, 0.0, 80.0)
    assert len(wide) == 1


def test_invalid_cells_are_never_peaks():
    z = blobs()
    valid = np.ones(z.shape, bool)
    valid[:, 50:] = False
    pts, _ = find_peaks(z, valid, 8.0, 8.0, 0.0, 40.0)
    assert len(pts) == 1 and pts[0, 0] < 50 * 8


def test_nothing_above_the_threshold_gives_no_points():
    z = blobs()
    pts, s = find_peaks(z, np.ones(z.shape, bool), 8.0, 8.0, 100.0, 40.0)
    assert pts.shape == (0, 2) and s.shape == (0,)


def test_subcell_refinement_moves_toward_the_true_peak():
    yy, xx = np.mgrid[:30, :30]
    z = (5 * np.exp(-((yy - 15) ** 2 + (xx - 15.4) ** 2) / 6.0)).astype(np.float32)
    plain, _ = find_peaks(z, np.ones(z.shape, bool), 10.0, 10.0, 1.0, 50.0, refine=False)
    fine, _ = find_peaks(z, np.ones(z.shape, bool), 10.0, 10.0, 1.0, 50.0, refine=True)
    truth = (15.4 + 0.5) * 10.0
    assert abs(fine[0, 0] - truth) < abs(plain[0, 0] - truth)


def provider_for(img):
    return live({"p": img})


def test_size_grows_with_the_plant():
    sizes = []
    for radius in (8, 16):
        img, centres_, _ = field(width=1200, height=500, radius=radius, rows=(120, 250, 380), spacing=radius * 5)
        sizes.append(estimate_size(extract(FakeBackbone(), img, 0), centres_[::11][:5], 0))
    assert sizes[1] > 1.4 * sizes[0]


def test_size_works_from_one_click_and_does_not_see_the_boxes():
    img, c, _ = field()
    fm = extract(FakeBackbone(), img, 0)
    one = estimate_size(fm, c[:1], 0)
    assert 8 < one < 80
    assert estimate_size(fm, np.array([[5.0, 5.0]]), 0) > 0     # a click on bare soil still gives a number


def test_plan_chooses_a_rung_from_the_size():
    img, c, _ = field()
    p = Params(engine="shuffle-s2", step=0.5)
    pl = plan(provider_for(img), "p", c[::9][:5], p, 0)
    assert pl.step_px == pytest.approx(0.5 * pl.size_px)
    assert -14 <= pl.rung <= 4


def test_end_to_end_on_a_drawn_field():
    img, c, boxes = field(weeds=6, seed=3)
    prov = provider_for(img)
    params = Params(engine="shuffle-s2", step=0.4, nms=0.7, thr=0.4)
    clicks = c[::9][:6]
    pl = plan(prov, "p", clicks, params, 0)
    model = fit(prov, "p", clicks, params, pl, 0)
    pts, _ = detect(prov("p", "shuffle-s2", pl.rung), model, params, pl)
    s = score(pts, boxes)
    assert s.f1 > 0.9
    # The weeds are another colour and carry no box: very few detections may sit on them.
    assert s.fp <= 0.1 * len(boxes)


def test_padding_gives_no_detections():
    img, c, boxes = field(padding=40, seed=4)
    prov = provider_for(img)
    params = Params(engine="shuffle-s2", step=0.4, thr=0.3)
    clicks = c[::9][:6]
    pl = plan(prov, "p", clicks, params, 0)
    model = fit(prov, "p", clicks, params, pl, 0)
    pts, _ = detect(prov("p", "shuffle-s2", pl.rung), model, params, pl)
    h, w = img.shape[:2]
    assert ((pts[:, 0] > 40) & (pts[:, 0] < w - 40) & (pts[:, 1] > 40) & (pts[:, 1] < h - 40)).all()


def test_the_same_clicks_and_seed_give_the_same_points():
    img, c, _ = field(seed=5)
    prov = provider_for(img)
    params = Params(engine="shuffle-s2", step=0.4)
    out = []
    for _ in range(2):
        pl = plan(prov, "p", c[::9][:5], params, 7)
        model = fit(prov, "p", c[::9][:5], params, pl, 7)
        out.append(detect(prov("p", "shuffle-s2", pl.rung), model, params, pl)[0])
    assert np.array_equal(out[0], out[1])


def test_params_round_trip(tmp_path):
    import json
    p = Params(engine="shuffle-s3", step=0.3, neg="far")
    f = tmp_path / "s.json"
    f.write_text(json.dumps({"engines": {"shuffle": p.to_dict()}}))
    assert Params.load(f, "shuffle") == p


def test_dino_is_not_asked_for_cells_finer_than_twice_its_patch_density():
    from clickdetect.detect import MAX_RUNG, rung_of
    assert rung_of("dino", 1.0) == MAX_RUNG["dino"] == 2
    assert rung_of("shuffle-s2", 1.0) == 4
    assert rung_of("dino", 14.0) == 0
