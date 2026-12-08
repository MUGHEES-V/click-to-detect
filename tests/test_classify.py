import numpy as np
import pytest

from clickdetect.classify import fit_logistic, negatives, positive_cells, train
from clickdetect.features import extract

from synthetic import FakeBackbone, field


def test_logistic_separates_two_clouds():
    rng = np.random.default_rng(0)
    x = np.vstack([rng.normal(1, 0.5, (40, 5)), rng.normal(-1, 0.5, (40, 5))])
    y = np.r_[np.ones(40), np.zeros(40)]
    w = np.full(80, 1 / 80)
    theta, bias = fit_logistic(x, y, w, lam=0.01)
    pred = (x @ theta + bias) > 0
    assert (pred == (y > 0)).mean() > 0.97


def test_a_stronger_penalty_shrinks_the_weights():
    rng = np.random.default_rng(1)
    x = np.vstack([rng.normal(1, 1, (30, 4)), rng.normal(-1, 1, (30, 4))])
    y = np.r_[np.ones(30), np.zeros(30)]
    w = np.full(60, 1 / 60)
    small, _ = fit_logistic(x, y, w, lam=0.001)
    big, _ = fit_logistic(x, y, w, lam=10.0)
    assert np.linalg.norm(big) < np.linalg.norm(small)


def test_one_click_is_enough_to_fit():
    img, centres, _ = field()
    fm = extract(FakeBackbone(), img, 0)
    model = train(fm, centres[:1], 0.01, "random", 200, 30.0, 0.0, 0)
    z = model.scores(fm)
    r, c = fm.cell_of(*centres[0])
    assert z[r, c] > 0 and model.reference > 0


def test_clicked_plants_score_above_soil():
    img, centres, _ = field()
    fm = extract(FakeBackbone(), img, 0)
    model = train(fm, centres[::7][:5], 0.01, "random", 300, 30.0, 0.0, 0)
    z = model.scores(fm)
    plants = [z[fm.cell_of(x, y)] for x, y in centres]
    soil = z[fm.cell_of(480, 170)]
    assert np.median(plants) > 0 > soil


def test_negatives_keep_away_from_the_clicks():
    img, centres, _ = field()
    fm = extract(FakeBackbone(), img, 0)
    clicks = centres[:3]
    cells = negatives(fm, [fm.cell_of(*c) for c in clicks], clicks, 40.0, 100, "random", np.random.default_rng(0), None)
    assert len(cells) == 100
    for r, c in cells:
        x, y = fm.centre(r, c)
        assert np.hypot(clicks[:, 0] - x, clicks[:, 1] - y).min() >= 40.0


def test_far_negatives_are_less_like_the_clicks_than_random_ones():
    img, centres, _ = field()
    fm = extract(FakeBackbone(), img, 0)
    clicks = centres[:5]
    cells = [fm.cell_of(*c) for c in clicks]
    proto = fm.feats[tuple(zip(*cells))].astype(np.float32).mean(axis=0)
    rnd = negatives(fm, cells, clicks, 20.0, 60, "random", np.random.default_rng(0), proto)
    far = negatives(fm, cells, clicks, 20.0, 60, "far", np.random.default_rng(0), proto)
    exg = lambda cs: np.mean([fm.feats[r, c, 3] for r, c in cs])
    assert exg(far) < exg(rnd)


def test_spread_adds_neighbouring_cells_around_each_click():
    img, centres, _ = field()
    fm = extract(FakeBackbone(), img, 0)
    one = positive_cells(fm, centres[:2], 0.0)
    many = positive_cells(fm, centres[:2], 12.0)
    assert [len(g) for g in one] == [1, 1]
    assert all(len(g) > 1 for g in many)
    assert all(g[0] == o[0] for g, o in zip(many, one))


def test_no_clicks_is_an_error():
    img, _, _ = field()
    fm = extract(FakeBackbone(), img, 0)
    with pytest.raises(ValueError):
        train(fm, np.zeros((0, 2)), 0.01, "random", 50, 10.0, 0.0, 0)


def test_the_classifier_is_fitted_on_one_picture_and_works_on_another():
    a, ca, _ = field(seed=1)
    b, cb, _ = field(seed=2)
    fa, fb = extract(FakeBackbone(), a, 0), extract(FakeBackbone(), b, 0)
    model = train(fa, ca[::9][:5], 0.01, "random", 300, 30.0, 0.0, 0)
    z = model.scores(fb)
    plants = np.array([z[fb.cell_of(x, y)] for x, y in cb])
    assert (plants > 0).mean() > 0.9
