import numpy as np
import pytest

from clickdetect.features import (FeatureMap, cell_validity, extract, fill_padding, pad_mask, rung_for_step, rung_scale,
                                  tile_apply)

from synthetic import FakeBackbone, field


def test_rungs_are_a_ladder_of_quarter_octaves():
    assert rung_scale(0) == 1.0
    assert rung_scale(4) == pytest.approx(2.0)
    assert rung_scale(-4) == pytest.approx(0.5)
    assert rung_for_step(14, 14) == 0
    assert rung_for_step(28, 14) == -4          # cells twice as big: shrink the picture to a half
    assert rung_for_step(1, 14) == 4            # never above the top rung
    assert rung_for_step(10000, 14) == -14      # nor below the bottom one


def test_a_step_between_two_rungs_goes_to_the_nearer():
    step = 14 / rung_scale(-3) * 1.02
    assert rung_for_step(step, 14) == -3


def test_padding_is_found_and_filled_with_the_rest():
    img, _, _ = field(padding=20)
    pad = pad_mask(img)
    assert pad[:20].all() and pad[:, :20].all() and not pad[100:200, 100:200].any()
    filled = fill_padding(img, pad)
    assert not pad_mask(filled).any()
    assert np.abs(filled[:20].astype(int) - img[~pad].mean(axis=0)).max() <= 1


def test_cells_that_are_mostly_padding_are_not_valid():
    pad = np.zeros((80, 160), bool)
    pad[:, :40] = True
    valid = cell_validity(pad, 10, 20)
    assert not valid[:, :5].any() and valid[:, 5:].all()


def test_tiles_give_the_same_map_as_the_whole_picture():
    img, _, _ = field(width=520, height=304)
    fake = FakeBackbone()
    whole = fake(img)
    tiled = tile_apply(fake, img, 8, 64, 16)
    assert tiled.shape == whole.shape
    assert np.allclose(tiled, whole)
    assert fake.calls > 2


def test_small_pictures_go_through_whole():
    fake = FakeBackbone()
    img, _, _ = field(width=96, height=64)
    extract(fake, img, 0)
    assert fake.calls == 1


def test_extract_places_cells_over_the_picture():
    img, centres, _ = field(padding=24)
    fm = extract(FakeBackbone(), img, 0)
    assert fm.width == img.shape[1] and fm.height == img.shape[0]
    assert fm.feats.shape[:2] == (img.shape[0] // 8, img.shape[1] // 8)
    assert fm.cell == pytest.approx(8, rel=0.02)
    assert not fm.valid[0].any() and fm.valid[fm.shape[0] // 2, fm.shape[1] // 2]
    x, y = centres[10]
    r, c = fm.cell_of(x, y)
    cx, cy = fm.centre(r, c)
    assert abs(cx - x) <= fm.cell_w and abs(cy - y) <= fm.cell_h


def test_a_coarser_rung_gives_bigger_cells():
    img, _, _ = field()
    fine, coarse = extract(FakeBackbone(), img, 0), extract(FakeBackbone(), img, -4)
    assert coarse.cell == pytest.approx(2 * fine.cell, rel=0.05)


def test_large_pictures_are_tiled_when_over_the_cell_limit():
    img, _, _ = field(width=520, height=304)
    small_limit = FakeBackbone(max_cells=100)
    a = extract(small_limit, img, 0)
    b = extract(FakeBackbone(), img, 0)
    assert small_limit.calls > 1
    assert np.allclose(a.feats.astype(np.float32), b.feats.astype(np.float32), atol=1e-2)
