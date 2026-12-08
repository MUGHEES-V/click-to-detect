import csv
import json

import cv2
import numpy as np
import pytest

from clickdetect import backbones, cli
from clickdetect.export import find_world_file, overlay, read_world_file, to_map, write_csv, write_geojson
from clickdetect.run import params_for, read_clicks

from synthetic import FakeBackbone, field

NORTH_UP = (0.0025, 0.0, 0.0, -0.0025, 500000.0, 3480000.0)


def test_world_file_and_map_coordinates(tmp_path):
    f = tmp_path / "field.pgw"
    f.write_text("0.0025\n0.0\n0.0\n-0.0025\n500000.0\n3480000.0\n")
    assert read_world_file(f) == NORTH_UP
    (tmp_path / "field.png").write_bytes(b"")
    assert find_world_file(tmp_path / "field.png") == f
    m = to_map(np.array([[400.0, 0.0], [0.0, 400.0]]), NORTH_UP)
    assert m[0] == pytest.approx([500001.0, 3480000.0]) and m[1] == pytest.approx([500000.0, 3479999.0])
    bad = tmp_path / "bad.pgw"
    bad.write_text("1\n2\n3\n")
    with pytest.raises(ValueError):
        read_world_file(bad)


def test_csv_and_geojson(tmp_path):
    pts, sc = np.array([[10.5, 20.25], [300.0, 40.0]]), np.array([3.2, 1.1])
    write_csv(tmp_path / "p.csv", pts, sc, NORTH_UP)
    rows = list(csv.DictReader(open(tmp_path / "p.csv", encoding="utf-8")))
    assert [r["id"] for r in rows] == ["1", "2"] and rows[0]["score"] == "3.200"
    assert float(rows[1]["map_x"]) == pytest.approx(500000.75)
    write_csv(tmp_path / "q.csv", pts, sc)
    assert "map_x" not in open(tmp_path / "q.csv", encoding="utf-8").readline()
    write_geojson(tmp_path / "q.geojson", pts, sc)
    g = json.loads((tmp_path / "q.geojson").read_text())
    assert g["coordinates"] == "pixel, y up" and g["features"][0]["geometry"]["coordinates"] == [10.5, -20.25]
    write_geojson(tmp_path / "m.geojson", pts, sc, NORTH_UP, "EPSG:32643")
    g = json.loads((tmp_path / "m.geojson").read_text())
    assert g["coordinates"] == "map" and g["crs"]["properties"]["name"] == "EPSG:32643"


def test_overlay_draws_dots_clicks_and_boxes():
    img = np.zeros((100, 100, 3), np.uint8)
    out = overlay(img, np.array([[50.0, 50.0]]), np.array([[20.0, 20.0]]), np.array([[60, 60, 10, 10]]))
    assert out[50, 50].tolist() == [0, 0, 255] and out[60, 60].tolist() == [255, 255, 255]
    assert out[20, 20 + 6:20 + 7].any()
    assert not img.any()


def test_clicks_file_with_or_without_header(tmp_path):
    (tmp_path / "a.csv").write_text("x,y\n10,20\n30.5,40\n")
    (tmp_path / "b.csv").write_text("10 ,20\n30.5,40,extra\n")
    for name in "ab":
        assert read_clicks(tmp_path / f"{name}.csv").tolist() == [[10.0, 20.0], [30.5, 40.0]]
    (tmp_path / "c.csv").write_text("x,y\n")
    with pytest.raises(ValueError):
        read_clicks(tmp_path / "c.csv")


def test_without_a_settings_file_the_defaults_are_used(tmp_path):
    assert params_for("dino", tmp_path / "missing.json").engine == "dino"
    assert params_for("shuffle", tmp_path / "missing.json").engine == "shuffle-s2"


def test_the_command_writes_a_csv_a_geojson_and_an_overlay(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(backbones, "build", lambda key, threads=8: FakeBackbone())
    img, centres, _ = field(seed=7)
    cv2.imencode(".png", img)[1].tofile(str(tmp_path / "field.png"))
    cv2.imencode(".png", field(seed=8)[0])[1].tofile(str(tmp_path / "other.png"))
    (tmp_path / "clicks.csv").write_text("x,y\n" + "\n".join(f"{x},{y}" for x, y in centres[::9][:6]) + "\n")
    out = tmp_path / "out"
    code = cli.main(["find", str(tmp_path / "field.png"), str(tmp_path / "other.png"), "--clicks", str(tmp_path / "clicks.csv"),
                     "--out", str(out), "--engine", "shuffle", "--step", "0.4", "--settings", str(tmp_path / "none.json")])
    assert code == 0
    for stem in ("field", "other"):
        assert (out / f"{stem}.csv").exists() and (out / f"{stem}.geojson").exists() and (out / f"{stem}_overlay.jpg").exists()
    n = len(list(csv.DictReader(open(out / "field.csv", encoding="utf-8"))))
    assert 0.8 * len(centres) < n < 1.2 * len(centres)
    assert "plant size" in capsys.readouterr().out
