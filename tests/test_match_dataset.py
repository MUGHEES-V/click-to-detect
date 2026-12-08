import numpy as np

from clickdetect.dataset import CROPS, Session, plain, read_image, split_of
from clickdetect.match import Score, candidates, greedy_matching, maximum_matching, score


def test_a_point_on_the_edge_is_inside():
    boxes = np.array([[10, 10, 20, 20]], float)
    assert candidates(np.array([[10, 10], [30, 30], [31, 30]], float), boxes) == [[0], [0], []]


def test_maximum_matching_beats_taking_the_first_free_box():
    boxes = np.array([[0, 0, 10, 10], [8, 0, 10, 10]], float)      # overlap between x = 8 and x = 10
    points = np.array([[9.0, 5.0], [2.0, 5.0]])                     # the first point fits both boxes, the second only the first
    assert score(points, boxes).tp == 2
    assert score(points, boxes, greedy=True).tp == 1


def test_a_box_is_claimed_once():
    boxes = np.array([[0, 0, 10, 10]], float)
    s = score(np.array([[1.0, 1.0], [2.0, 2.0], [50.0, 50.0]]), boxes)
    assert (s.tp, s.fp, s.fn) == (1, 2, 0)
    assert s.f1 == 2 / (2 + 2 + 0)
    assert s.count_error == 2.0


def test_matching_finds_the_augmenting_path():
    assert maximum_matching([[0, 1], [0]], 2) == [1, 0]
    assert greedy_matching([[0, 1], [0]], 2) == [0, -1]


def test_score_adds_up():
    assert (Score(1, 2, 3) + Score(4, 5, 6)) == Score(5, 7, 9)
    assert Score().f1 == 0.0 and Score().count_error == 0.0


def fake_sessions():
    names = {"maize": ["1_a_2019_1", "1_a_2019_2", "2_b_2018_1", "3_c_2017_1", "3_d_2017_1"],
             "sugarbeet": ["1_x_2018_1", "2_y_2017_1"], "sunflower": ["1_é_2019_1", "2_f_2019_1", "3_g_2019_1"]}
    from pathlib import Path
    return [Session(c, n, Path(n), Path(n + ".json")) for c, ns in names.items() for n in ns]


def test_the_split_is_by_site_and_alternates_in_alphabetical_order():
    sessions = fake_sessions()
    split = split_of(sessions)
    assert split["maize/1_a_2019_1"] == split["maize/1_a_2019_2"] == "tune"
    assert split["maize/2_b_2018_1"] == "held-out"
    assert split["maize/3_c_2017_1"] == "tune" and split["maize/3_d_2017_1"] == "held-out"
    assert split["sugarbeet/1_x_2018_1"] == "tune" and split["sugarbeet/2_y_2017_1"] == "held-out"
    assert split["sunflower/1_e_2019_1"] == "tune"       # accents do not change the order
    assert set(CROPS) == {"maize", "sugarbeet", "sunflower"}


def test_plain_drops_accents():
    assert plain("rivière") == "riviere"


def test_a_picture_in_an_accented_folder_can_be_read(tmp_path):
    import cv2
    folder = tmp_path / "rivière"
    folder.mkdir()
    ok, data = cv2.imencode(".png", np.full((5, 7, 3), 200, np.uint8))
    data.tofile(str(folder / "a.png"))
    assert read_image(folder / "a.png").shape == (5, 7, 3)
