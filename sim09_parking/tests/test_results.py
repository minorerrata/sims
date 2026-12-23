"""The committed results carry the numbers used in the video, and the picture run follows the rules."""
import json
import pathlib

import numpy as np

from sim09_parking import model as M
from sim09_parking import tokens as T

HERE = pathlib.Path(__file__).resolve().parent.parent
R = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
P = json.loads((HERE / "picture_run.json").read_text(encoding="utf-8"))


def test_run_counts_and_seed():
    assert R["seed"] == 10000
    for name, c in R["cells"].items():
        assert c["runs"] == (5000 if name.startswith("rho160") else 10000), name


def test_numbers_used_in_the_video():
    for what, got, want in T.saved(R, P):
        assert got == want, what


def test_picture_run_row_follows_the_rules():
    occ = np.zeros((1, 250), bool)
    occ[0, np.array(P["occupied"]) - 1] = True
    assert occ.sum() == 80
    assert M.first_gap(occ)[0][0] == P["first_gap"] and M.door_first(occ)[0] == P["door_first"]
    assert [int(k) + 1 for k in np.flatnonzero(~occ[0, :P["first_gap"] - 1])] == P["closer_empty_spaces"]
