"""Scoring: match detected points to hand-drawn boxes, one to one.

A detection is right when its point lies inside a labelled box that no other detection has claimed.
Boxes of neighbouring plants overlap, so a point can lie inside two. Taking the first free box in
order can then leave a later point without a box it could have had. A maximum matching cannot.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def candidates(points: np.ndarray, boxes: np.ndarray) -> list[list[int]]:
    """For each point, the indices of the boxes (x, y, width, height) that contain it, edges included."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    out = []
    for x, y in points:
        inside = (x >= boxes[:, 0]) & (x <= boxes[:, 0] + boxes[:, 2]) & (y >= boxes[:, 1]) & (y <= boxes[:, 1] + boxes[:, 3])
        out.append(np.flatnonzero(inside).tolist())
    return out


def maximum_matching(adjacency: list[list[int]], n_right: int) -> list[int]:
    """Maximum bipartite matching by augmenting paths. Returns, for each left node, its right node or -1."""
    match_left = [-1] * len(adjacency)
    match_right = [-1] * n_right
    for start in range(len(adjacency)):
        # Depth-first search for an augmenting path, written as a loop so a long row of plants cannot overflow the stack.
        seen = [False] * n_right
        parent = {}                      # right node -> the left node that reached it
        stack = [start]
        end = -1
        while stack and end < 0:
            u = stack.pop()
            for v in adjacency[u]:
                if seen[v]:
                    continue
                seen[v] = True
                parent[v] = u
                if match_right[v] < 0:
                    end = v
                    break
                stack.append(match_right[v])
        while end >= 0:                  # flip the path back to the start
            u = parent[end]
            previous = match_left[u]
            match_left[u] = end
            match_right[end] = u
            end = previous
    return match_left


def greedy_matching(adjacency: list[list[int]], n_right: int) -> list[int]:
    """First free box in order. Kept only to show how much it loses against the maximum matching."""
    taken = [False] * n_right
    out = []
    for options in adjacency:
        pick = next((v for v in options if not taken[v]), -1)
        if pick >= 0:
            taken[pick] = True
        out.append(pick)
    return out


@dataclass
class Score:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def __add__(self, other: "Score") -> "Score":
        return Score(self.tp + other.tp, self.fp + other.fp, self.fn + other.fn)

    @property
    def detected(self) -> int:
        return self.tp + self.fp

    @property
    def labelled(self) -> int:
        return self.tp + self.fn

    @property
    def precision(self) -> float:
        return self.tp / self.detected if self.detected else 0.0

    @property
    def recall(self) -> float:
        return self.tp / self.labelled if self.labelled else 0.0

    @property
    def f1(self) -> float:
        d = 2 * self.tp + self.fp + self.fn
        return 2 * self.tp / d if d else 0.0

    @property
    def count_error(self) -> float:
        """(detected - labelled) / labelled. Positive means too many."""
        return (self.detected - self.labelled) / self.labelled if self.labelled else 0.0


def score(points: np.ndarray, boxes: np.ndarray, greedy: bool = False) -> Score:
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    adjacency = candidates(points, boxes)
    matched = (greedy_matching if greedy else maximum_matching)(adjacency, len(boxes))
    tp = sum(1 for m in matched if m >= 0)
    return Score(tp=tp, fp=len(matched) - tp, fn=len(boxes) - tp)
