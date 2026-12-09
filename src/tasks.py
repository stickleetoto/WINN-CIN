"""Independent task oracles and whole-instance scoring for Deep Thinking."""
from collections import deque
import hashlib
import numpy as np

def prefix_target(centered):
    x = np.asarray(centered)
    if not np.isin(x, [-0.5, 0.5]).all():
        raise ValueError("Expected a sequence of centered bits")
    return np.cumsum(x > 0, axis=-1) % 2

def maze_target(image):
    rgb = np.asarray(image)
    pixels = rgb[:, 1:-1:2, 1:-1:2]
    def expand(grid):
        padding = [(0, 0)] * (grid.ndim - 2) + [(1, 1), (1, 1)]
        return np.pad(grid.repeat(2, -2).repeat(2, -1), padding)
    if rgb.shape[0] != 3 or not np.array_equal(rgb, expand(pixels)):
        raise ValueError("Invalid 2x2 maze raster")
    start, = np.argwhere((pixels[1] == 1) & (pixels.sum(0) == 1))
    end, = np.argwhere((pixels[0] == 1) & (pixels.sum(0) == 1))
    source, target = tuple(start), tuple(end)
    free = pixels.max(0) > 0
    parents = {source: None}
    queue = deque([source])
    while queue and target not in parents:
        i, j = queue.popleft()
        for y, x in ((i-1,j), (i+1,j), (i,j-1), (i,j+1)):
            if 0 <= y < free.shape[0] and 0 <= x < free.shape[1] and free[y,x] and (y,x) not in parents:
                parents[y,x] = (i,j)
                queue.append((y,x))
    if target not in parents:
        raise ValueError("Disconnected maze endpoints")
    path = np.zeros_like(free)
    cell = target
    while cell is not None:
        path[cell] = True
        cell = parents[cell]
    return expand(path)

def exact_rows(predicted, target):
    predicted, target = np.asarray(predicted), np.asarray(target)
    if predicted.shape != target.shape or predicted.ndim < 2:
        raise ValueError("Expected equal batched shapes")
    return (predicted == target).reshape(len(target), -1).all(axis=1)

def assert_disjoint(splits):
    seen = set()
    for group in splits:
        keys = {(sample.shape, hashlib.sha256(np.ascontiguousarray(sample, dtype=np.float32)).digest()) for sample in group}
        if keys & seen:
            raise ValueError("Input appears in multiple splits")
        seen.update(keys)
