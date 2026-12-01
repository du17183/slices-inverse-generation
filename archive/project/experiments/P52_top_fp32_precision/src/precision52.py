"""Use P50 window and no target cast except the one under test."""
import numpy as np
import torch

def first_distance(labels, vocab, window):
    labels = np.asarray(labels)
    nearest = np.full(vocab, len(labels) + window, dtype=np.int32)
    output = np.full((len(labels), vocab), -1, dtype=np.int32)
    for pos in range(len(labels) - 1, -1, -1):
        token = labels[pos]
        if 0 <= token < vocab:
            nearest[token] = pos
        distance = nearest - pos
        within = distance < window
        output[pos, within] = distance[within]
    return output

def scores(distances, window, dtype):
    return np.where(distances >= 0, window - distances, -np.inf).astype(dtype)

def pad_targets(targets, width):
    first = targets[0]
    output = np.full((len(targets), width, first.shape[-1]), -np.inf, dtype=first.dtype)
    for index, rows in enumerate(targets):
        output[index, :len(rows)] = rows
    return torch.from_numpy(output)
