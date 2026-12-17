"""Train/test splits that keep near-duplicate lines on the same side.

The decree repeats near-identical clauses; a random split puts copies in both
train and test and inflates the test score.
"""
import numpy as np


def _near(a, b, threshold):
    inter = len(a & b)
    if inter / len(a | b) >= threshold:
        return True
    # a statement embedded in a longer one (build_datasets labels both)
    small = min(len(a), len(b))
    return small >= 5 and inter / small >= 0.9


def duplicate_groups(token_lists, threshold=0.8):
    """Cluster rows that are near-copies (word-set Jaccard >= threshold) or where
    one is (almost) contained in the other. Returns a group id per row."""
    sets = [set(w.lower() for w in tokens) for tokens in token_lists]
    parent = list(range(len(sets)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            if _near(sets[i], sets[j], threshold):
                parent[find(i)] = find(j)
    return [find(i) for i in range(len(sets))]


def _shuffled_groups(token_lists, seed):
    members = {}
    for i, g in enumerate(duplicate_groups(token_lists)):
        members.setdefault(g, []).append(i)
    order = list(members.values())
    np.random.RandomState(seed).shuffle(order)
    return order


def group_kfold(token_lists, k, seed):
    """Yields (train_idx, test_idx) k times; a duplicate group never spans both."""
    order = _shuffled_groups(token_lists, seed)
    order.sort(key=len, reverse=True)  # stable: big groups first, then random
    folds = [[] for _ in range(k)]
    for grp in order:
        min(folds, key=len).extend(grp)
    for i in range(k):
        yield [x for j in range(k) if j != i for x in folds[j]], folds[i]


def group_train_test_split(token_lists, test_size, seed):
    """Returns (train_idx, test_idx) with about test_size of the rows in test."""
    target = round(len(token_lists) * test_size)
    train, test = [], []
    for grp in _shuffled_groups(token_lists, seed):
        (test if len(test) < target else train).extend(grp)
    return sorted(train), sorted(test)
