"""Independently check saved designs using exact log-series coefficients."""

from fractions import Fraction
from itertools import permutations, product
import json
from math import factorial, prod
from pathlib import Path
import sys


def log_series(magnitude, order):
    degrees = [d for d in product(range(order + 1), repeat=3) if 0 < sum(d) <= order]
    average = dict.fromkeys(degrees, Fraction(0))
    for values in permutations((-1, 0, 1)):
        features = [(1, 0, values[0] * magnitude), (0, 1, values[1] * magnitude),
                    (-1, -1, values[2] * magnitude)]
        raw = [Fraction(2) ** x[2] for x in features]
        h = {d: sum(w * prod(val**k for val, k in zip(x, d, strict=True))
                    for x, w in zip(features, raw, strict=True)) /
                (sum(raw) * prod(map(factorial, d))) for d in degrees}
        term = h
        for power in range(1, order + 1):
            for d, value in term.items():
                average[d] += (-1)**(power + 1) * value / (6 * power)
            next_term = {}
            for a, b in product(term, h):
                if sum(a) + sum(b) <= order:
                    k = tuple(x + y for x, y in zip(a, b, strict=True))
                    next_term[k] = next_term.get(k, Fraction(0)) + term[a] * h[b]
            term = next_term
    return average


def check(record):
    order = record["derivative_order"]
    magnitudes = record["magnitudes"]
    label = tuple(map(Fraction, record["labelled_frequency_by_magnitude"]))
    auxiliary = [tuple(map(Fraction, f)) for f in record["auxiliary_frequencies_in_state_order"]]
    cumulative = [log_series(x, order) for x in magnitudes]
    for d in cumulative[0]:
        if sum(d) >= 2:
            answers = {sum(f * terms[d] for f, terms in zip(sample, cumulative, strict=True))
                       for sample in auxiliary}
            assert len(answers) == 1, d
    ratios = record["human_choice_frequency_by_signed_slope"]
    human_mean = Fraction(ratios["1"]) - Fraction(ratios["-1"])
    label_slopes = sum(f * x for f, x in zip(label, magnitudes, strict=True))
    label_oracle = sum(f * c[(0, 0, 1)] for f, c in zip(label, cumulative, strict=True))
    costs = []
    for sample in auxiliary:
        slope_max = (label_slopes + sum(f * x for f, x in zip(sample, magnitudes, strict=True))) / 2
        oracle = sum(f * c[(0, 0, 1)] for f, c in zip(sample, cumulative, strict=True))
        corrected = label_slopes * human_mean + (oracle - label_oracle) / 2
        assert 0 < corrected
        costs.append(slope_max - corrected)
    assert list(map(str, costs)) == record["positive_slope_recession_cost"]
    assert costs[0] > costs[1] == 0 > costs[2]
    x = magnitudes[0]
    # Alt 1 versus 2 in two different permutations, then alt 1 versus 3.
    first = (1, -1, -x)
    second = (1, -1, x)
    third = (2, 1, -2 * x)
    determinant = (first[0] * (second[1] * third[2] - second[2] * third[1])
                   - first[1] * (second[0] * third[2] - second[2] * third[0])
                   + first[2] * (second[0] * third[1] - second[1] * third[0]))
    assert determinant == -6 * x and determinant != 0
    return order


if __name__ == "__main__":
    records = json.loads(Path(sys.argv[1]).read_text())
    print("Independently checked exact derivatives and support costs at orders",
          ", ".join(str(check(record)) for record in records))
