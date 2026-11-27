"""Exact multinomial examples with matched local derivatives and different optima."""

import argparse
from fractions import Fraction
from itertools import permutations, product
import json
from math import comb, lcm, prod
from pathlib import Path


def indices(order):
    return [
        (a, b, degree - a - b)
        for degree in range(order + 1)
        for a in range(degree + 1)
        for b in range(degree - a + 1)
    ]


def derivatives(features, probabilities, order):
    """Differentiate M = exp(log M) at zero, where M is a three-point MGF."""
    keys = indices(order)
    moments = {
        alpha: sum(p * prod(x**a for x, a in zip(feature, alpha, strict=True))
                   for feature, p in zip(features, probabilities, strict=True))
        for alpha in keys
    }
    result = {}
    for alpha in keys[1:]:
        axis = next(j for j, a in enumerate(alpha) if a)
        gamma = tuple(a - int(j == axis) for j, a in enumerate(alpha))
        correction = 0
        for nu in product(*(range(a + 1) for a in gamma)):
            if any(nu):
                remainder = tuple(a - n for a, n in zip(alpha, nu, strict=True))
                multiplicity = prod(comb(a, n) for a, n in zip(gamma, nu, strict=True))
                correction += multiplicity * moments[nu] * result[remainder]
        result[alpha] = moments[alpha] - correction
    return result


def menu_features_and_probabilities(magnitude):
    slots = ((1, 0), (0, 1), (-1, -1))
    for layout in permutations((-magnitude, 0, magnitude)):
        features = [(*offset, slope) for offset, slope in zip(slots, layout, strict=True)]
        weights = [Fraction(2) ** slope for slope in layout]
        yield features, [w / sum(weights) for w in weights]


def menu_derivatives(magnitude, order):
    total = dict.fromkeys(indices(order)[1:], Fraction(0))
    for features, probabilities in menu_features_and_probabilities(magnitude):
        for alpha, value in derivatives(features, probabilities, order).items():
            total[alpha] += value / 6
    return total


def exact_direction(constraints, recession):
    pivots = {}
    for coefficients in constraints:
        row = list(coefficients)
        for pivot, basis in sorted(pivots.items()):
            if factor := row[pivot]:
                row = [a - factor * b for a, b in zip(row, basis, strict=True)]
        if any(row):
            pivot = next(i for i, value in enumerate(row) if value)
            pivots[pivot] = [value / row[pivot] for value in row]
    for free in sorted(set(range(len(recession))) - pivots.keys()):
        vector = [Fraction(0)] * len(recession)
        vector[free] = Fraction(1)
        for pivot, row in sorted(pivots.items(), reverse=True):
            vector[pivot] = -sum(value * x for value, x in zip(row, vector, strict=True))
        effect = dot(recession, vector)
        if effect:
            assert all(dot(row, vector) == 0 for row in constraints)
            return [x / effect for x in vector]
    return None


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def literal_moment(magnitudes, frequencies, probability):
    totals = [Fraction(0)] * 3
    for u, mass in zip(magnitudes, frequencies, strict=True):
        for features, oracle in menu_features_and_probabilities(u):
            weights = oracle if probability is None else [probability[feature[2] // u] for feature in features]
            assert sum(weights) == 1 and min(weights) >= 0
            for coordinate in range(3):
                totals[coordinate] += mass * dot(weights, (x[coordinate] for x in features)) / 6
    return totals


def symmetric_probs(target, magnitude):
    deficit = (1 - target / magnitude) / 3
    assert 0 <= deficit < Fraction(1, 2)
    return {-1: deficit, 0: deficit, 1: 1 - 2 * deficit}


def build(order, derivatives_by_magnitude):
    alphas = [alpha for alpha in indices(order) if sum(alpha) >= 2]
    for count in range(3, len(derivatives_by_magnitude) + 1):
        magnitudes = list(range(1, count + 1))
        mean_slope = [
            derivatives_by_magnitude[u][(0, 0, 1)] for u in magnitudes
        ]
        gaps = [u - mean for u, mean in zip(magnitudes, mean_slope, strict=True)]
        constraints = [[Fraction(1)] * count]
        constraints.extend([derivatives_by_magnitude[u][alpha] for u in magnitudes] for alpha in alphas)
        direction = exact_direction(constraints, gaps)
        if direction is not None:
            break
    else:
        raise ValueError(f"No support found for order {order}")

    nominal = [Fraction(1, count)] * count
    step = nominal[0] / (2 * max(map(abs, direction)))
    auxiliary = [[w + k * step * v for w, v in zip(nominal, direction, strict=True)] for k in (1, 0, -1)]
    labels = [w / 2 for w in nominal]
    largest_gap = gaps.index(max(gaps))
    labels[largest_gap] += Fraction(1, 2)
    label_mean_magnitude = dot(labels, magnitudes)
    gap_nominal = dot(nominal, gaps)
    label_gap = dot(labels, gaps)
    label_target = label_mean_magnitude - (label_gap - gap_nominal) / 2
    human = symmetric_probs(label_target, label_mean_magnitude)
    assert min(human.values()) > 0
    observed = literal_moment(magnitudes, labels, human)
    prediction_label = literal_moment(magnitudes, labels, None)
    assert observed == [0, 0, label_target]

    # Ask for literal replicated menus and choices rather than merely algebraic masses.
    labelled_menus = lcm(*[(f * p / 6).denominator for f in labels for p in human.values()])
    auxiliary_menus = lcm(*[(f / 6).denominator for sample in auxiliary for f in sample])
    assert all(int(labelled_menus * f * p / 6) >= 1 for f in labels for p in human.values())
    assert all(int(auxiliary_menus * f / 6) >= 1 for sample in auxiliary for f in sample)
    states = []
    costs = []
    slope_derivatives = []
    for sample in auxiliary:
        assert sum(sample) == 1 and min(sample) > 0
        assert all(dot(row, nominal) == dot(row, sample) for row in constraints)
        prediction_aux = literal_moment(magnitudes, sample, None)
        target = [b + (u - l) / 2 for b, u, l in zip(observed, prediction_aux, prediction_label, strict=True)]
        upper = (label_mean_magnitude + dot(sample, magnitudes)) / 2
        assert target[:2] == [0, 0] and 0 < target[2]
        cost = upper - target[2]
        assert cost == (dot(sample, gaps) - gap_nominal) / 2
        costs.append(str(cost))
        slope_derivatives.append(str(prediction_label[2] - observed[2]))
        if cost >= 0:
            # Construct literal probability masses on every offered alternative.
            representation = symmetric_probs(target[2], upper)
            left = literal_moment(magnitudes, labels, representation)
            right = literal_moment(magnitudes, sample, representation)
            assert [(l + u) / 2 for l, u in zip(left, right, strict=True)] == target
            assert (min(representation.values()) > 0) == (cost > 0)
        states.append("unique finite" if cost > 0 else "finite infimum unattained" if cost == 0 else "unbounded below")

    assert states == ["unique finite", "finite infimum unattained", "unbounded below"]
    return {
        "derivative_order": order,
        "magnitudes": magnitudes,
        "menu_count": 6 * count,
        "labelled_frequency_by_magnitude": list(map(str, labels)),
        "human_choice_frequency_by_signed_slope": {k: str(v) for k, v in human.items()},
        "auxiliary_frequencies_in_state_order": [list(map(str, f)) for f in auxiliary],
        "labelled_rows_exact": str(labelled_menus),
        "auxiliary_rows_exact": str(auxiliary_menus),
        "matching_positive_order_partials": len(indices(order)) - 1,
        "states": states,
        "positive_slope_recession_cost": costs,
        "common_slope_score_at_truth": slope_derivatives[0],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-order", type=int, default=5, choices=range(1, 7))
    parser.add_argument("--out", required=True, type=Path)
    options = parser.parse_args()
    entries = {u: menu_derivatives(u, options.max_order) for u in range(1, 33)}
    fitted = [build(order, entries) for order in range(1, options.max_order + 1)]
    for record in fitted:
        print(record["derivative_order"], record["menu_count"], record["states"])
    with options.out.open("x") as output:
        json.dump(fitted, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
