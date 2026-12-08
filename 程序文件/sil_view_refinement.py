"""Bounded layered viewpoint selection; no map ownership or persistent cache."""
import math


def layered_selection(layers, edge_cost, terminal=None):
    """Return indices and cost for a fixed-order tour, including an optional tail anchor."""
    if not layers or any(not layer for layer in layers):
        raise ValueError('empty viewpoint layer')
    costs = [edge_cost(None, vp) for vp in layers[0]]
    parents = []
    for layer_index in range(1, len(layers)):
        previous = layers[layer_index - 1]
        table = [[costs[i] + edge_cost(a, b) for i, a in enumerate(previous)]
                 for b in layers[layer_index]]
        links = [min(range(len(row)), key=row.__getitem__) for row in table]
        costs = [row[i] for row, i in zip(table, links)]
        parents.append(links)
    final = [c + (edge_cost(vp, terminal) if terminal is not None else 0.0)
             for c, vp in zip(costs, layers[-1])]
    last = min(range(len(final)), key=final.__getitem__)
    if not math.isfinite(final[last]):
        raise ValueError('no connected viewpoint combination')
    order = [last]
    for links in reversed(parents):
        order.append(links[order[-1]])
    return list(reversed(order)), float(final[last])
