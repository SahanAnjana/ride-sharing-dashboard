"""Module 1B: game trees and subgame-perfect equilibrium by generalized backward induction."""
from dataclasses import dataclass, field
from itertools import product

import numpy as np

from src.solvers.normal_form import support_enumeration


@dataclass
class Node:
    name: str
    player: str = None
    infoset: str = None
    children: dict = field(default_factory=dict)   # action -> Node
    payoffs: np.ndarray = None                     # set on terminal nodes only

    def __post_init__(self):
        self.infoset = self.infoset or self.name

    def add(self, action, child):
        self.children[action] = child
        return child


def walk(node, depth=0):
    yield node, depth
    for child in node.children.values():
        yield from walk(child, depth + 1)


def terminals(root):
    return [node for node, _ in walk(root) if not node.children]


def information_sets(root):
    groups = {}
    for node, _ in walk(root):
        if node.children:
            groups.setdefault(node.infoset, []).append(node)
    return groups


def subgame_roots(root):
    """Nodes that start a subgame, deepest first.

    A root is alone in its information set, and no information set below it
    has a member outside its subtree.
    """
    groups = information_sets(root)
    roots = []
    for node, depth in walk(root):
        if not node.children or len(groups[node.infoset]) > 1:
            continue
        below = {id(n) for n, _ in walk(node)}
        decisions = [n for n, _ in walk(node) if n.children]
        if all(id(member) in below for n in decisions for member in groups[n.infoset]):
            roots.append((depth, node))
    return [node for _, node in sorted(roots, key=lambda item: -item[0])]


def expected_payoffs(node, strategy, folded):
    if id(node) in folded:
        return folded[id(node)]
    if not node.children:
        return node.payoffs
    mix = strategy[node.infoset]
    return sum(mix[a] * expected_payoffs(child, strategy, folded) for a, child in node.children.items() if mix[a] > 0)


def _open_infosets(root, folded):
    """Unsolved information sets of the subgame at root: infoset -> (player, actions)."""
    found = {}
    stack = [root]
    while stack:
        node = stack.pop()
        if not node.children or (id(node) in folded and node is not root):
            continue
        found.setdefault(node.infoset, (node.player, list(node.children)))
        stack.extend(node.children.values())
    return found


def _subgame_equilibria(root, players, folded):
    """Nash equilibria of one subgame as (behavioural strategy, payoff vector)."""
    open_sets = _open_infosets(root, folded)
    active = [p for p in players if any(owner == p for owner, _ in open_sets.values())]
    if len(active) > 2:
        raise ValueError(f"subgame at {root.name} has more than two active players")

    own = {p: [h for h, (owner, _) in open_sets.items() if owner == p] for p in active}
    plans = {p: list(product(*[open_sets[h][1] for h in own[p]])) for p in active}

    def pure_strategy(choice):
        strategy = {}
        for p, plan in zip(active, choice):
            for h, action in zip(own[p], plan):
                strategy[h] = {a: float(a == action) for a in open_sets[h][1]}
        return strategy

    profiles = list(product(*[plans[p] for p in active]))
    values = np.array([expected_payoffs(root, pure_strategy(c), folded) for c in profiles])
    values = values.reshape([len(plans[p]) for p in active] + [len(players)])

    if len(active) == 1:
        own_payoff = values[:, players.index(active[0])]
        best = np.flatnonzero(own_payoff >= own_payoff.max() - 1e-9)
        return [(pure_strategy((plans[active[0]][k],)), values[k]) for k in best]

    first, second = active
    R, C = values[:, :, players.index(first)], values[:, :, players.index(second)]
    equilibria = []
    for p, q, _, _ in support_enumeration(R, C):
        strategy = {}
        for player, mix in ((first, p), (second, q)):
            for position, h in enumerate(own[player]):
                actions = open_sets[h][1]
                strategy[h] = {
                    a: float(sum(w for w, plan in zip(mix, plans[player]) if plan[position] == a)) for a in actions
                }
        equilibria.append((strategy, np.einsum("i,j,ijk->k", p, q, values)))
    return equilibria


def solve_spne(root, players):
    """Every subgame-perfect equilibrium as (strategy, payoff vector).

    Subgames are solved deepest first and folded into their roots. When a
    subgame has several equilibria each one is folded up separately.
    """
    solutions = [({}, {})]
    for subroot in subgame_roots(root):
        extended = []
        for strategy, folded in solutions:
            for local, value in _subgame_equilibria(subroot, players, folded):
                extended.append(({**strategy, **local}, {**folded, id(subroot): value}))
        solutions = extended
    return [(strategy, folded[id(root)]) for strategy, folded in solutions]
