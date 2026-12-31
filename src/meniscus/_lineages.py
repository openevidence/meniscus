"""Which groups of droplets are one cell type, and which are only doublets of two others: told by what chance makes of counts."""
from __future__ import annotations

import functools
import math

import numpy as np
import torch
from scipy.stats import poisson

ALIKE = 0.025                    # nats: profiles that differ by no more than this, beyond chance, are of one cell type


@functools.lru_cache(maxsize=1)
def _table() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What one gene adds to 8 L times the Jensen-Shannon divergence of a profile, drawn with L molecules, from its true one: mean and variance, by the logarithm of the count mu that is expected.

    Both tend to those of chi-square with one degree of freedom (1 and 2) where counts are many. Where they are few they are
    those of a Poisson count, and vanish with mu: a gene of which hardly a molecule is expected says hardly anything.
    """
    at = np.linspace(math.log(1e-4), math.log(400.0), 600)
    mean, variance = np.empty(len(at)), np.empty(len(at))
    for i, mu in enumerate(np.exp(at)):
        a = np.arange(int(mu + 12.0 * math.sqrt(mu) + 25.0)) / mu
        w, half = poisson.pmf(np.arange(len(a)), mu), 0.5 * (a + 1.0)
        adds = 4.0 * mu * (np.where(a > 0, a * np.log(np.maximum(a, 1e-300) / half), 0.0) - np.log(half))
        mean[i] = w @ adds
        variance[i] = w @ (adds - mean[i]) ** 2
    return at, mean, variance


def _by_chance(mu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The same for expected counts ``mu`` [...]: mean and variance."""
    at, *tables = _table()
    place = ((torch.log(mu.clamp(min=1e-300)) - at[0]) / (at[1] - at[0])).clamp(0.0, len(at) - 1.0)
    left = place.long().clamp(max=len(at) - 2)
    part, few = place - left, (mu / math.exp(at[0])).clamp(max=1.0)          # proportional to mu below the table
    read = lambda v: torch.lerp(v[left], v[left + 1], part) * few
    mean, variance = (read(torch.as_tensor(v, device=mu.device)) for v in tables)
    return mean, variance


def _divergence(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Jensen-Shannon divergence of profiles, in nats, over the last dimension."""
    half = 0.5 * (p + q)
    return 0.5 * (torch.special.xlogy(p, p / half.clamp(min=1e-300)) + torch.special.xlogy(q, q / half.clamp(min=1e-300))).sum(-1)


def _limit(p: torch.Tensor, L: torch.Tensor, q: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
    """How far two profiles that are alike come apart by chance, at most: the mean and three standard deviations of their divergence.

    ``L``, ``M``: molecules behind them, for each gene or for all."""
    true = (L * p + M * q) / (L + M).clamp(min=1e-300)
    (m1, v1), (m2, v2) = _by_chance(L * true), _by_chance(M * true)
    L, M = (torch.as_tensor(n, dtype=p.dtype, device=p.device).expand_as(true).clamp(min=1e-100) for n in (L, M))          # whose square is not 0
    return ((m1 / L + m2 / M).sum(-1) + 3.0 * torch.sqrt((v1 / L ** 2 + v2 / M ** 2).sum(-1))) / 8.0


def _loosest(genes: int, each: torch.Tensor) -> torch.Tensor:
    """What ``_limit`` cannot exceed, given the sum ``each`` of 1 / molecules on both sides: tells most pairs apart without it."""
    _, mean, variance = _table()
    return (mean.max() * genes + 3.0 * math.sqrt(variance.max() * genes)) * each / 8.0


def merged_lineages(counts: torch.Tensor, squares: torch.Tensor) -> np.ndarray:
    """For every group of droplets its lineage: those that are most alike are joined first, until all differ by more than chance.

    ``counts`` [groups, genes]: their molecules, each with the weight w of its droplet; ``squares`` [groups]: with w^2, summed over
    genes.  Such a sum is as certain as counts^2 / squares molecules, which are more than the counts if weights are small.
    Groups without molecules go to the first lineage."""
    counts = counts[:, counts.sum(0) > 0].double()
    of = np.zeros(len(counts), dtype=np.int64)
    some = np.flatnonzero(((counts.sum(1) > 0.0) & (squares > 0.0)).cpu().numpy())
    if len(some) < 2:
        return of
    at = torch.as_tensor(some, device=counts.device)
    C, V = counts[at], squares.double()[at]
    M, genes = C.shape
    L = C.sum(1)
    sure = L * L / V
    members, alive = [[m] for m in some], np.ones(M, dtype=bool)
    apart = np.full((M, M), np.inf)                                            # divergence of the pairs that may still be alike
    certain = np.zeros((M, M), dtype=bool)                                     # ... and which of them are

    def compare(i: int, others: np.ndarray) -> None:
        for a in range(0, len(others), 64):
            j = others[a:a + 64]
            at = torch.as_tensor(j, device=C.device)
            d = _divergence(C[i] / L[i], C[at] / L[at, None])
            near = (d < _loosest(genes, 1.0 / sure[i] + 1.0 / sure[at]) + ALIKE).cpu().numpy()
            apart[i, j] = apart[j, i] = np.where(near, d.cpu().numpy(), np.inf)
            certain[i, j] = certain[j, i] = False

    for i in range(M - 1):
        compare(i, np.arange(i + 1, M))
    while True:
        i, j = sorted(divmod(int(np.argmin(apart)), M))
        if not np.isfinite(apart[i, j]):
            break
        if not certain[i, j]:
            certain[i, j] = certain[j, i] = True
            if apart[i, j] >= float(_limit(C[i] / L[i], sure[i], C[j] / L[j], sure[j])) + ALIKE:
                apart[i, j] = apart[j, i] = np.inf
                continue
        members[i] += members[j]
        C[i] += C[j]
        V[i] += V[j]
        L[i] = C[i].sum()
        sure[i] = L[i] * L[i] / V[i]
        alive[j] = False
        apart[j] = apart[:, j] = np.inf
        compare(i, np.flatnonzero(alive & (np.arange(M) != i)))
    for new, i in enumerate(np.flatnonzero(alive)):
        of[members[i]] = new
    return of


def no_bridges(counts: torch.Tensor, squares: torch.Tensor, droplets: torch.Tensor) -> np.ndarray:
    """Which lineages [M] stay: all but clusters of doublets, that no more than chance tells from a 50/50 mixture of two larger lineages.

    ``counts`` [M, genes] and ``squares`` [M]: as above; ``droplets`` [M]: how many there are, by their weight.  A doublet holds
    the RNA of both its cells: a cluster whose droplets hold less than those of either lineage is none, whatever its profile.
    And a rare cell type is in fewer doublets than droplets of its own, so that a lineage is larger if it has more droplets, not
    more molecules: those of its doublets hold, with a common type's, more than its own.
    """
    counts = counts[:, counts.sum(0) > 0].double()
    M, genes = counts.shape
    keep = np.ones(M, dtype=bool)
    if M < 3 or not genes:
        return keep
    total = counts.sum(1)
    L = total * total / squares.double().clamp(min=1e-300)
    keep[((total <= 0.0) | (squares <= 0.0)).cpu().numpy()] = False
    P = counts / total[:, None].clamp(min=1e-300)
    # Pooling genes never raises a divergence: pooled by the lineage that shows most of them, a few numbers rule out nearly every pair.
    pooled = torch.zeros((M, M), dtype=P.dtype, device=P.device).index_add_(1, P.argmax(0), P)
    size, deep = droplets.double().cpu().numpy(), (total / droplets.double().clamp(min=1e-300)).cpu().numpy()
    for c in np.argsort(size, kind="stable"):                                  # smallest first, so that larger ones stay for the others to be compared with
        larger = np.flatnonzero(keep & (size > size[c]) & (deep <= deep[c]))
        if not keep[c] or len(larger) < 2:
            continue
        i, j = (torch.as_tensor(larger[v], device=P.device) for v in np.triu_indices(len(larger), 1))
        near = _divergence(pooled[c], 0.5 * (pooled[i] + pooled[j])) < _loosest(genes, 1.0 / L[c] + 0.25 / L[i] + 0.25 / L[j]) + ALIKE
        i, j = i[near], j[near]
        for a in range(0, len(i), 64):
            p, q = P[i[a:a + 64]], P[j[a:a + 64]]
            both = 0.5 * (p + q)
            # as many molecules as would leave the mean of the two profiles as uncertain as it is, gene by gene
            behind = both / (0.25 * (p / L[i[a:a + 64], None] + q / L[j[a:a + 64], None])).clamp(min=1e-300)
            d = _divergence(P[c], both)
            if bool((d < _limit(P[c], L[c], both, behind) + ALIKE).any()):
                keep[c] = False
                break
    return keep
