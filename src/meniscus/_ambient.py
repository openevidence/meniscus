"""Ambient RNA of one physical sample (capture channel).

A droplet of depth L that holds a cell of type c shows of gene g, on average,

    soup       s_g               dissolved RNA: about the same in every droplet, whatever cell it holds and however deep it is
    swapped    w * L * b_g       molecules exchanged between droplets while the library is made and read: the same share w of
                                 every droplet, with the profile b of all cells together
    own        o_cg * L ** e     what the type makes, about in proportion to depth (e is near 1); of a gene that it does not make
                                 no more than the little that all cells make
    second     m_i * P_kg        another cell, or a second state, in the same droplet: many genes of one other type at once

Soup and swapped molecules are foreign and are removed; everything else stays.  Three facts tell soup from own RNA: no type can
show less of a gene than its soup; types that do not make a gene all meet at its soup; own RNA grows with depth, soup does not.
How much soup there is, the cells say themselves; empty droplets, if there are any, tell what is in it, and about how much.

The droplets' counts are summed by cell type and depth (``_Types``).  Of every gene all droplets hold a part that is the same
whatever their depth, and a part in proportion to it: how likely the counts of all types and their growth with depth are is a
table over a grid of the two (``_Ground``).  The laws of both parts, of own rates and of growth are learned from all genes together,
for the amount of soup that makes all likeliest (``_Ground.fit``).  The best explanation with soup is compared with the best one
without, and with one whose soup is in proportion to depth; how much better it is, measured against how far single droplets and
single genes disagree about that, decides whether anything is removed.  Then every type, every state of it, and every count is judged.
"""
from __future__ import annotations

import math
import warnings
from functools import cache
from typing import Callable, Iterator, NamedTuple

import numpy as np
import scipy.sparse as sp
from scipy.special import gammaincinv, ndtri
import torch
from torch import Tensor

from ._matrix import RowBlockMatrix, release_memory
from ._parallel import map_samples, sample_workers, thread_budget

F64 = torch.float64
Blocks = Callable[[], Iterator[tuple[Tensor, Tensor, Tensor]]]

# Resolution of the numerical grids: results do not depend on them once they are fine enough.
STEP = 0.1                      # step of every grid of log shares
CHUNK, GENES = 2_000_000, 4000  # counts, and genes, handled at once
FEW_GENES = 64, 500             # and genes where all has to fit a processor's cache, or a graphics card's memory
DEPTH_BINS = 8                  # depth bins per type (equal weight)
CHI2_MEDIAN = 2 * float(gammaincinv(DEPTH_BINS / 2 - 1, 0.5))        # of chi squared with DEPTH_BINS - 2 degrees of freedom
DIFFER = 0.025                  # types differ if their profiles lie so much farther apart (Jensen and Shannon, nats) than those of droplets of one type would
FEW = 10                        # states that no more genes than this tell apart, or the amount of soup, are not asked one by one how genes grow with depth
ENOUGH = 10                     # types whose RNA lies in at least 10 droplets decide about the soup; all types are cleaned
ROUGH_GENES, SEARCH_GENES = 1000, 2000      # genes that decide which explanation is the best, at first and later; it is then fitted to all genes

# Statistical constants.
SMOOTH = 0.6                    # own expression has no features sharper than this (log units), relative to that of the other cells; a sharper pile is foreign RNA
LEAST = 0.27                    # what all types make of a gene differs from gene to gene by so much of its distance from what the average cell holds (log units), as the least of twenty amounts does
WITNESS = 1.0                   # a gene can prove a type silent if another type shows it more than e^WITNESS times higher
CLAIM = math.log(1000)          # foreign RNA is claimed if it makes all counts a thousand times likelier, and in all but one of a thousand draws of droplets and genes
PROOF = 3.0                     # log likelihood that single verdicts need (one in twenty); as much as the empty droplets say for soup
ODD_FOLD = 10.0                 # a droplet is odd for a gene from this many times the type's typical rate on
FILLED = 0.35                   # droplets with cells hold about as much soup as empty ones, up to this much (log units)
SWAP_CENTRE, SWAP_SPREAD = 0.008, 1.3       # share of a droplet's molecules that were swapped in: from less than 0.05 % to 5 % in the ten samples in which it can be measured (log-normal)
SWAP_MOST = 0.1                 # and never more than a tenth, the most that was ever reported (Sinha et al. 2017)
SWAP_FLAT = 0.1                 # the commoner a gene, the smaller its share of swapped molecules: they have the profile of all cells to the power of 1 - 0.1, measured in species mixtures
SWAP_KNOWN = 0.15, 0.25, 0.4      # gene by gene up to one of these (log units)
SOUP_SPREAD, SPREAD_KNOWN = 0.2, 0.2     # besides that the amount of soup differs from droplet to droplet, and from type to type, by about this much (relative; and that is known up to 0.2 log units), as the depth of empty droplets does: by 0.10 to 0.25 in six samples
BREAK = 0.5                     # cells of one type break more easily than those of another by about so much (log)
UNEVEN = 0.05, 0.1, 0.2, 0.3, 0.4                           # grid of how much it differs from droplet to droplet, asked where soup is much of what droplets hold
LIFT = 0.3                      # a type may make more of what all types make, or less, by about this much (log units): the more it makes of a few genes, the less it shows of all others
LEAN = 0.1                      # deeper droplets of a type hold more of what other cells make (second cells, states between two types): a gene that it makes half as much as they do grows faster with depth by up to about this much
PACE_SPREAD = 0.1               # the typical own gene of a type follows depth about like all its own RNA together, up to this much in the exponent
TAIL = 4.0                      # exponents stray from what is expected as in a t distribution with this many degrees of freedom: some genes stray far
EVEN = 0.05, 5.0                # own genes are thought to follow depth this evenly until this many of them say otherwise


# --------------------------------------------------------------------------- small numerical helpers
def _solved(matrix: Tensor, right: Tensor) -> Tensor:
    """The solution of small systems on the processor, on one thread: PyTorch solves several at once on its threads, each with
    MKL, whose own threads then spoil the pivots of systems of 128 and more unknowns."""
    with thread_budget(1):
        return torch.linalg.solve(matrix, right)


def _unit(value: Tensor, terms: int) -> float:
    """A power of two in which sums of so many of these values are integers below 2^62."""
    return 2.0 ** (math.ceil(math.log2(max(float(value.abs().max()) * terms, 1e-200))) - 62) if value.numel() else 1.0


def _exact_counts(low: Tensor, high: Tensor, terms: int, width: int) -> bool:
    """Can binary32 counts bypass integer quantization and sum exactly in binary64?"""
    a, b = float(low), float(high)
    if not 0.0 < a <= b < math.inf:
        return False
    # Every positive binary32 in [a,b] is a multiple of q.  The lower bound on
    # the exponent also covers subnormals. Reject if quantization can change a
    # value, or any partial sum could need more than 53 bits on that lattice.
    q = math.ldexp(1.0, max(-149, math.frexp(a)[1] - 24))
    return q >= _unit(high, terms) and b / q <= (1 << 53) // width


def _row_totals(rows: Tensor, values: Tensor, size: int, offsets: Tensor | None = None) -> Tensor:
    """Row sums for ordered CPU counts, in exactly the units of ``_added``."""
    if values.dtype == torch.float32 and values.numel():
        if offsets is None and bool(torch.all(rows[1:] >= rows[:-1])):
            offsets = torch.searchsorted(rows.contiguous(), torch.arange(size + 1, dtype=rows.dtype, device=rows.device))
        if offsets is not None:
            runs = np.diff(offsets.numpy())
            if _exact_counts(*torch.aminmax(values), values.numel(), int(runs.max())):
                occupied = runs > 0
                total = np.zeros(size, dtype=np.float64)
                total[occupied] = np.add.reduceat(values.numpy(), offsets.numpy()[:-1][occupied], dtype=np.float64)
                return torch.from_numpy(total)
    return _added((size,), rows.long(), values.double())


# One summation grid for the whole input, local storage for the prefix only.
_PREFIX_TILE = 4_000_000


def _ordered_totals(terms: Tensor, offsets: Tensor) -> Tensor:
    """Exact ordered scalar sums without allocating two copies of every value.

    Quantize only once conceptually: all tiles use one unit. Sum their integer
    prefixes without leaving the integer lattice, including rows crossing tiles.
    Offsets are ordered, start at zero, and end at the size of the input.
    """
    if not terms.numel():
        return terms.new_zeros((len(offsets) - 1,), dtype=torch.float64)
    lo, hi = torch.aminmax(terms)
    unit = _unit(torch.stack((lo, hi)), len(terms))
    cuts = torch.arange(0, len(terms), _PREFIX_TILE, dtype=offsets.dtype, device=terms.device)
    ranges = torch.searchsorted(offsets.contiguous(), cuts, right=True).tolist() + [len(offsets)]
    out = torch.zeros(len(offsets), dtype=torch.long, device=terms.device)
    carry = torch.zeros((), dtype=torch.long, device=terms.device)
    for j, start in enumerate(range(0, len(terms), _PREFIX_TILE)):
        tile = terms[start:start + _PREFIX_TILE].to(dtype=torch.float64, copy=True)
        prefix = tile.div_(unit).round_().long()
        del tile
        prefix.cumsum_(0)
        group = slice(ranges[j], ranges[j+1])
        out[group] = prefix[offsets[group] - (start+1)] + carry
        carry.add_(prefix[-1])
        del prefix
    return out.diff().double() * unit


def _added(shape: tuple[int, ...], index: Tensor, value: Tensor, dim: int = 0) -> Tensor:
    """Zeros of this shape with ``value`` added at ``index`` along ``dim``.  A graphics card adds in random order; sums of integers are exact in any."""
    value = value.double()
    unit = _unit(value, value.shape[dim])
    index = index.reshape([-1 if d == dim else 1 for d in range(value.dim())]) if index.dim() < value.dim() else index
    return torch.zeros(shape, dtype=torch.long, device=value.device).scatter_add_(dim, index.expand_as(value), torch.round(value / unit).long()).double() * unit


def _segment_totals(terms: Tensor, offsets: Tensor) -> Tensor:
    """Sum contiguous runs in the same dyadic integer units as _added.

    A prefix has magnitude at most 2**62 plus half the number of terms
    from rounding, so the signed integers also cover mixed-sign inputs.
    The offset list includes the final size and may repeat for empty runs.
    Only a temporary double array is consumed.
    """
    if not terms.numel():
        return terms.new_zeros((len(offsets) - 1, *terms.shape[1:]), dtype=torch.float64)
    lo, hi = torch.aminmax(terms)
    unit = _unit(torch.stack((lo, hi)), len(terms))
    values = terms.div_(unit).round_().long().movedim(0, -1).contiguous()
    values.cumsum_(-1)
    at = values.movedim(-1, 0)[(offsets - 1).clamp_min_(0)]
    at[offsets == 0] = 0
    return at.diff(dim=0).double() * unit


def _molecules(counts: Iterator[tuple[Tensor, Tensor, Tensor]], type_of: Tensor, M: int, G: int) -> float:
    """Log evidence that the values of droplets are counts of molecules, and not numbers that differ less from droplet to droplet, as zeros and ones, logarithms or means over neighbours do.

    Molecules fall into droplets one by one: of all pairs of molecules of a gene in a type of n droplets at least one in n is in the same droplet.
    Every gene in every type shows, at even odds, so many pairs or more, or any smaller part of them.
    """
    n = torch.bincount(type_of, minlength=M).double().clamp(min=1)[:, None]
    total, pairs = (torch.zeros(M * G, dtype=F64, device=type_of.device) for _ in range(2))
    for row, gene, x in counts:
        i = type_of[row] * G + gene
        total += _added((M * G,), i, x)
        pairs += _added((M * G,), i, x * (x - 1) / 2)
    total, pairs = total.view(M, G), pairs.view(M, G).clamp(min=0)
    usual = (total * (total - 1) / (2 * n)).clamp(min=1e-12)
    more = (pairs / usual).clamp(min=1)
    fewer = torch.lgamma(pairs + 1) + torch.log(torch.special.gammainc(pairs + 1, usual).clamp(min=1e-300)) - (pairs + 1) * torch.log(usual) + more * usual - pairs * torch.log(more)          # any part of them, against all of them or more (Poisson)
    return -float((torch.logaddexp(torch.zeros_like(fewer), fewer) - math.log(2)).sum())


def _bell(x: Tensor, width: float) -> Tensor:
    k = torch.exp(-0.5 * (x / width) ** 2)
    return k / k.sum()


def _blur(size: int, law: Tensor, replicate: bool = False) -> Tensor:
    """Matrix [size, size] that blurs a grid: x @ it is x averaged under a ``law`` over steps, centred on every point; beyond the grid there is nothing, or (``replicate``) the same as at its end."""
    half = len(law) // 2
    to = torch.arange(size, device=law.device) + torch.arange(-half, half + 1, device=law.device)[:, None]
    inside = (to >= 0) & (to < size)
    return torch.zeros((size, size), dtype=law.dtype, device=law.device).scatter_add_(0, to.clamp(0, size - 1), law[:, None] * (inside | replicate))


# --------------------------------------------------------------------------- what the droplets of every type show
FINE = 0.02                                 # step of the exponents: well measured genes tell 0.98 (a little soup) from 1.00 (none)
EXPONENTS = np.arange(-100, 181) * FINE     # grid of exponents with which a gene may follow depth: 0 for soup, 1 for all RNA together
MEASURED = ((EXPONENTS[-1] - 1) / 3) ** 2   # an exponent is measured if three standard errors of it fit on the grid (variance)
STRAY_STEP = 1.25
STRAYS = 0.02 * STRAY_STEP ** np.arange(21)  # grid of how far genes may stray from the exponent that is expected of them: 0.02 to 1.7
SHARES_OF_SOUP = np.r_[np.exp(-STEP * np.arange(90)), 0.0]             # grid of the share of what a type shows of a gene that is soup


def _count_bin(x: Tensor) -> Tensor:
    k = torch.round(x).long().clamp(min=1)
    return torch.where(k < 64, k, 64 + (16 * torch.log2(k.double() / 64)).long()).clamp(max=511)


def _count_table(blocks: Blocks, cell: Tensor, genes: int, weight: Tensor):
    """Replace repeated sorting of the same bins by a ragged table on CPU.

    Range per (type, depth bin, gene) includes only observed endpoints and
    their gaps. Use the direct table only when the two offsets per group and
    two int64 accumulators plus one byte per slot fit the sparse workspace:
    the key, two values, inverse, two quantized terms and two destinations
    are eight 8-byte words per occupied bin. Each distinct endpoint certifies
    one occupied bin, even when its weight ultimately rounds to zero.
    """
    groups = (int(cell.max()) + 1) * genes if cell.numel() else 0
    lo = hi = None
    for row, gene, x in blocks():
        if not x.numel():
            continue
        if lo is None:
            # Check before allocating even the two int16 endpoints. The
            # largest group-only scratch is an endpoint plus two offsets.
            # The existing sparse pass holds key, inverse, two values and
            # two pairs of double temporaries for every incoming event.
            if 18 * groups > 64 * len(x):
                return None
            lo = torch.full((groups,), 512, dtype=torch.int16, device=cell.device)
            hi = torch.zeros_like(lo)
        group = cell[row] * genes + gene
        digit = _count_bin(x).short()
        hi.scatter_reduce_(0, group, digit, reduce="amax")
        lo.scatter_reduce_(0, group, digit, reduce="amin")
    if lo is None:
        return None
    occupied = int(torch.count_nonzero(hi >= lo) + torch.count_nonzero(hi > lo))
    ends = (hi - lo).add_(1).clamp_min_(0).long().cumsum_(0)
    del lo
    slots = int(ends[-1])
    if 16 * groups + 17 * slots > 64 * occupied:
        return None
    shift = hi.long().neg_().add_(ends).sub_(1)
    del hi, group, digit
    table = torch.zeros((2, slots), dtype=torch.long, device=cell.device)
    used = torch.zeros(slots, dtype=torch.bool, device=cell.device)
    unit, count, peak = 1., 0, 0
    for row, gene, x in blocks():
        w = weight[row].double()
        y = w * x.double()
        bound = w.new_tensor([float(peak) * unit])
        if w.numel():
            bound = torch.stack((bound[0], w.abs().max(), y.abs().max()))
        now = _unit(bound, count + len(x))
        # _added returns doubles between blocks. Only avoid that round trip
        # when every integer fits in their significand and the unit is fixed.
        if now != unit or peak > (1 << 53):
            for part in table.flatten().split(CHUNK):
                part.copy_(part.double().mul_(unit).div_(now).round_())
        unit = now
        at = shift[cell[row] * genes + gene] + _count_bin(x)
        used.index_fill_(0, at, True)
        count = int(torch.count_nonzero(used))
        table[0].index_add_(0, at, w.div_(unit).round_().long())
        table[1].index_add_(0, at, y.div_(unit).round_().long())
        low, high = torch.aminmax(table)
        peak = max(-int(low), int(high))
    del at, w, y
    loc = used.nonzero().flatten()
    del used
    group = torch.searchsorted(ends, loc, right=True)
    keys = loc - shift[group]
    keys.add_(group.mul_(512))
    del group, shift, ends
    picked = table.index_select(1, loc)
    del table, loc
    parts = picked.T.contiguous().double().mul_(unit)
    return keys, parts


class _Types:
    """Counts of one sample by type, depth and gene, and the part of them that the type's typical droplet shows.

    ``n`` droplets and mean ``depth`` per type, ``many`` of them that hold its RNA, ``rel`` depth of every droplet relative to its type, ``Y`` typical counts
    [types, genes] (``by_bin`` split over depth bins of every state), ``odd`` share of droplets that show the gene on no particular scale, far above the others.
    How genes grow with depth is asked inside the states (``part``) that make up a type: across them, a gene that shallow states make would seem to fall with depth, as soup does.
    """

    def __init__(self, blocks: Blocks, type_of: Tensor, part: Tensor, weight: Tensor, depth: Tensor, n_types: int, theta: Tensor):
        dev, M, P, G = depth.device, n_types, int(part.max()) + 1, len(theta)
        self.device, self.M, self.G, self.type_of, self.theta = dev, M, G, type_of, theta
        self.n = _added((M,), type_of, weight)
        self.depth = _added((M,), type_of, weight * depth) / self.n.clamp(min=1e-12)
        self.rel = depth / self.depth[type_of].clamp(min=1e-12)
        self.many = self.n ** 2 / _added((M,), type_of, weight * self.rel ** 2).clamp(min=1e-12)          # droplets in which the RNA of the type effectively lies: fewer than it has if a few deep ones hold most of it
        size = _added((P,), part, weight).clamp(min=1e-12)
        self.type_of_part = torch.zeros(P, dtype=torch.long, device=dev).index_put_((part,), type_of)
        self.usual = (_added((P,), part, weight * depth) / size)[part].clamp(min=1e-12)          # depth of the droplet's state
        log_rel = torch.log((depth / self.usual).clamp(min=1e-6))
        self.rel_var = _added((M,), type_of, weight * (depth / self.usual - 1) ** 2) / self.n.clamp(min=1e-12)

        # depth bins of equal weight; droplets of equal depth share a bin, whatever their order
        _, rank = torch.unique(depth, return_inverse=True)
        group, member = torch.unique(part * (int(rank.max()) + 1) + rank, return_inverse=True)
        share = _added((len(group),), member, weight)
        owner = group // (int(rank.max()) + 1)
        unit = _unit(share, len(share))
        ends = torch.cumsum(torch.round(share / unit).long(), 0)               # integers: exact
        first = torch.nn.functional.pad(ends, (1, 0))[torch.searchsorted(owner, owner)]
        before = (ends - first).double() * unit - share
        bin_of = ((before + share / 2) / size[owner] * DEPTH_BINS).long().clamp(0, DEPTH_BINS - 1)
        cell = part * DEPTH_BINS + bin_of[member]
        self._droplets = depth, weight, cell
        self._bins = torch.stack([_added((P * DEPTH_BINS,), cell, v).view(P, DEPTH_BINS) for v in (weight, weight * depth)])          # droplets, and their molecules
        powers = torch.as_tensor(EXPONENTS, dtype=F64, device=dev)
        grown = torch.zeros((P * DEPTH_BINS, len(powers)), dtype=F64, device=dev)
        for a in range(0, len(depth), CHUNK // 50):
            q = slice(a, a + CHUNK // 50)
            grown += _added(grown.shape, cell[q], weight[q, None] * torch.exp(log_rel[q, None] * powers))
        grown = grown.reshape(P, DEPTH_BINS, -1).clamp(min=1e-12)
        self._log_share = torch.log(grown / grown.sum(1, keepdim=True))        # of a gene's counts in a state in every bin, by exponent

        self._histogram(blocks, cell, weight)
        self.odd, far = self._odd(self.type_of_part, M)
        by_part = lambda v, bins=1: _added((P * bins * G,), torch.div(self._cell * bins, DEPTH_BINS, rounding_mode="floor") * G + self._gene, self._w * v)
        usual = (1 - by_part(far).view(P, G) / size[:, None]).clamp(min=1e-6)          # share of a state that is not odd in its type: a state of misfiled or second cells is left out as a whole, not only its deepest droplets
        self.by_bin = by_part(self._x * (1 - self._odd(torch.arange(P, device=dev), P)[1]), DEPTH_BINS).view(P, DEPTH_BINS, G) * usual[:, None]
        by_type = lambda v: _added((M, G), self.type_of_part, v)
        self._droplet = self._bins[1] / self._bins[0].clamp(min=1e-12)         # depth of the typical droplet of every bin
        self.excess = torch.ones(M, dtype=F64, device=dev)
        self._thought = by_type(self.by_bin.sum(1)) / by_type(self._bins[1].sum(1)[:, None] * usual).clamp(min=1e-12)          # share of the depth
        told = torch.zeros((3, P, G), dtype=F64, device=dev)
        for p in range(P):
            w = self._weight(p)
            self.by_bin[p] *= w
            told[:, p] = torch.stack([self.by_bin[p].sum(0), *(usual[p] * (v[:, None] * w).sum(0) for v in self._bins[:, p])])
        self.seen, self.n_seen, molecules = (by_type(v) for v in told)         # a sum of counts that tell alike, of so many droplets
        self.depth_seen = molecules / self.n_seen.clamp(min=1e-12)             # of this depth
        self.rate = self.seen / molecules.clamp(min=1e-12) * self.depth[:, None]
        self.Y = self.rate * self.n[:, None]
        del self._w, self._x, self._cell, self._gene, self._bins
        release_memory(dev)

    def _weight(self, p: int | slice, genes: slice | Tensor = slice(None)) -> Tensor:
        """How much one molecule in every depth bin of a state (or of some) tells about its gene [states, bins, genes], relative to one of a gene without noise of its own: 1 / (1 + m / theta) where m are expected.

        With these weights, and only with these, a gene's count and its growth with depth have errors that have nothing to do with each other.  If all molecules
        counted alike, a noisy gene that a few deep droplets happen to lack would both seem rare and not to grow with depth, as foreign RNA does.
        """
        return 1 / (1 + self._thought[self.type_of_part[p]][..., None, genes] * self._droplet[p][..., None] / self.theta[genes])

    def _histogram(self, blocks: Blocks, cell: Tensor, weight: Tensor) -> None:
        """Weight and mean of the counts of every size (exact up to 64, then in steps of 4 %) by bin and gene."""
        direct = _count_table(blocks, cell, self.G, weight) if self.device.type == "cpu" else None
        keys, parts = [], []

        def merged(keys: list[Tensor], parts: list[Tensor]) -> tuple[list[Tensor], list[Tensor]]:
            key, part = torch.cat(keys), torch.cat(parts)
            keys.clear(), parts.clear()
            tiles = 1 + len(key) // (2 * CHUNK) if key.is_cuda else 1          # one range of keys after the other: what sorting needs besides stays small
            if tiles == 1:
                found, to = torch.unique(key, return_inverse=True)
                return [found], [_added((len(found), 2), to, part)]
            of, sums = key // (int(key.max()) // tiles + 1), []
            for tile in range(tiles):
                mine = of == tile
                found, to = torch.unique(key[mine], return_inverse=True)
                sums.append((found, _added((len(found), 2), to, part[mine])))
            found, part = (torch.cat(v) for v in zip(*sums))
            return [found], [part]

        for row, gene, x in blocks() if direct is None else ():
            w = weight[row]
            (k,), (v,) = merged([(cell[row] * self.G + gene) * 512 + _count_bin(x)], [torch.stack([w, w * x.double()], 1)])
            keys.append(k)
            parts.append(v)
            if sum(map(len, keys[1:])) > len(keys[0]):                         # as much is waiting as was put together before: so every count is sorted a few times only
                keys, parts = merged(keys, parts)
                release_memory(self.device)
        (keys,), (parts,) = ([direct[0]], [direct[1]]) if direct else merged(keys, parts) if len(keys) > 1 else (keys, parts)
        release_memory(self.device)
        self._w, self._x = parts[:, 0], parts[:, 1] / parts[:, 0].clamp(min=1e-300)
        self._cell = keys // 512 // self.G
        self._gene = keys // 512 % self.G

    def _odd(self, group: Tensor, count: int, rounds: int = 12) -> tuple[Tensor, Tensor]:
        """Droplets that show a gene far above their group (``group`` of every part): from ODD_FOLD times the typical rate (and two molecules) on, on no particular scale, h(x) = x0 / x^2.  Their share [groups, genes], and the chance that a count of the histogram is one of them."""
        size, two = count * self.G, self._x > 1.5
        part, gene = self._cell // DEPTH_BINS, self._gene
        pair = group[part] * self.G + gene
        n, depth = (_added((count,), group, v) for v in (self._bins[0].sum(1), self._bins[1].sum(1)))
        n = n[:, None].clamp(min=1e-12)
        rel = (self._bins[1] / self._bins[0].clamp(min=1e-12)).view(-1)[self._cell] / (depth[:, None] / n)[group[part], 0].clamp(min=1e-12)
        ones = _added((size,), pair[~two], (self._w * self._x)[~two])          # single molecules are never odd
        x, w, pair, th, rel = self._x[two], self._w[two], pair[two], self.theta[gene[two]], rel[two].clamp(min=1.0)          # soup does not shrink with depth
        rate = (ones + _added((size,), pair, w * x)).reshape(count, self.G) / n
        odd = torch.full((count, self.G), 0.01, dtype=F64, device=self.device)
        tiles = [slice(a, a + CHUNK) for a in range(0, max(len(x), 1), CHUNK)]
        const = torch.cat([torch.lgamma(x[q] + th[q]) - torch.lgamma(th[q]) - torch.lgamma(x[q] + 1) for q in tiles])
        for _ in range(rounds):
            chances, strange, plain, before, rare = [], 0.0, 0.0, rate.reshape(-1), odd.reshape(-1)
            for q in tiles:
                m = (before[pair[q]] * rel[q]).clamp(min=1e-12)
                usual = torch.exp(const[q] + x[q] * torch.log(m / (th[q] + m)) - th[q] * torch.log1p(m / th[q]))
                start = (ODD_FOLD * m).clamp(min=1.5)
                h = torch.where(x[q] > start, start / x[q] ** 2, torch.zeros_like(m))
                e = rare[pair[q]]
                p = e * h / (e * h + (1 - e) * usual + 1e-300)
                chances.append(p)
                strange = strange + _added((size,), pair[q], w[q] * p)
                plain = plain + _added((size,), pair[q], w[q] * x[q] * (1 - p))
            odd = ((strange.reshape(count, self.G) + 1e-3) / (n + 1)).clamp(max=0.5)
            rate = (ones + plain).reshape(count, self.G) / n
        return odd, torch.zeros_like(self._x).masked_scatter_(two, torch.cat(chances))

    def says(self, genes: Tensor, chance: bool = False) -> Tensor:
        """How likely every exponent is with which a gene may follow depth in a type, given its counts by depth bin [types, genes, exponents] (log); or (``chance``) how far these are from the likeliest one, as chi squared [types, genes].

        They say as much less as the typical gene strays more from its best exponent than counting allows, as if a hundred genes had said that it does not
        (``excess``): so nothing depends on how well the counts were turned into molecules.
        """
        counts, weight, share = self.by_bin[:, :, genes], self._weight(slice(None), genes), torch.exp(self._log_share)          # [states, bins, genes], [states, bins, exponents]
        by_type = lambda v: _added((self.M, *v.shape[1:]), self.type_of_part, v)
        found = by_type(torch.einsum("pbg,pbe->pge", counts, self._log_share) - counts.sum(1)[..., None] * torch.log(torch.einsum("pbg,pbe->pge", weight, share).clamp(min=1e-300)))
        if not chance:
            return found / self.excess[:, None, None]
        best = weight * torch.gather(share, 2, found.argmax(2)[self.type_of_part][:, None].expand(-1, DEPTH_BINS, -1))
        mean = by_type(counts.sum(1, keepdim=True) * best / best.sum(1, keepdim=True).clamp(min=1e-300))
        return ((by_type(counts) - mean) ** 2 / mean.clamp(min=1e-9)).sum(1)

    def measured(self, which: list[int], genes: Tensor) -> tuple[Tensor, Tensor]:
        """Exponents [which, all genes] with which these genes follow depth in these types, and the variances of their errors: mean and variance of what their counts say under a normal weight that fades out before the grid ends, and is taken out again.  Nothing is known of others."""
        e, few = torch.as_tensor(EXPONENTS, dtype=F64, device=self.device), genes[::max(len(genes) // 2000, 1)]
        middle, open_ = float(e.mean()), (float(e[-1] - e[0]) / 7) ** 2       # three and a half standard deviations to either end
        strays = torch.cat([self.says(g, True) for g in few.split(GENES // 8)], 1) if len(few) else torch.zeros((self.M, 0), dtype=F64, device=self.device)
        heard = self.seen[:, few] >= 2 * DEPTH_BINS
        n = heard.sum(1)
        middling = torch.where(n > 0, torch.where(heard, strays, torch.inf).sort(1).values.gather(1, ((n - 1).clamp(min=0) // 2)[:, None])[:, 0], CHI2_MEDIAN) if len(few) else 1.0          # sorted: a graphics card takes the median in no fixed order
        self.excess = (n * middling / CHI2_MEDIAN + 100) / (n + 100)
        exponent, error = torch.full((len(which), self.G), middle, dtype=F64, device=self.device), torch.full((len(which), self.G), 1e3, dtype=F64, device=self.device)
        for g in genes.split(GENES // 8):
            p = torch.softmax(self.says(g)[which] - 0.5 * (e - middle) ** 2 / open_, 2)
            centre = p @ e
            var = p @ e ** 2 - centre ** 2 + FINE ** 2 / 12
            known = (1 / var - 1 / open_).clamp(min=1e-6)
            exponent[:, g], error[:, g] = ((centre / var - middle / open_) / known).clamp(e[0], e[-1]), 1 / known
        return exponent, error

    def expected(self, load: float, uneven: float) -> Tensor:
        """Amount of soup in every droplet, relative to the average one, given its depth: it differs from droplet to droplet by chance and by so much besides, and is a part of the depth, so deeper droplets hold a little more of it."""
        depth, spread = self._droplets[0], self.rel_var[self.type_of].clamp(min=1e-12)
        follows = torch.minimum((load * uneven ** 2 + 1) / (spread * self.usual), torch.sqrt((uneven ** 2 + 1 / max(load, 1.0)) / spread))
        return torch.minimum((1 + follows * (depth / self.usual - 1)).clamp(min=0.1), 0.9 * depth / max(load, 1e-9))

    def typical(self, load: float, uneven: float) -> Tensor:
        """Amount of soup in the average droplet of every type [types], relative to that of all: less where droplets hold too little RNA for so much."""
        return _added((self.M,), self.type_of, self._droplets[1] * self.expected(load, uneven)) / self.n.clamp(min=1e-12)

    def follows(self, load: float, uneven: float) -> float:
        """How much soup, if there is so much and so uneven, grows with depth in the type where it does most."""
        return float(((load * uneven ** 2 + 1) / (self.rel_var * self.depth).clamp(min=1e-12))[self.many >= ENOUGH].amax()) if bool((self.many >= ENOUGH).any()) else 0.0

    def mixing(self, load: float, uneven: float) -> Tensor:
        """How genes follow depth if droplets hold ``load`` soup molecules, which differ by ``uneven`` from droplet to droplet: the exponent [types, SHARES_OF_SOUP] of a gene of which this share is soup, and the rest own RNA.

        Own RNA alone grows faster than the depth, as the soup does not; soup that is most of what droplets hold grows with it.  A mixture does not follow
        a power of the depth exactly; the exponent is the one its counts by depth bin would be taken for.
        """
        depth, weight, cell = self._droplets
        amount, f = self.expected(load, uneven), torch.as_tensor(SHARES_OF_SOUP, dtype=F64, device=self.device)[None, :, None]
        soup, own = (_added((len(self.type_of_part) * DEPTH_BINS,), cell, weight * v).reshape(-1, DEPTH_BINS) for v in (amount, depth - load * amount))
        soup, own = (v / _added((self.M,), self.type_of_part, v.sum(1)).clamp(min=1e-300)[self.type_of_part, None] for v in (soup, own))
        ll = torch.bmm(f * soup[:, None] + (1 - f) * own[:, None], self._log_share)          # [states, shares, exponents]
        ll = _added((self.M, *ll.shape[1:]), self.type_of_part, ll)
        k = ll.argmax(2, keepdim=True).clamp(1, ll.shape[2] - 2)
        a, b, c = (torch.gather(ll, 2, k + d)[..., 0] for d in (-1, 0, 1))
        exponent = EXPONENTS[0] + FINE * (k[..., 0] + (0.5 * (a - c) / (a - 2 * b + c).clamp(max=-1e-300)).clamp(-1, 1))
        return torch.where(self.n[:, None] > 0, exponent, 1 - f[..., 0])


# --------------------------------------------------------------------------- the empty droplets
def summarise_empties(blocks: Blocks, n_genes: int, device: torch.device) -> np.ndarray:
    """[3, genes]: counts and squared counts of every gene in all barcodes without a cell together: empty droplets, and pieces of broken cells, which the droplets of cells hold, too; and its counts times the logarithm of what the barcode of the typical molecule holds: half of all molecules lie in barcodes that hold more."""
    found, held = torch.zeros((3, n_genes), dtype=F64, device=device), torch.zeros(1, dtype=F64, device=device)
    for row, gene, x in blocks():
        end = int(row.max()) + 1 if len(row) else 0
        held = torch.nn.functional.pad(held, (0, max(end - len(held), 0)))
        held += _added(held.shape, row.long(), x.double())
        for_gene = [_added((n_genes,), gene, v) for v in (x.double(), x.double() ** 2)]
        found[0] += for_gene[0]
        found[1] += for_gene[1]
    held = torch.sort(held).values
    below = torch.cumsum(held, 0)
    found[2] = found[0] * torch.log(held[torch.searchsorted(below, below[-1:] / 2)].clamp(min=1.0))
    return found.cpu().numpy()


def _soup_profile(n: Tensor, squares: Tensor, bulk: Tensor) -> Tensor:
    """Share of every gene in the soup, from the empties' counts: posterior means under a free law of log(soup / bulk) over all genes.  Molecules spilled together count once."""
    dev, total = n.device, n.sum().clamp(min=1e-9)
    enough = n >= 10
    base = (squares[enough] / n[enough]).median() if int(enough.sum()) >= 10 else torch.ones((), dtype=F64, device=dev)
    burst = ((squares + base) / (n + 1)).clamp(min=1.0)                         # molecules per droplet that shows the gene
    grid = torch.as_tensor(np.arange(-120, 91) * STEP, dtype=F64, device=dev)
    log_mean = torch.log(total * bulk / burst)[:, None] + grid                 # independent looks expected
    ll = (n / burst)[:, None] * log_mean - torch.exp(log_mean)
    like = torch.exp(ll - ll.max(1, keepdim=True).values)
    law = torch.full((len(grid),), 1.0 / len(grid), dtype=F64, device=dev)
    smooth = _blur(len(grid), _bell(torch.arange(-6, 7, device=dev, dtype=F64) * STEP, 0.2))
    for _ in range(300):
        r = like * law
        h = (r / r.sum(1, keepdim=True)).sum(0) @ smooth + 1e-3
        change, law = (h / h.sum() - law).abs().sum(), h / h.sum()
        if change < 1e-6:
            break
    r = like * law
    share = bulk * ((r / r.sum(1, keepdim=True)) @ torch.exp(grid))
    return share / share.sum()


def _alikeness(rate: Tensor) -> np.ndarray:
    """How much types tell about each other [types, types]: squared correlation, over genes, of how near they come to the type that shows most of it.  rate: [types, genes], per molecule of the type."""
    x = torch.sqrt(rate / rate.amax(0).clamp(min=1e-300))
    x = x - x.mean(1, keepdim=True)
    x = x / x.norm(dim=1, keepdim=True).clamp(min=1e-12)
    return ((x @ x.T) ** 2).cpu().numpy()


# --------------------------------------------------------------------------- what lies beneath the RNA that cells make
NOTCH = 0.15                                                # the next three grids (log units) go in steps of this: so what hangs on the ratio of soup to the rest has to be asked once for every ratio
SOUPS = NOTCH * np.array([-20, -15, -11, -8, -6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6, 8, 11, 15, 20])          # grid of the soup of a gene in a droplet, relative to what is expected of it; besides, none
EVENS = np.r_[0.0, np.exp(NOTCH * np.arange(-57, 5))]       # grid of what all droplets hold in the same share of their depth: 0, or 0.02 to 180 % of what the average cell holds (100 % at most, but for chance)
OWNS = np.exp(2 * NOTCH * np.arange(-15, 18))               # grid of what a type makes, relative to the other cells, and of all that is in proportion to depth in it, relative to the average cell: 1 % to 160 times; less is nothing.  Coarser, as only one type says it
APART = 0.15, 0.3, 0.5, 0.7, 1.0                            # grid of how far genes stray in the soup from its profile (log units), if that is but a guess; the first, if empty droplets show it


TAILS = {3 * j: STRAY_STEP ** (-3 * TAIL * j) * math.exp(-TAIL / 2 * STRAY_STEP ** (-6 * j)) for j in range(-1, 5)}          # a t law is a mixture of normal laws: so many steps of the grid of scales wider, with these weights
TAILS = {j: w / sum(TAILS.values()) for j, w in TAILS.items()}

ERRORS, SQUARES = (0.25, (-40, 28)), (0.2, (-70, 30))       # steps, and first and last of them, in which errors of exponents (variances) and squares of how far they lie off are counted (log)


@cache
def _strays(device: torch.device) -> Tensor:
    """How likely it is (log) that an exponent that is measured so badly lies so far off, if genes stray so far [scales, errors x squares]: errors are normal, and strays as in a t law."""
    error, square = (torch.exp(step * torch.arange(*ends, dtype=F64, device=device)) for step, ends in (ERRORS, SQUARES))
    each = [w * torch.exp(-0.5 * square / var) / torch.sqrt(var) for j, w in TAILS.items() for var in [error[None, :, None] + torch.as_tensor(STRAYS * STRAY_STEP ** j, device=device)[:, None, None] ** 2]]
    return torch.log(sum(each) + 1e-300).flatten(1)


def _broken(like: Tensor, amounts: Tensor, own: Tensor, bulk: Tensor, load: float, apart: float) -> tuple[Tensor, float, float]:
    """Of which cells the soup is made, if no empty droplets tell it: some types break more easily than others, and what they held is in all droplets.
    ``like``: how likely the counts of some genes are [genes, u] at so much soup, ``amounts`` (log, relative to the average cell); ``own``: how often a type makes a gene, relative to the average cell [types, genes]; ``bulk``: how much of all RNA lies in each type [types].
    Returns how many times more easily every type breaks than others (log), how much soup there then is, and what it costs to learn that (MacKay 1992): where it does not make all counts likelier by more, nothing."""
    K, dev = len(own), like.device
    steps = torch.log(torch.cat([amounts[:, 1:], amounts[:, -1:]], 1) - torch.cat([amounts[:, :1], amounts[:, :-1]], 1))          # the grid's steps differ
    like, none, two = torch.log(like.clamp(min=1e-300)), torch.zeros(K, dtype=F64, device=dev), torch.zeros(2, dtype=F64, device=dev)
    hold = torch.cat([none + 1 / BREAK ** 2, two])

    def weighed(at: Tensor) -> tuple[float, Tensor, Tensor, Tensor]:
        """How likely all is if types break so easily, with so much soup, and if genes stray so far from the mixture (``at``: the first, and the logarithms of both others); and how that changes with each: slope and bend."""
        part, w = torch.softmax(torch.log(bulk) + at[:K], 0), torch.exp(2 * at[K + 1])
        mixed = (part @ own).clamp(min=1e-3)
        off = (amounts - (at[K] + torch.log(mixed))[:, None]) / torch.sqrt(w)
        law = torch.log_softmax(steps - 0.5 * off ** 2, 1)
        each = torch.logsumexp(like + law, 1)
        chance, law = torch.exp(like + law - each[:, None]), torch.exp(law)
        mean, usual, far, usually = (chance * off).sum(1), (law * off).sum(1), (chance * off ** 2).sum(1), (law * off ** 2).sum(1)
        moves = torch.cat([part[:, None] * own / mixed - part[:, None], torch.ones_like(mixed)[None]]) / torch.sqrt(w)          # how the amount expected of every gene changes with each
        told = ((usually - usual ** 2) - (far - mean ** 2)).clamp(min=1e-3)    # what every gene's counts tell of it, and of how far genes stray
        slope = torch.cat([moves @ (mean - usual), (far - usually).sum()[None]]) - hold * at
        bend = torch.block_diag((moves * told) @ moves.T, 2 * (told ** 2).sum()[None, None]) + torch.diag(hold + 1e-6)
        return float(each.sum() - 0.5 * (hold * at ** 2).sum()), slope, bend

    def likeliest(free: bool) -> tuple[float, Tensor, float]:
        at, mask = torch.cat([none, torch.tensor([math.log(load), math.log(max(apart, 0.1))], dtype=F64, device=dev)]), torch.cat([none + free, two + 1])
        score, slope, bend = weighed(at)
        for _ in range(200):
            step = _solved((bend * mask * mask[:, None] + torch.diag(1 - mask)).cpu(), (slope * mask).cpu()).to(dev).clamp(-1, 1)
            for far in (1.0, 0.3, 0.1, 0.03, 0.01):
                there = at + far * step
                there[K + 1].clamp_(min=math.log(0.1))
                new = weighed(there)
                if new[0] > score:
                    break
            if new[0] < score + 1e-3:
                break
            at, (score, slope, bend) = there, new
        paid = 0.5 * float(torch.logdet((bend[:K, :K] * BREAK ** 2).cpu())) if free else 0.0
        return score - paid, at[:K], math.exp(float(at[K])), paid + 0.5 * float((at[:K] ** 2).sum()) / BREAK ** 2

    return max(likeliest(False), likeliest(True), key=lambda one: one[0])[1:]


class _Growth(NamedTuple):
    """How own RNA follows depth."""
    pace: Tensor                    # [types] the typical gene of every type
    stray: Tensor                   # [types] how far single genes stray from it, in one type alone
    loose: Tensor                   # [types] and those that the type does not make from what is expected of them
    alike: Tensor                   # [genes] by how much more or less a gene follows depth in all types alike: what a cell holds of mitochondria hardly grows with it
    lean: Tensor                    # [types] how much faster than others genes grow that other cells make more of
    costs: Tensor                   # [genes] how likely every gene's part of that is
    cost: float                     # and that of the types
    unruly: Tensor                  # [genes] how many times farther than other genes each one strays from what is expected of it, over all types: what it says itself about its soup is worth as much less
    uneven: float                   # how much droplets differ in the soup they hold
    way: int                        # in which of two ways genes are taken to stray (see ``_Ground.growth``)


class _View(NamedTuple):
    """All that hangs on how much soup droplets are thought to hold, and is not learned round by round."""
    load: float                     # so much
    lift: Tensor                    # [types] by how much (log) a type makes more of what all cells make than the average cell
    growth: _Growth                 # how genes grow then
    tables: list                    # how likely all counts are, for some genes at once (see ``_Ground.tables``)
    onto: Tensor                    # [types, v, r, a] where on their grid own rates lie then
    amounts: Tensor | None          # [amounts and spreads, genes or 1, u] laws of every gene's soup


class _Ground:
    """What lies beneath the RNA that cells make.

    Of every gene all droplets hold a part that is the same whatever their depth, the soup (u), and a part in proportion to depth (v): molecules swapped in,
    and what all cells make a little of.  A type shows these and nothing else, or RNA of its own on top.  How likely its counts and their growth with
    depth are, given both parts, is a table over a grid of the two; tables of all types multiply.  Where there is soup all genes hold it: u is
    about the same for all, up to how well the soup's profile is known.  Without soup it is nothing, and all else the same.
    """

    def __init__(self, types: _Types, main: list[int], bulk: Tensor, share: Tensor, seen: Tensor | None, plenty: float, genes: int | Tensor, paid: float = 0.0):
        self.types, self.dev = types, types.device
        self.main = torch.as_tensor(main, device=self.dev)
        self.mixing = cache(lambda load, uneven: types.mixing(load, uneven)[self.main])          # many searches ask for the same
        self.place = torch.full((types.M,), -1, dtype=torch.long, device=self.dev).index_put_((self.main,), torch.arange(len(main), device=self.dev))
        self.bulk, self.n, self.depth = bulk, types.n[main], types.depth[main]
        self.usual = float((self.n * self.depth).sum() / self.n.sum())         # what the average cell holds
        self.off = torch.log((share / bulk).clamp(min=1e-9))                   # the soup's profile, relative to that of all cells
        self.guess, self.paid = seen is None, paid                             # whether that is but a guess, and what it cost to learn it
        self.vague = torch.zeros_like(bulk) if self.guess else 1 / (seen + 1)          # how badly it is known: variance of its logarithm
        self.plenty = plenty                                                   # molecules in an empty droplet, if droplets were given
        rarer = bulk.clamp(min=1e-6) ** -SWAP_FLAT
        self.rarer = torch.log(rarer / (rarer * bulk).sum()) / NOTCH           # by so many steps of the grids a gene's share of swapped molecules is larger than its share in all cells
        self.common = torch.nonzero(types.seen[main].amax(0) >= 30)[:, 0]      # genes of which it can be seen how they grow
        self.exponent, self.error = types.measured(main, self.common)
        self.seen, self.n_seen, self.depth_seen = types.seen[main], types.n_seen[main], types.depth_seen[main]
        self.rate = types.rate[main] / self.depth[:, None] / bulk
        low = self.rate <= math.exp(-WITNESS) * self.rate.amax(0)
        shown = self.seen.sum(0) >= 1                                          # a gene of which all counts stand out shows nothing typical
        tells = torch.where(shown, (low * self.n[:, None]).sum(0) * torch.maximum(bulk, share), -1.0)
        self.best = genes if torch.is_tensor(genes) else torch.sort(torch.argsort(-tells)[:min(genes, max(int(shown.sum()), 1))]).values          # genes that tell most: common ones that some types do not make
        self.u, self.v, self.a = (torch.as_tensor(v, dtype=F64, device=self.dev) for v in (SOUPS, EVENS, OWNS))
        self.others = lambda rate: (1 / rate.clamp(min=1e-3) - 1).clamp(max=2.0)          # how much more of a gene other cells make, relative to the type's own: beyond three times it is made by cells of another kind
        steps = [torch.as_tensor(np.rint(np.log(v) / NOTCH), device=self.dev).long() for v in (np.exp(SOUPS), OWNS, EVENS[1:])]
        first, last = int(min(steps[1].min(), steps[2].min()) - steps[0].max()), int(max(steps[1].max(), steps[2].max()) - steps[0].min())
        self.ratios = NOTCH * torch.arange(first, last + 1, device=self.dev, dtype=torch.float32)          # of all that is in proportion to depth to the soup (log), at every pair of both grids; two more follow: no soup, and nothing else
        at_a, at_v = (rate[None] - steps[0][:, None] - first for rate in steps[1:])
        pad = torch.nn.functional.pad
        self.pairs = pad(at_a, (0, 0, 1, 0), value=len(self.ratios)), pad(pad(at_v, (1, 0), value=len(self.ratios) + 1), (0, 0, 1, 0), value=len(self.ratios))          # where on it every pair lies [none and u, a], [none and u, none and v]
        self.typical = (steps[1] - first).expand(len(SOUPS) + 1, -1)            # and where every rate lies if the gene has as much soup as is expected of it [none and u, a]
        self.grown, self.starts = {}, {}                                       # how genes grow in so much soup, for amounts that were asked before; and what each of them starts from
        self.growth(0.0)
        e = torch.as_tensor(EXPONENTS, device=self.dev).float()
        law = (1 + ((e[:, None] - e) / torch.as_tensor(STRAYS, device=self.dev).float()[:, None, None]) ** 2 / TAIL) ** (-(TAIL + 1) / 2)          # a t law: some genes stray far
        self.strays, self.kept = law / law.sum(1, keepdim=True), {}            # [scales, exponent of a gene's own, expected]
        self.like = self._shown(self.best)
        part = types.Y[main].sum(1) / types.Y.sum()                            # of all RNA lies in the type
        self.made = self.a / (part[:, None] * self.a + 1 - part[:, None])      # [types, r]: what the type makes, relative to the average cell, if it is r relative to the other cells: at most 1 / part
        total = self.v[None, :, None] + (1 - self.v[None, :, None]).clamp(min=0) * self.made[:, None]          # [types, v, r]: with a part v beneath
        at = (torch.log(total / OWNS[0]) / math.log(OWNS[1] / OWNS[0])).clamp(0, len(OWNS) - 1.0001)
        low = at.long()
        self.onto = torch.zeros((*total.shape, len(OWNS)), dtype=F64, device=self.dev).scatter_(3, torch.stack([low, low + 1], 3), torch.stack([1 - (at - low), at - low], 3))          # where on the grid that is

    def growth(self, soup: float, which: int = 0) -> _Growth:
        """How own RNA follows depth, if droplets hold so much soup.  Every explanation says it in its own words, and pays for them: soup, too, makes genes grow less.

        Exponents are measured with normal errors.  A gene strays from what is expected in one type (``stray``), and in all types alike (``alike``), as in t laws:
        these are mixtures of normal laws.  How far a type's genes stray is seen by what all others say of each gene; by its own word none would.
        Where types are few or alike it may be hard to tell which of the two they do.  So there are two answers, ``which``: from where every gene strays for itself in every type (0), or in all types alike (1).
        """
        if (soup, which) in self.grown:
            return self.grown[soup, which]
        if soup and which not in self.starts:
            self.growth(0.0, which)                                            # most genes grow as they do without soup
        g, K, t = self.common, len(self.n), lambda *v: torch.as_tensor(v, dtype=F64, device=self.dev)
        rate, seen, own_way = self.rate[:, g], self.seen[:, g], lambda v: v.repeat_interleave(K)
        thought, held = own_way(t(1.0, 0.0)), own_way(t(1 / PACE_SPREAD ** 2, 1 / LEAN ** 2))
        part = (soup * self.types.typical(max(soup, 1.0), SOUP_SPREAD)[self.main, None] * torch.exp(self.off[g]) / (rate * self.depth[:, None]).clamp(min=1e-9 * self.usual)).clamp(max=1)          # of what a type shows of a gene is soup
        own, x, noise = 1 - part, self.exponent[:, g], self.error[:, g]
        makes, low, others = (rate >= 0.5 * rate.amax(0)) & (seen >= 30), rate <= math.exp(-WITNESS) * rate.amax(0), self.others(rate) * own
        uneven = UNEVEN if soup and self.types.follows(soup, UNEVEN[-1]) > FINE else (SOUP_SPREAD,)          # where deeper droplets hold no more soup, whatever it is, it is not asked
        start = self.starts.get(which) or (thought[None], *torch.zeros((2, 1, 1, len(g)), dtype=F64, device=self.dev), *(torch.full((1, n), v, dtype=F64, device=self.dev) for n, v in zip((1, K), ((EVEN[0], 1.0), (1.0, EVEN[0]))[which])))
        table = torch.stack([self.mixing(max(soup, 1.0), u) for u in uneven])          # [ways, types, ratios]: all are asked side by side
        W, alone = len(uneven), table[..., -1:]
        grows = self._read(table.float(), (torch.log(part) / -STEP).float().expand(W, -1, -1))          # with the soup, and own RNA alone: faster than the depth

        wider, share = (torch.as_tensor([v], dtype=torch.float32, device=self.dev).view(-1, 1, 1, 1) for v in ([STRAY_STEP ** j for j in TAILS], list(TAILS.values())))

        def laws(off: Tensor, noise: Tensor, scale: Tensor | float) -> tuple[Tensor, Tensor]:
            """The normal laws that a t law of this scale and a normal error make together: variances without the error, and how likely what is seen is under each [laws, ways, types, genes]."""
            var = (wider * scale).float() ** 2
            both = noise.float() + var
            return var, torch.exp(-0.5 * off.float() ** 2 / both).div_(both.sqrt()).mul_(share).add_(1e-37)

        def weighs(off: Tensor, noise: Tensor, scale: Tensor, besides: Tensor | float) -> Tensor:
            """What each gene tells, if it is known up to a normal error (variance ``besides``) and what it strays: the less the likelier it is that it has strayed far, given ``off`` and its ``noise``."""
            var, each = laws(off, noise, scale)
            return ((each / (var + besides)).sum(0) / each.sum(0)).double()

        def scale_of(who: Tensor, off: Tensor, noise: Tensor) -> Tensor:
            """How far these genes stray [ways, types]: the likeliest of all scales, for there may be two tops, one where most stray little and some far, and one where all do."""
            at = [torch.round(torch.log(v.float() + 1e-30) / step).long().clamp(low, high - 1) - low for v, step, (low, high) in ((noise, *ERRORS), (off ** 2, *SQUARES))]
            place, shape = (at[0] * (SQUARES[1][1] - SQUARES[1][0]) + at[1]).flatten(0, 1), off.shape[:2]
            genes = torch.zeros((len(place), _strays(self.dev).shape[1]), dtype=F64, device=self.dev).scatter_add_(1, place, (who & (noise < MEASURED)).expand(off.shape).flatten(0, 1).double())          # so many genes are measured so badly and lie so far off
            fits = (genes @ _strays(self.dev).T - EVEN[1] * torch.as_tensor(np.log(STRAYS) + 0.5 * (EVEN[0] / STRAYS) ** 2, device=self.dev)).view(*shape, -1)
            i = fits.argmax(2, keepdim=True).clamp(1, len(STRAYS) - 2)
            less, here, more = (fits.gather(2, i + d)[..., 0] for d in (-1, 0, 1))
            return STRAYS[0] * STRAY_STEP ** (i[..., 0] + (0.5 * (less - more) / (less - 2 * here + more).clamp(max=-1e-9)).clamp(-1, 1))

        of_types, alike, way, wide, stray = (v.expand(W, *v.shape[1:]) for v in start)          # pace and lean of all types; every gene's own way, as it is likely and as it seems; how far these lie apart, and how far genes stray in one type
        for _ in range(50):
            before = of_types, stray, wide
            whole = alone - (alone - grows) * part / (part + stray[..., None])         # many genes of a type may stray for one reason: a deviation smaller than that tells nothing, however many genes share it
            says = torch.stack([whole, others.expand_as(whole)], 1)                    # [ways, pace or lean, types, genes]
            w = makes * weighs(x - (of_types.view(W, 2, K, 1) * says).sum(1) - alike * own, noise, stray[..., None], noise.float())
            told = (w * own ** 2).sum(1, keepdim=True)
            error = 1 / told.clamp(min=1e-12)
            prior = weighs(way, error, wide[..., None], 0.0)
            known = told + prior
            shared = (w[:, None] * says * own).flatten(1, 2)
            blocks = torch.diag_embed(torch.einsum("wakg,wbkg->wabk", w[:, None] * says, says)).transpose(2, 3).reshape(W, 2 * K, 2 * K)
            matrix = (blocks - shared / known @ shared.mT).cpu()                       # so small systems are solved faster there
            right = ((w[:, None] * says * x).sum(3).flatten(1) - ((shared / known) @ (w * own * x).sum(1)[..., None])[..., 0] + held * thought).cpu()
            hold = held.cpu().expand(W, -1)
            for _ in range(2):
                found = _solved(matrix + torch.diag_embed(hold), right)
                hold = hold + 1e12 * ((found < 0) & (thought.cpu() == 0))              # nothing leans the other way
            of_types = found.to(self.dev)
            off = x - (of_types.view(W, 2, K, 1) * says).sum(1)
            pull = w * own * off
            alike, way, rest = pull.sum(1, keepdim=True) / known, pull.sum(1, keepdim=True) * error, known - w * own ** 2          # its own way, as it seems and as it is likely
            stray = scale_of(makes, off - own * (pull.sum(1, keepdim=True) - pull) / rest, noise + own ** 2 / rest)
            wide = scale_of(told > 0, way, error)
            if float((of_types - before[0]).abs().max()) < 1e-3 and float(torch.log(torch.cat([stray / before[1], wide / before[2]], 1)).abs().max()) < (1e-2 if soup else 2e-3):          # without soup more closely: every other amount starts from there
                break
        pace, lean = of_types.view(W, 2, K).unbind(1)
        off, left = off - alike * own, x - pace[..., None] * grows - alike * own
        loose = scale_of(low, left, noise + own ** 2 / known)
        likely = lambda who, off, scale: (who * torch.log(laws(off, noise, scale[..., None])[1].sum(0))).sum((1, 2), dtype=F64)
        usual = lambda scale: -EVEN[1] * (torch.log(scale) + 0.5 * (EVEN[0] / scale) ** 2).sum(1)
        wide = before[2]                                                       # as far as was thought when it was found what is known of every gene
        costs = (torch.log(laws(alike, torch.zeros_like(alike), wide[..., None])[1].double().sum(0)) - 0.5 * torch.log(known))[:, 0]
        cost = -0.5 * (((pace - 1) / PACE_SPREAD) ** 2 + (lean / LEAN) ** 2).sum(1) - 0.5 * (torch.log(t(*uneven) / SOUP_SPREAD) / SPREAD_KNOWN) ** 2 + usual(wide) + usual(stray) + usual(loose)
        i = int((cost + costs.sum(1) + likely(makes, off, stray) + likely(low, left, loose)).argmax())
        square = lambda who, scale, off: who * off[i] ** 2 / (noise + scale[i, :, None] ** 2)
        unruly = torch.sqrt((TAIL + (square(makes, stray, off) + square(low, loose, left)).sum(0)) / (TAIL + makes.sum(0) + low.sum(0)))
        every = lambda v, other=0.0: torch.full_like(self.bulk, other).index_put_((g,), v)
        self.starts.setdefault(which, tuple(v[i:i + 1] for v in (of_types, alike, way, wide, stray)))          # without soup, which is asked first
        self.grown[soup, which] = _Growth(pace[i], stray[i], loose[i], every(alike[i, 0]), lean[i], every(costs[i]), float(cost[i]), every(unruly, 1.0), uneven[i], which)
        return self.grown[soup, which]

    def _read(self, tables: Tensor, at: Tensor) -> Tensor:
        """Tables [rows, points] read between their points, too: at these [rows, ...]."""
        every, size, shape = tables.reshape(-1, tables.shape[-1]), tables.shape[-1], at.shape
        at = at.reshape(len(every), -1).clamp(0, size - 1.0001)
        whole = torch.floor(at)
        low = whole.long()
        return torch.lerp(torch.gather(every, 1, low), torch.gather(every, 1, low + 1), at.sub_(whole)).view(shape)

    def _spread(self, values: Tensor, pairs: Tensor) -> Tensor:
        """What was asked for every ratio [types, genes, ratios], for all pairs [types, genes, u, rates]."""
        K, G, R = values.shape
        return torch.gather(values.reshape(K * G, R), 1, pairs.reshape(1, -1).expand(K * G, -1)).view(K, G, *pairs.shape)

    def _shown(self, g: Tensor) -> Tensor:
        """How likely the counts by depth of some genes are at every exponent [types, genes, exponents], relative to the best."""
        says = self.types.says(g)[self.main]
        return torch.exp(says - says.amax(2, keepdim=True)).float()

    def _growing(self, genes: Tensor, growth: _Growth, means: bool = False) -> Iterator[Tensor]:
        """For some of these genes at once: how likely their counts by depth are if they are expected to follow it with every exponent of the grid, and may stray from it: if the type makes the gene, or not [2, types, genes, exponents] (log); or (``means``) with which exponent they then most likely do.
        All genes together may be judged by how far the typical gene strays; every gene for itself (all but those of the search) as far as it does (``unruly``)."""
        K, may = len(self.n), torch.log(torch.cat([growth.stray, growth.loose]) / STRAYS[0]) / math.log(STRAY_STEP)

        def between(scale: Tensor) -> tuple[Tensor, Tensor]:
            """The scale of the grid that comes before, and how far it lies behind."""
            low = scale.clamp(0, len(STRAYS) - 1.001).long()
            return low, (scale.clamp(0, len(STRAYS) - 1.001) - low).float()

        (low, up), one = between(may), torch.arange(2 * K, device=self.dev) % K
        if means:
            laws, e = torch.lerp(self.strays[low], self.strays[low + 1], up[:, None, None]), torch.as_tensor(EXPONENTS, device=self.dev).float()
            for g in self._pieces(genes):
                like = self._shown(g)[one]
                yield (torch.bmm(like * e, laws) / torch.bmm(like, laws).clamp_(min=1e-37)).view(2, K, len(g), -1)
        elif genes is self.best:
            for i, step in {(i, s) for i, step in zip(one.tolist(), low.tolist()) for s in (step, step + 1)} - set(self.kept):
                self.kept[i, step] = (self.like[i] @ self.strays[step]).clamp_(min=1e-37).log_()
            both = [torch.stack([self.kept[i, step + s] for i, step in zip(one.tolist(), low.tolist())]) for s in (0, 1)]
            yield from both[0].lerp_(both[1], up[:, None, None]).view(2, K, len(genes), -1).split([len(g) for g in self._pieces(genes)], 2)
        else:
            for g in self._pieces(genes):
                every = (self._shown(g).view(K * len(g), -1) @ self.strays).clamp_(min=1e-37).log_()          # [scales, types and genes, exponents]
                low, up = between(may[:, None] + torch.log(growth.unruly[g]) / math.log(STRAY_STEP))
                at = torch.arange(K * len(g), device=self.dev).repeat(2)
                yield torch.lerp(every[low.view(-1), at], every[low.view(-1) + 1, at], up.view(-1, 1)).view(2, K, len(g), -1)

    def tables(self, genes: Tensor, soup: float, growth: _Growth, even: bool = False, slopes: bool = False, single: bool = False) -> Iterator[tuple]:
        """For some of these genes at once: how likely every type's counts and their growth are, at every pair of soup and rate of all that is in proportion to depth if the type makes the gene [types, genes, u, a], and if it does not [types, genes, u, v]; and the logarithm of what both were divided by [types, genes].  If asked for, also how the logarithm of either changes with the count, and which exponent the gene then has.  If there is no soup, u is 0 only; if it is ``even``, droplets hold it in proportion to depth, so much on average.
        How a ``single`` gene grows in cells that make it says nothing about its soup: there may be other reasons, as for the RNA of mitochondria.  Only all genes together tell by that."""
        mixture = torch.ones((len(self.n), len(SHARES_OF_SOUP)), device=self.dev) if even else self.mixing(max(soup, 1.0), growth.uneven).float()
        each, size, rates, least = lambda v: v[:, None, None].float(), 1 / SOUP_SPREAD ** 2, (self.a.float(), self.v.float()), 1e-9 * self.usual
        held = each(torch.zeros_like(self.n) if even or not soup else torch.log(self.types.typical(max(soup, 1.0), growth.uneven)[self.main]))
        pace, stray, lean, alone = (each(v) for v in (growth.pace, growth.stray, growth.lean, mixture[:, -1]))
        slope_of = self._growing(genes, growth, True) if slopes else None
        for g, growing in zip(self._pieces(genes), self._growing(genes, growth)):
            means = next(slope_of) if slopes else None
            one = lambda v: v[:, g, None].float()                              # [types, genes, 1]
            y, deep, unit = one(self.seen), one(self.depth_seen), one(self.n_seen) * self.bulk[g][None, :, None].float()
            if even:                                                           # what droplets hold is so much for every molecule: any depth is as the usual one
                unit, deep = unit * deep / self.usual, torch.full_like(deep, self.usual)
            y, unit = y.clamp(max=1e4), unit * (1e4 / y.clamp(min=1e4))        # means are claimed up to a fifth: more counts tell no more, and single precision is enough
            hold = (self._amounts(g, soup) if soup else torch.full((1, 1), -math.inf, device=self.dev)).float() + held          # [types, genes, u]
            # what hangs on the ratio of soup to the rest only: how much more there is than soup, and how likely the gene's growth is
            nothing = torch.full_like(y, math.inf)
            ratio = torch.cat([torch.log(deep) - (math.log(max(soup, 1e-300)) + self.off[g][None, :, None].float() + held) + self.ratios, nothing, -nothing], 2)          # [types, genes, ratios]
            part = torch.sigmoid(-ratio)
            beyond = -torch.log(part)
            grown = self._read(mixture, beyond / STEP).expand(2, -1, -1, -1).clone()          # exponent of this mixture of soup and the rest
            grown[0] = ((grown[0] - alone) * (part / (part + stray)) + alone) * pace + (growth.alike[g][None, :, None].float() + lean * self.others(one(self.rate))) * (1 - part)
            grown[1] = grown[1] * pace + growth.alike[g][None, :, None].float() * (1 - part)
            at = grown.sub_(EXPONENTS[0]).div_(FINE)
            likely = self._read(growing, at)
            y, unit, deep, hold, u = y[..., None], unit[..., None], deep[..., None], hold[..., None], torch.exp(hold)[..., None]
            step, found, slope = torch.log(unit / y.clamp(min=1e-30)), [], []
            for rate, pairs, grows, mean_growth in zip(rates, self.pairs, likely, self._read(means, at) if slopes else (None, None)):
                pairs = pairs[:hold.shape[2]] if soup else pairs[:1]
                grown_at = self.typical if single and rate is rates[0] else pairs
                mean = (u + rate * deep).clamp_(min=least)
                counts = self._spread(beyond, pairs) + hold.clamp(min=-1e3) if soup else torch.log(mean)          # log of what is expected in the average droplet
                counts[:, :, 0] = torch.log(mean[:, :, 0])
                mean *= unit
                if slopes:
                    slope.append((-torch.log1p(size / mean.clamp(min=1e-6)), self._spread(mean_growth, pairs)))
                counts.add_(step).mul_(y).sub_(mean.add_(size).div_(y + size).log_().mul_(y + size))          # their mean is only claimed up to a relative error of SOUP_SPREAD
                found.append(counts.add_(self._spread(grows, grown_at)))
            top = torch.maximum(*(v.amax((2, 3), keepdim=True) for v in found))
            yield (*(v.sub_(top).clamp_(min=-60).exp_() for v in found), top[..., 0, 0], *slope)          # what is less likely than e^-60 is so slow to count with that it is left there

    def _amounts(self, g: Tensor, soup: float) -> Tensor:
        """Amounts of soup (log) that are looked at for every gene [genes, u], if droplets hold about so much: none, and some around what is expected of the gene."""
        return torch.cat([torch.full_like(self.off[g], -math.inf)[:, None], math.log(soup) + self.off[g][:, None] + self.u], 1)

    def soup_law(self, g: Tensor, soup: Tensor, apart: Tensor, about: float) -> Tensor:
        """Law of every gene's soup [laws, genes, u], if droplets hold so much of it and genes stray so far from its profile; none is missing from it.  ``about``: what the amounts are made for."""
        wide = torch.sqrt(apart[:, None] ** 2 + self.vague[g][None] + 0.1 ** 2)[..., None]
        z = (self.u + math.log(about) - torch.log(soup)[:, None, None]) / wide
        p = torch.exp(-0.5 * z ** 2) * (torch.cat([self.u[1:], self.u[-1:]]) - torch.cat([self.u[:1], self.u[:-1]])) + 1e-30          # the grid's steps differ
        return torch.nn.functional.pad(p / p.sum(2, keepdim=True), (1, 0))

    def _bumps(self, grid: np.ndarray, width: float) -> Tensor:
        """Laws [bumps, points] over a grid that is even in logarithms: one bump of this width on every point."""
        x = torch.log(torch.as_tensor(grid, dtype=F64, device=self.dev))
        p = torch.exp(-0.5 * ((x[None] - x[:, None]) / width) ** 2)
        return p / p.sum(1, keepdim=True)

    def _pieces(self, g: Tensor) -> tuple[Tensor, ...]:
        """Genes in pieces that fit a processor's cache."""
        return g.split(FEW_GENES[self.dev.type != "cpu"])

    def _made_of(self, lift: Tensor) -> Tensor:
        """How many times more a type shows of a part v than the average cell [types, v].  One that makes much of a few genes makes less of all others (``lift``).  What was swapped in is the same share of every droplet: so a part counts as far as cells are likely to make it, because hardly ever so much is swapped in."""
        return torch.exp(lift[:, None] * (1 - torch.special.ndtr(-torch.log(self.v.clamp(min=1e-300) / SWAP_CENTRE) / SWAP_SPREAD)))

    def _raised(self, lift: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """How many times more a type shows of a part v than the average cell (see ``_made_of``); that as a step on the grid of v [types, v, v]; and where its own rates then lie on their grid [types, v, r, a]."""
        more = self._made_of(lift)
        at = (torch.log(self.v[1:] * more[:, 1:] / self.v[1]) / NOTCH).clamp(0, len(self.v) - 2.0001)
        low = at.long()
        step = torch.zeros((len(lift), len(self.v), len(self.v)), dtype=F64, device=self.dev)
        step[:, 0, 0] = 1
        step[:, 1:, 1:].scatter_(2, torch.stack([low, low + 1], 2), torch.stack([1 - (at - low), at - low], 2))
        return more, step, torch.einsum("kji,kira->kjra", step, self.onto)

    def _at(self, table: Tensor, step: Tensor) -> Tensor:
        """A table over v [types, genes, u, v] where every type shows so much more, or less, of each part (see ``_raised``)."""
        K, G, U, V = table.shape
        return torch.bmm(table.reshape(K, G * U, V), step.transpose(1, 2).float()).view(K, G, U, V)

    def _told(self, tables: tuple, onto: Tensor, makes: Tensor) -> Tensor:
        """How likely what each type shows of some genes is at every (u, v) [types, genes, u, v], given where its own rates lie on the grid with v beneath, ``onto`` [types, a, v], and how often it makes a gene, or not [types, 2]."""
        return (self._made(tables[0], onto, makes) + tables[1] * makes[:, 1:, None, None]).clamp_(min=1e-37)

    def _made(self, table: Tensor, onto: Tensor, makes: Tensor) -> Tensor:
        """The part of the types that make the gene [types, genes, u, v]."""
        K, G, U, A = table.shape
        return torch.bmm(table.reshape(K, G * U, A), onto).view(K, G, U, -1).mul_(makes[:, :1, None, None])

    def fit(self, soup: bool, start: dict | None = None, evenly: bool = False, rounds: int = 200, first: float = 0.03) -> dict:
        """The best explanation with soup or without, or with soup that is in proportion to depth (``evenly``): laws of own rates in every type, of the part in proportion to depth, and of the soup; and how likely all is.

        Laws are mixtures of bumps: own rates differ from gene to gene by ``SMOOTH`` at least.  Their weights are known only as well as so many genes tell
        them (variational Bayes; Attias 2000): a law with more bumps than genes ask for makes all less likely.  Steps grow as long as all gets likelier
        (Salakhutdinov and Roweis 2003).  ``start``: where laws were found before; ``first``: else, and if no empty droplets tell it, the search begins with so much soup, as a share of the usual droplet.
        """
        g, K, t = self.best, len(self.n), lambda v: torch.as_tensor(v, dtype=F64, device=self.dev)
        evens, owns = torch.block_diag(torch.ones((1, 1), dtype=F64, device=self.dev), self._bumps(EVENS[1:], NOTCH)), self._bumps(OWNS, SMOOTH)[::2]
        few = [torch.full((n,), 0.5, dtype=F64, device=self.dev) for n in (len(evens), len(owns), 2)]          # genes that are thought to have been seen of every bump before: half a one (Jeffreys); with much less the search has many ends, as bumps that lose their genes early never come back
        if start is None:
            own = torch.stack([torch.bincount(torch.searchsorted(made, rate).clamp(max=len(OWNS) - 1), minlength=len(OWNS)).double() for made, rate in zip(self.made.contiguous(), self.rate[:, g].contiguous())]) + 1
            even = torch.full((len(EVENS),), 0.7 / (len(EVENS) - 1), dtype=F64, device=self.dev)
            even[0] = 0.3
            own = torch.linalg.lstsq(owns.T, own.T).solution.T.clamp(min=1e-3 * len(g) / len(owns)) if len(owns) < len(OWNS) else own
            laws = [even, own / own.sum(1, keepdim=True), torch.full((K, 2), 0.5, dtype=F64, device=self.dev)]          # of the even part, of own rates in every type, and whether a type makes a gene, or not
        else:
            laws = start["laws"]
        laws = [laws[0] * len(g) + few[0], laws[1] * laws[2][:, :1] * len(g) + few[1], laws[2] * len(g) + few[2]]          # as genes seen of every bump
        S, A = self.usual * t(np.exp(0.1 * np.arange(-80, 0))), t(APART if self.guess else APART[:1])
        load = start["load"] if start and start["load"] > 0 else self.plenty if self.plenty > 0 else first * float(self.depth.median())
        load, lift = min(max(load, float(S[0])), float(S[-1])), start["lift"] if start else torch.zeros(K, dtype=F64, device=self.dev)
        prior = torch.full((len(S), len(A)), -math.log(len(S) * len(A)), dtype=F64, device=self.dev)
        if self.plenty > 0:                                                    # all droplets were filled from the same drop
            p = torch.exp(-0.5 * (torch.log(S / self.plenty) / FILLED) ** 2) + 1e-30
            prior = (torch.log(p / p.sum()) - math.log(len(A)))[:, None].expand(-1, len(A))

        kept = {}

        def asked(load: float, lift: Tensor, way: int) -> _View:
            """All that hangs on so much soup (in steps of 5 %), these lifts, and the way in which genes stray."""
            load = min(max(math.exp(0.05 * round(math.log(load) / 0.05)), float(S[0])), float(S[-1])) if soup else 0.0
            if (load, way) not in kept:
                if len(kept) > 3:                                              # the last few are kept: many are asked again
                    del kept[next(iter(kept))]
                growth = self.growth(0.0 if evenly else load, way)
                amounts = self.soup_law(g[:1] if self.guess else g, S.repeat_interleave(len(A)), A.repeat(len(S)), load) if soup else None
                kept[load, way] = _View(load, lift, growth, list(self.tables(g, load, growth, evenly)), self.onto, amounts)
            _, step, onto = self._raised(lift)
            return kept[load, way]._replace(lift=lift, tables=[(M, self._at(N, step), top) for M, N, top in kept[load, way].tables], onto=onto)

        def learning(seen: Tensor, before: Tensor) -> float:
            """What it costs to learn the weights of a law: how far they are from what was thought before (Kullback and Leibler), after so many genes of every bump."""
            whole = seen.sum(-1, keepdim=True)
            free = torch.lgamma(whole).sum() - torch.lgamma(seen).sum() - (torch.lgamma(before.sum()) - torch.lgamma(before).sum()) * (seen.numel() // before.numel())
            return float(free + ((seen - before) * (torch.digamma(seen) - torch.digamma(whole))).sum())

        def heard(view: _View, laws: list[Tensor]) -> dict:
            """How likely all is under these laws: the score, and what it is made of."""
            weights = [torch.exp(torch.digamma(n) - torch.digamma(n.sum(-1, keepdim=True))) for n in laws]
            even, own, makes = weights[0] @ evens, weights[1] @ owns, weights[2].float()
            onto, told, by_u, top = torch.einsum("kr,kvra->kav", own, view.onto).float(), [], [], []
            for tables in view.tables:
                each = self._told(tables, onto, makes)
                logs = torch.log(each).sum(0)
                high = logs.amax((1, 2), keepdim=True)
                told.append((each, (logs - high).clamp_(min=-60).exp_()))      # [types, genes, u, v], [genes, u, v]
                by_u.append(told[-1][1] @ even.float())
                top.append(high[:, 0, 0] + tables[2].sum(0))
            by_u, top = torch.cat(by_u).double(), torch.cat(top).double() + view.growth.costs[g]
            load, asks, apart, law, whole = 0.0, 0.0, 0.5, torch.ones((1, 1), dtype=F64, device=self.dev), 0.0
            if soup:
                says = torch.log((by_u @ view.amounts[:, 0].T if self.guess else torch.einsum("lgu,gu->gl", view.amounts, by_u)).clamp(min=1e-300)).sum(0).view(len(S), len(A)) + prior
                asks = float(S[int(says.argmax()) // len(A)])                  # what the counts ask for, if how genes grow did not hang on it
                says = says.masked_fill((torch.log(S / view.load).abs() > about)[:, None], -math.inf)          # it does: so much is said for amounts near this one only
                i, j = divmod(int(says.argmax()), len(A))
                load, apart, whole = float(S[i]), float(A[j]), float(torch.logsumexp(says.reshape(-1), 0) - says[i, j] + prior[i, j])
                law = view.amounts[i * len(A) + j]
            seen = (law * by_u).sum(1).clamp(min=1e-300)
            each = torch.log(seen) + top
            score = float(each.sum()) + whole + view.growth.cost - 0.5 * float((view.lift ** 2).sum()) / LIFT ** 2 - sum(learning(n, before) for n, before in zip(laws, few))
            weigh = (law / seen[:, None]).float()[:, :, None]                  # [genes, u, 1]: what makes of every gene's likelihoods its chances, together with the law of v
            return dict(score=score - self.paid * soup, load=load, asks=asks, apart=apart, each=each, law=law, by_u=by_u, told=told, even=even, own=own, makes=weights[2], weights=weights, onto=onto, weigh=weigh.split([len(like) for _, like in told]))

        def learned(view: _View, now: dict) -> list[Tensor]:
            """Better laws: how many genes lie at every bump of each."""
            even, sizes = now["even"].float(), (K, len(OWNS), len(EVENS))
            at_v, at_a, none = torch.zeros(len(EVENS), dtype=F64, device=self.dev), torch.zeros(sizes, device=self.dev), torch.zeros(K, dtype=F64, device=self.dev)
            for (M, N, *_), (each, like), weigh in zip(view.tables, now["told"], now["weigh"]):
                joint = like * weigh
                at_v += joint.sum((0, 1))
                q = (joint * even) / each
                at_a += torch.bmm(M.view(K, -1, len(OWNS)).transpose(1, 2), q.view(K, -1, len(EVENS)))
                none += (N * q).sum((1, 2, 3))
            weights = now["weights"]
            made, none = torch.einsum("kvra,kav->kr", view.onto, at_a.double()) * weights[2][:, :1], none * weights[2][:, 1]
            return [weights[0] * (evens @ at_v) + few[0], weights[1] * (made @ owns.T) + few[1], torch.stack([len(g) - none, none], 1) + few[2]]

        def lifted(view: _View, laws: list[Tensor], now: dict) -> tuple[Tensor, list[Tensor]]:
            """A step towards the likeliest lift of every type, all else as it is; and the laws that go with it."""
            tried, step = [], 0.1
            for way in (-step, step):
                change, there = torch.zeros(K, dtype=F64, device=self.dev), asked(view.load, view.lift + way, view.growth.way)
                onto = torch.einsum("kr,kvra->kav", now["own"], there.onto).float()
                for tables, (each, like), weigh in zip(there.tables, now["told"], now["weigh"]):
                    change += torch.log((like * weigh * now["even"].float() * (self._told(tables, onto, now["makes"].float()) / each)).sum((2, 3)).clamp(min=1e-37)).sum(1)
                tried.append(change)
            slope, bend = (tried[1] - tried[0]) / (2 * step) - view.lift / LIFT ** 2, (tried[1] + tried[0]) / step ** 2 - 1 / LIFT ** 2
            lift = view.lift + (slope / -bend.clamp(max=-1 / LIFT ** 2)).clamp(-2 * step, 2 * step)
            shared = float(torch.log((torch.exp(lift) * self.n * self.depth).sum() / (self.n * self.depth).sum()))          # of the average cell, so what all types have of it belongs to the law of v
            return (lift - shared).clamp(-3 * LIFT, 3 * LIFT), moved(laws, self.v * self._made_of(torch.full((1,), shared, dtype=F64, device=self.dev))[0])

        def moved(laws: list[Tensor], to: Tensor) -> list[Tensor]:
            """The same laws, but what was a part v in proportion to depth is so much now, ``to`` [v]."""
            at = (torch.log(to.clamp(min=1e-300) / self.v[1]) / math.log(EVENS[2] / EVENS[1])).clamp(-1, len(EVENS) - 2)
            low = torch.floor(at)
            up, low = at - low, low.long() + 1
            seen = (laws[0] - few[0]).clamp(min=0)                             # steps may be longer than what was seen
            return [_added((len(EVENS) + 1,), torch.cat([low, low + 1]), torch.cat([seen * (1 - up), seen * up]))[:-1] + few[0], *laws[1:]]

        def settled(view: _View, laws: list[Tensor], enough: float, stride: float = 3.0, goal: float = -math.inf) -> tuple[float, _View, list[Tensor], dict]:
            """The likeliest laws for this amount of soup and these lifts: they are learned until two long steps in a row add less than ``enough``, or until twenty more steps like the last would not reach the ``goal``."""
            score, quiet = -math.inf, 0
            for _ in range(rounds):
                found = heard(view, laws)
                if found["score"] < score - 1e-6 * abs(score) and stride > 1:  # too far
                    laws, stride = better, 1.0
                    continue
                more, quiet = found["score"] - score, quiet + (stride > 4) if found["score"] - score < enough else 0
                score, now, here = found["score"], found, laws
                if quiet > 1 or stride > 4 and score + 20 * max(more, 0.0) < goal:
                    break
                better = learned(view, now)
                laws = [b * torch.exp(((stride - 1) * torch.log(b / n)).clamp(-2, 2)) for b, n in zip(better, here)]
                laws, stride = [n * (b.sum(-1, keepdim=True) / n.sum(-1, keepdim=True)) for b, n in zip(better, laws)], min(1.5 * stride, 10.0)
            return score, view, here, now

        def moved_to(here: tuple, load: float, lift: Tensor) -> tuple[float, _View, list[Tensor]]:
            """How likely all is with so much soup and these lifts, and under which laws: the same, or those with which what genes show stays the same."""
            _, view, laws, _ = here
            there = asked(load, lift, view.growth.way)
            return max(((heard(there, way)["score"], there, way) for way in ([laws, moved(laws, (self.v + (view.load - there.load) / self.usual).clamp(min=0))] if soup and there.load != view.load else [laws])), key=lambda one: one[0])

        def steps(here: tuple, enough: float, last: bool) -> Iterator[tuple]:
            """Explanations near this one: with the amount of soup that its tables ask for; with other lifts; with more soup or less, whichever is likelier; and at ``last`` with genes that stray in the other way, and with much less soup, and much more."""
            score, view, laws, now = here
            near = lambda way: settled(*moved_to(here, view.load * math.exp(way), view.lift)[1:], enough, goal=score)
            if soup and abs(math.log(now["asks"] / view.load)) > 0.15:
                yield near(math.log(now["asks"] / view.load))
            lift, others = lifted(view, laws, now)
            yield settled(asked(view.load, lift, view.growth.way), others, enough, goal=score)
            if last:
                yield settled(asked(view.load, view.lift, 1 - view.growth.way), laws, enough, goal=score)
            if soup:                                                           # laws are the best for this amount, so all gets likelier with another as if they were held; but only half as far, or less, as if they follow
                less, more = (moved_to(here, view.load * math.exp(way), view.lift)[0] for way in (-0.1, 0.1))
                slope, bend = (more - less) / 0.2, (more - 2 * score + less) / 0.01
                way = min(max(slope / -bend if bend < 0 else math.copysign(1.0, slope), -0.4), 0.4)
                yield from (near(far * way) for far in (2, 1) if abs(far * way) > 0.05)
                yield from (near(way) for way in (0.4, -0.4, 0.8, -0.8) if last)          # there may be another top

        history, way = [], start["growth"].way if start else 0
        for enough, about in ((5.0, math.inf), (0.2, 0.15 + 1e-6)) if start is None else ((0.2, 0.15 + 1e-6),):          # first roughly, and any amount of soup beside any growth of genes, which have no ways of their own then: likely amounts may lie in a narrow place
            here = settled(asked(load, lift, way), laws, enough, 1.0)
            while here:
                score, view, laws, now = here
                history.append((round(score, 1), round(now["load"], 1), now["apart"], view.growth.way))
                here = next((there for there in steps(here, enough, enough < 1) if there[0] > score + 0.2), None)          # less is not worth another look
            load, lift, way = now["load"], view.lift, view.growth.way
        by_v = torch.cat([(like * weigh).sum(1) for (_, like), weigh in zip(now["told"], now["weigh"])]).double()          # how likely every gene's counts are at every part v
        laws = [n / n.sum(-1, keepdim=True) for n in laws]
        return {name: now[name] for name in ("score", "each", "load", "apart", "law", "by_u")} | dict(laws=laws, even=laws[0] @ evens, own=laws[1] @ owns, makes=laws[2], by_v=by_v, about=view.load, evenly=evenly, lift=view.lift, growth=view.growth, history=history[:2] + history[-2:] + [len(history)])

    def profile(self, found: dict, whole: Tensor) -> tuple[Tensor, float, float]:
        """The soup's likely profile under an explanation, if no empty droplets tell it: a mixture of the types' RNA, ``whole`` [types, genes] (see ``_broken``); how much soup there then is; and what it costs to learn that."""
        own, part = whole / whole.sum(1, keepdim=True), whole.sum(1) / whole.sum()
        breaks, load, paid = _broken(found["by_u"][:, 1:], self._amounts(self.best, found["about"])[:, 1:], own[:, self.best] / self.bulk[self.best], part, found["load"], found["apart"])
        share = torch.softmax(torch.log(part) + breaks, 0) @ own + 1e-3 * self.bulk
        return share / share.sum(), load, paid

    def _pull(self, found: dict) -> Tensor:
        """How the logarithm of an explanation's likelihood changes with every type's count of a gene, and the exponent with which it then follows depth [2, types, genes]."""
        _, step, onto = self._raised(found["lift"])
        onto, makes, pull = torch.einsum("kr,kvra->kav", found["own"], onto).float(), found["makes"].float(), []
        for g, (M, N, _, *slopes) in zip(self._pieces(self.best), self.tables(self.best, found["about"], found["growth"], found["evenly"], True)):          # ``slopes`` of both tables: how they change with the count, and the exponents
            each = self._told((M, self._at(N, step)), onto, makes)
            chance = self._chances(found, g, each).float() / each
            pull.append(torch.stack([(chance * (self._made(M * made, onto, makes) + self._at(N * silent, step) * makes[:, 1:, None, None])).sum((2, 3)) for made, silent in zip(*slopes)]))
        return torch.cat(pull, 2).double()

    def _chances(self, found: dict, g: Tensor, each: Tensor, even: Tensor | None = None) -> Tensor:
        """How likely every pair (u, v) of some genes is under an explanation [genes, u, v]; or with another law of v (``even`` [genes, v])."""
        logs = torch.log(each).sum(0).double()
        both = torch.exp(logs - logs.amax((1, 2), keepdim=True)) * self._law(found, g)[:, :, None] * (found["even"] if even is None else even[:, None])
        return both / both.sum((1, 2), keepdim=True).clamp(min=1e-300)

    def _law(self, found: dict, g: Tensor) -> Tensor:
        """The law of the soup of some genes under an explanation [genes or 1, u]."""
        one = lambda name: torch.full((1,), found[name], dtype=F64, device=self.dev)
        return self.soup_law(g[:1] if self.guess else g, one("load"), one("apart"), found["about"])[0] if found["load"] else torch.ones((1, 1), dtype=F64, device=self.dev)

    def witnesses(self, blocks: Blocks, soup: dict, rival: dict) -> tuple[float, float]:
        """Standard error of the evidence for soup, and how much of it single droplets add that stand out.  Droplets are the witnesses: genes of one droplet stray together, so what the counts of every droplet add to the evidence, all genes at once, is compared with what others as deep add.
        A droplet that is filed under the wrong type may add more than hundreds of others: none says more for soup than one in a thousand would by chance (Huber 1981); what single droplets say against it counts in full."""
        types, g, place = self.types, self.best, self.place
        depth, weight, cell = types._droplets
        part, far, molecules = cell // DEPTH_BINS, torch.log((depth / types.usual).clamp(min=1e-6)), weight * depth
        states, bins = len(types.type_of_part), len(types.type_of_part) * DEPTH_BINS
        middle = (_added((bins,), cell, molecules * far) / _added((bins,), cell, molecules).clamp(min=1e-300)).view(states, DEPTH_BINS)          # log depth of the typical molecule of every bin
        own = _added((types.M,), types.type_of, molecules).clamp(min=1e-300)
        centre = _added((types.M,), types.type_of, molecules * far) / own
        shown = types.by_bin[:, :, g]
        moment = lambda power: _added((types.M, len(g)), types.type_of_part, (shown * middle[..., None] ** power).sum(1))[self.main]
        count = moment(0)
        mean = (moment(1) + centre[self.main][:, None]) / (count + 1)          # and of every gene's in every type
        by_count, by_growth = self._pull(soup) - self._pull(rival)
        by_growth = by_growth / types.excess[self.main][:, None]          # what a molecule adds for every unit of log depth from the mean
        by_count = by_count - by_growth * mean
        where = torch.full((types.G,), -1, dtype=torch.long, device=self.dev).index_put_((g,), torch.arange(len(g), device=self.dev))
        told, usual = torch.zeros((2, len(depth)), dtype=F64, device=self.dev), types.rate[self.main][:, g]
        for row, gene, x in blocks():
            row = row.long()
            k, i = place[types.type_of[row]], where[gene.long()]
            keep = (k >= 0) & (i >= 0)
            row, k, i = row[keep], k[keep], i[keep]
            m = usual[k, i] * types.rel[row]
            x = torch.minimum(x[keep].double(), (ODD_FOLD * m).clamp(min=2)) / (1 + m / types.theta[g[i]])
            told += torch.stack([_added(depth.shape, row, x * by[k, i]) for by in (by_count, by_growth)])
        by_state = lambda v: _added((states,), part, weight * v)
        n = by_state(torch.ones_like(depth)).clamp(min=1e-300)
        off = depth - (by_state(depth) / n)[part]
        left = [v - (by_state(v) / n)[part] - (by_state(v * off) / by_state(off ** 2).clamp(min=1.0))[part] * off for v in told]          # deeper droplets tell more, all alike, in a straight line: their depth is given
        adds = weight * (left[0] + far * left[1])
        bounded, most = adds, float(ndtri(1 - math.exp(-CLAIM)))
        for _ in range(50):
            spread = torch.sqrt(_added((states,), part, bounded ** 2) / (n - 2).clamp(min=0.5))
            bounded = torch.maximum(torch.minimum(adds, most * spread[part]), -most * spread[part])
        return math.sqrt(float((spread ** 2 * n).sum())), float((adds - bounded).sum())

    def _shifted(self, values: Tensor, steps: Tensor) -> Tensor:
        """Values on the grid of parts v above 0 [genes or 1, v], read so many steps further on for every gene [genes, v]."""
        at = (torch.arange(values.shape[1], device=self.dev) + steps[:, None]).clamp(0, values.shape[1] - 1.0001)
        low, values = at.long(), values.expand(len(steps), -1)
        return torch.lerp(values.gather(1, low), values.gather(1, low + 1), at - low)

    def swapped(self, found: dict) -> tuple[Tensor, Tensor, Tensor]:
        """What share of a part v in proportion to depth was swapped in [v > 0], how likely it is that hardly anything else is in it [v > 0], and the law of these parts [v]; v relative to what is expected of the gene (``rarer``).

        What all types show of a gene is taken for the larger of two amounts: what was swapped in, the same share w for all genes up to ``SWAP_KNOWN``, and what all
        cells make of it: the least of what all types make, which differs from gene to gene by ``LEAST`` of its distance from what the average cell holds.  So a gene that
        all cells make says nothing about w, however many there are, and genes that none of them makes lie in a pile around w, sharper than what cells make.
        """
        grid, by_v = self.v[1:], torch.cat([found["by_v"][:, :1], self._shifted(found["by_v"][:, 1:], self.rarer[self.best])], 1)          # ``by_v``: how likely every gene's counts are at every part v
        known, w = (v.reshape(-1, 1) for v in torch.meshgrid(torch.as_tensor(SWAP_KNOWN, dtype=F64, device=self.dev), grid[grid < SWAP_MOST], indexing="ij"))          # all pairs of a width of the pile, and its place
        far, less = lambda centre, width: torch.log(grid / centre) / width, torch.special.ndtr
        bell = lambda z: (lambda p: p / p.sum(1, keepdim=True))(torch.exp(-0.5 * z ** 2))
        z = far(w, known)                                                      # [w, v]
        made = far(grid[:, None], (LEAST * torch.log(grid).abs()).clamp(min=NOTCH)[:, None])          # [bump, v]
        by_swap = bell(z)[:, None] * less(made)                                # [w, bump, v]: what was swapped in is v, and what cells make is less
        both = by_swap + bell(made) * less(z)[:, None]                         # or the other way round
        by_swap, both = by_swap / both.sum(2, keepdim=True), both / both.sum(2, keepdim=True)
        part = torch.minimum(w * torch.exp(known ** 2 / 2) * less(z - known) / less(z).clamp(min=1e-300) / grid, torch.ones_like(grid))          # what share is swapped in on average if it is less than v
        near = torch.nn.functional.pad(0.98 * bell(z), (1, 0), value=0.02)     # nothing but swapped molecules; one gene in fifty has none, as in the soup
        alone, more = (near @ by_v.T), torch.einsum("gv,wjv->wgj", by_v[:, 1:], both)
        few = torch.full(more.shape[::2], 1 / len(made), dtype=F64, device=self.dev)          # as if one gene had been seen before
        some, bumps = torch.full((len(near), 1), 0.5, dtype=F64, device=self.dev), few          # how many genes all cells make, and how much
        for _ in range(100):
            seen = ((1 - some) * alone + some * (more @ bumps[..., None])[..., 0]).clamp(min=1e-300)
            many = ((some / seen)[:, None] @ more)[:, 0] * bumps
            some, bumps = (many.sum(1, keepdim=True) / len(by_v)).clamp(1e-6, 1 - 1e-6), (many + few) / (many + few).sum(1, keepdim=True)
        chance = torch.softmax(torch.log(seen).sum(1) - 0.5 * (torch.log(w[:, 0] / SWAP_CENTRE) / SWAP_SPREAD) ** 2, 0)
        shows, smaller = (some * torch.einsum("wj,wjv->wv", bumps, m) for m in (both, both - by_swap))
        law = (1 - some) * near + torch.nn.functional.pad(shows, (1, 0))
        only = 1 - smaller / law[:, 1:].clamp(min=1e-300)
        chance, take, only, law = (v.view(len(SWAP_KNOWN), -1, *v.shape[1:]) for v in (chance, only + (1 - only) * part, only, law))
        where = torch.cumsum(chance.sum(0), 0)                                 # the typical share w, not the mean: what genes leave open is not made up for by what it could be at most
        i = min(int(torch.searchsorted(where, 0.5)), len(where) - 1)
        at = min(max(i - 0.5 + (0.5 - (float(where[i - 1]) if i else 0.0)) / max(float(chance[:, i].sum()), 1e-300), 0.0), len(where) - 1.0)
        low = min(int(at), len(where) - 2)
        weigh = (chance[:, low:low + 2] + 1e-300) * torch.tensor([1 - at + low, at - low], dtype=F64, device=self.dev) / (chance[:, low:low + 2] + 1e-300).sum(0)
        return tuple(torch.einsum("dw,dwv->v", weigh, v[:, low:low + 2]) for v in (take, only, law))

    def beneath(self, found: dict, exact: bool) -> dict:
        """What lies beneath all genes under an explanation with soup [genes]: ``level``, the soup's molecules in the usual droplet, and how badly they are known, ``wide`` (log units);
        ``swapped``, the share of a droplet's depth that was swapped in; ``alone``, how likely it is that all types show nothing else in proportion to depth, and how much of their own they all show if not, ``little``.
        The typical amounts, not the means: what a gene's counts leave open is not made up for by what it could be at most.  As the gene's own counts say (``exact``), or as its law does.
        If counts are asked also, of every type [types, genes]: how likely it is that it does not make the gene (more than all types do), ``unmade``; that all it shows is foreign, ``silent``; and what share of it is its ``own`` if not."""
        take, only, even = self.swapped(found)
        take, only, even = (torch.nn.functional.pad(self._shifted(v[None], -self.rarer), (1, 0), value=first) for v, first in ((take, 1.0), (only, 1.0), (even[1:], float(even[0]))))          # [genes, v]
        take, even = take * self.v, even / even.sum(1, keepdim=True)
        level, wide = found["load"] * torch.exp(self.off), torch.sqrt(found["apart"] ** 2 + self.vague + 0.1 ** 2)
        besides = (self.v - take).clamp(min=0)
        swapped, alone, little = ((v * even).sum(1) for v in (take, only, besides))
        silent, unmade, own = torch.zeros((3, len(self.n), len(level)), dtype=F64, device=self.dev)
        more, step, onto = self._raised(found["lift"])
        onto, makes, held = torch.einsum("kr,kvra->kav", found["own"], onto).float(), found["makes"].float(), self.types.typical(max(found["about"], 1.0), found["growth"].uneven)[self.main, None, None, None].float()
        all_, shows = torch.arange(len(level), device=self.dev), (self.v * more)[:, None, None].float()          # ``shows``: how much of every part v each type does
        for g, (M, N, _) in zip(self._pieces(all_) if exact else (), self.tables(all_, found["about"], found["growth"], single=True)):
            N = self._at(N, step)
            each = self._told((M, N), onto, makes)
            both, amounts = self._chances(found, g, each, even[g]), self._amounts(g, found["about"])
            q, u, deep = both.float() / each, held * torch.exp(amounts)[None, :, :, None].float(), self.depth_seen[:, g, None, None].float()
            foreign, no = u + take[g][:, None].float() * deep, N * makes[:, 1:, None, None]
            silent[:, g], unmade[:, g] = (q * no * only[g][:, None].float()).sum((2, 3)).double().clamp(0, 1), (q * no).sum((2, 3)).double().clamp(0, 1)
            rest = self._made(M, onto, makes) - foreign * self._made(M / (u + self.a.float() * deep), onto, makes) + no * (1 - foreign / (u + shows * deep).clamp(min=1e-9)).clamp(min=0)
            own[:, g] = ((q * rest).sum((2, 3)).double() / (1 - silent[:, g]).clamp(min=1e-6)).clamp(0, 1)
            swapped[g], alone[g], little[g], chance = *((both.sum(1) * v[g]).sum(1) for v in (take, only, besides)), both.sum(2)
            some, eta = chance[:, 1:].sum(1), amounts[:, 1:]
            mean = (chance[:, 1:] * eta).sum(1) / some.clamp(min=1e-12)
            level[g] = some * torch.exp(mean)
            wide[g] = torch.sqrt(((chance[:, 1:] * eta ** 2).sum(1) / some.clamp(min=1e-12) - mean ** 2).clamp(min=0))
        alone = alone.clamp(max=1)                                             # a sum of chances, which rounding may lift above one
        return dict(level=level * self.bulk, wide=wide, swapped=swapped * self.bulk, alone=alone, little=little * self.bulk / (1 - alone).clamp(min=1e-6), silent=silent, unmade=unmade, own=own)

    def _inherited(self, told: Tensor, kin: Tensor, share: float | Tensor = 0.0) -> Tensor:
        """How likely it is that a state (or type) does not make some genes, given how much its counts speak for that (log likelihood) and how likely it is that its type (or nearest kin) does not, ``kin``.

        As far as the state's droplets are its type's, ``share``, it is as its type.  In the rest it may differ: how often it is silent then if its type is, or though it is not, all genes say together.
        """
        like, often, free = torch.exp(told.clamp(-60, 60)), told.new_tensor([0.5, 0.5]), 1 - share          # if its kin makes the gene, or not
        kin, same = torch.stack([1 - kin, kin]), told.new_tensor([0.0, 1.0])[:, None] * share
        for _ in range(51):
            silent, makes = kin * like * free * often[:, None], kin * free * (1 - often[:, None])
            whole = (silent + makes + kin * (same * like + (share - same))).sum(0)
            often = ((silent / whole).sum(1) + 1) / (((silent + makes) / whole).sum(1) + 2)          # as if one gene of each kind had been seen before
        return (silent + kin * like * same).sum(0) / whole                     # both with the same ``often``: a chance, never above one

    def judge(self, types: _Types, found: dict, under: dict, of: Tensor, amount: Tensor, more: Tensor, before: tuple[Tensor, Tensor] | None = None) -> tuple[Tensor, Tensor, Tensor]:
        """For every type (or state) and gene: the chance that all it shows is foreign, the rate of its own RNA if not, and the chance that it does not make the gene, more than all types do.  ``under``: what lies beneath (see ``beneath``); ``of``: the main type whose laws hold for it; ``amount`` of soup, relative to the usual droplet, and how many times ``more`` it makes of what all types make a little of; ``before``: that last chance as its type tells it, which has heard the state's droplets already, as far as they are its own: (chance [states, genes], share of the type's droplets [states])."""
        unmade, own = torch.ones((types.M, types.G), dtype=F64, device=self.dev), torch.zeros((types.M, types.G), dtype=F64, device=self.dev)
        mixture, exact, alone = self.types.mixing(max(found["load"], 1.0), found["growth"].uneven).float(), 1 / SOUP_SPREAD ** 2, under["alone"]
        for c in torch.nonzero(types.n > 0)[:, 0].tolist():
            k, y, n, deep = int(of[c]), types.seen[c], types.n_seen[c], types.depth_seen[c]
            soup, swapped, little = amount[c] * under["level"], deep * under["swapped"], more[c] * deep * under["little"]
            g = torch.nonzero((y > 0) | (n * (soup + swapped) >= 0.1))[:, 0]
            y, foreign, little, n, deep, free = (v[g][:, None] for v in (y, (soup + swapped).clamp(min=1e-12), little, n, deep, 1 - alone))
            beneath, wide = foreign + free * little, torch.expm1(under["wide"][g]).clamp(max=1)[:, None]          # what it shows of a gene that it does not make
            part = soup[g][:, None] / beneath
            law = lambda m, size: torch.lgamma(y + size) - torch.lgamma(size) - torch.lgamma(y + 1) + y * torch.log(m / (size + m)) - size * torch.log1p(m / size)
            none = law(n * beneath, 1 / (SOUP_SPREAD ** 2 + (wide * part) ** 2))[:, 0]
            rest = self.made[k] * deep * self.bulk[g][:, None]
            made = law(n * (beneath + rest), torch.full_like(beneath, exact)) + torch.log(found["own"][k] + 1e-300)
            kin = found["makes"][k, 1].expand(len(g)) if before is None else before[0][c, g]          # how likely it is that its type does not make the gene
            if before is None and int(self.place[c]) >= 0:
                i = int(self.place[c])
                growth, follows = found["growth"], lambda pace, spread: (lambda var: -(TAIL + 1) / 2 * torch.log1p((self.exponent[i, g] - pace) ** 2 / (var * TAIL)) - 0.5 * torch.log(var))(self.error[i, g] + spread ** 2)
                none, made = none + follows(growth.pace[i] * self._read(mixture[c][None], (torch.log(part[:, 0])[None] / -STEP).float())[0] + growth.alike[g] * (1 - part[:, 0]), growth.loose[i] * growth.unruly[g]), made + follows(growth.pace[i] * float(mixture[c, -1]) + growth.alike[g] + growth.lean[i] * self.others(self.rate[i, g]), growth.stray[i] * growth.unruly[g])[:, None]
            unmade[c, g] = self._inherited((none - torch.logsumexp(made, 1)) * (1 if before is None else 1 - before[1][c]), kin, 0.0 if before is None else before[1][c])
            makes = (torch.softmax(made, 1) * (rest + free * little) / (beneath + rest)).sum(1)
            own[c, g] = types.rate[c, g] * (unmade[c, g] * (free * little / (foreign + little))[:, 0] + (1 - unmade[c, g]) * makes) / (1 - unmade[c, g] * alone[g]).clamp(min=1e-6)
        return unmade * alone, own, unmade


# --------------------------------------------------------------------------- single droplets
SHARES = np.exp(np.linspace(math.log(0.004), math.log(0.8), 11))       # share of a droplet that a second lineage may hold
AMOUNTS = np.exp(np.linspace(math.log(0.25), math.log(4.0), 25))       # foreign RNA in a droplet, relative to what is expected of it
DOUBLET = 0.1                   # a droplet of which a second lineage holds this share counts half when types are asked about foreign RNA


def _makers(types: _Types, main: list[int]) -> tuple[Tensor, Tensor]:
    """Highest rate of every gene among these types, per droplet and per molecule of the droplet (one standard deviation on the safe side)."""
    rate = types.rate[main] * (1 - 1 / torch.sqrt(types.seen[main].clamp(min=1.0)))
    return rate.max(0).values, (rate / types.depth[main][:, None]).max(0).values


def _second_lineages(blocks: Blocks, types: _Types, lineage: Tensor, profile: Tensor, top: Tensor, depth: Tensor, level: Tensor, exchange: Tensor, unmade: Tensor, rest: Tensor, expected: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """RNA of a second lineage in single droplets: a second cell, a cell between two states, a cell filed under the wrong type.

    Judged on the genes the droplet's type does not make (at the soup's level, or e^PROOF times below another type), all
    together: do they show what the type's droplets show, more or less of all foreign RNA, or on top of it m molecules with the
    profile of another type?  Second lineages of which fewer than PROOF molecules would be seen cannot be told from none.
    ``types``: groups of droplets that are alike, types or states; ``profile``: what a molecule is in every lineage that may be the second [lineages, genes], ``lineage`` that which the type belongs to, or -1 [types], and ``top`` what a molecule is at most in any [genes].
    ``unmade``: how likely it is that a type does not make a gene; ``rest``: what every type shows besides the soup (``level``) and the molecules swapped in (``exchange`` [types, genes], per molecule of the droplet).
    Returns per droplet the chance of a second lineage, its molecules by type, and how much foreign RNA it holds, relative to others of its type as deep.
    """
    dev, n = types.device, len(depth)
    K, F, A = len(profile), len(SHARES), len(AMOUNTS)
    per_molecule = types.rate / types.depth[:, None].clamp(min=1e-12)
    unmade = torch.where(per_molecule <= math.exp(-PROOF) * top, torch.ones_like(unmade), (2 * unmade - 1).clamp(min=0))          # as much as it is likelier that the type does not make the gene than that it does
    profile = profile.float()
    all_foreign = (unmade @ level)[types.type_of] * expected + (unmade * exchange).sum(1)[types.type_of] * depth
    weight = types._droplets[1]                                                # genes count as silent the more surely the less of them a type happens to show: its droplets are compared with what it shows, not with what is expected of it
    thought = _added((types.M,), types.type_of, weight * all_foreign) / types.n.clamp(min=1e-12)
    ratio = torch.where(types.many >= ENOUGH, ((unmade * (types.rate - rest)).sum(1) / thought.clamp(min=1e-12)).clamp(0.25, 4), torch.ones_like(thought))[types.type_of]
    all_foreign = all_foreign * ratio
    second_total = (unmade.float() @ profile.T).double()[types.type_of]
    share = torch.as_tensor(SHARES, dtype=torch.float32, device=dev)
    amount = torch.as_tensor(AMOUNTS, dtype=torch.float32, device=dev)

    step = CHUNK // 10 * 12 // max(K, 12)                                      # if there are more lineages, as many fewer counts at once: the result is the same
    score = torch.zeros((n, A + K * F), dtype=F64, device=dev)
    for row, gene, x in blocks():
        for a in range(0, len(x), step):
            r, g, y = row[a:a + step], gene[a:a + step], x[a:a + step]
            keep = unmade[types.type_of[r], g] > 0
            r, g, y = r[keep], g[keep], y[keep].double()
            c = types.type_of[r]
            foreign = (level[g] * expected[r] + exchange[c, g] * depth[r]) * ratio[r]
            m = (foreign + rest[c, g] * types.rel[r]).clamp(min=1e-9)
            th, e = types.theta[g], types.odd[c, g]
            usual = torch.exp(torch.lgamma(y + th) - torch.lgamma(th) - torch.lgamma(y + 1) + y * torch.log(m / (th + m)) - th * torch.log1p(m / th))
            start = (ODD_FOLD * m).clamp(min=1.5)
            stray = (e * torch.where(y > start, start / y ** 2, torch.zeros_like(y))).float()[:, None]
            usual = ((1 - e) * usual).float()[:, None]
            more = (profile[:, g].T[:, :, None] * (share[None] * depth[r].float()[:, None])[:, None]).reshape(len(r), K * F)
            more = torch.cat([foreign.float()[:, None] * (amount[None] - 1), more], 1)
            m, y, th = m.float()[:, None], y.float()[:, None], th.float()[:, None]
            gain = y * torch.log1p(more / m) - (y + th) * torch.log1p(more / (th + m))
            gain = torch.log((usual * torch.exp(gain.clamp(max=60)) + stray + 1e-30) / (usual + stray + 1e-30)) + more
            if len(r):
                part = slice(int(r.min()), int(r.max()) + 1)
                score[part] += _added(score[part].shape, r - part.start, gain.double() * unmade[c, g][:, None])
    droplets, own, each = [slice(a, a + step) for a in range(0, n, step)], lineage[types.type_of], []
    for q in droplets:
        extra = (second_total[q, :, None] * (share.double()[None] * depth[q, None])[:, None]).reshape(-1, K * F)
        score[q] -= torch.cat([all_foreign[q, None] * (amount.double()[None] - 1), extra], 1)
        visible = extra >= PROOF
        visible &= (own[q, None] != torch.arange(K, device=dev)).repeat_interleave(F, 1)          # another lineage, not more of its own
        score[q, A:] = torch.where(visible, score[q, A:], torch.full_like(extra, -math.inf))
        each.append(-torch.log(visible.sum(1).clamp(min=1).double())[:, None])

    usual_amount = _bell(torch.log(amount.double()), 0.3)
    prior, two = usual_amount, 0.1
    informed = all_foreign >= PROOF
    for _ in range(20):
        found, amounts = [], 10 * usual_amount                                 # as if ten droplets had been seen before
        for q, one in zip(droplets, each):
            p = torch.softmax(torch.cat([score[q, :A] + torch.log(prior) + math.log(1 - two), score[q, A:] + math.log(two) + one], 1), 1)
            chance = p[:, A:].sum(1)
            amounts = amounts + p[:, :A][informed[q]].sum(0)
            found.append((chance, (p[:, A:].reshape(-1, K, F) * share.double()).sum(2) * depth[q, None] / chance[:, None].clamp(min=1e-12), (p[:, :A] * amount.double()).sum(1)))
        chance, molecules, held = (torch.cat(v) for v in zip(*found))
        two = min(max(float(chance.mean()), 1e-4), 0.9)
        prior = amounts / amounts.sum()
    return chance, molecules, held + chance


# --------------------------------------------------------------------------- one sample
def _fit_sample(blocks: Blocks, lineage: Tensor, state: Tensor, weight: Tensor, depth: Tensor, theta: Tensor, empties: Tensor | None, counted: float = math.inf) -> dict:
    """Everything that is known about the foreign RNA of one sample.  blocks: (droplet, gene, molecules); ``counted``: evidence that these are counts of molecules.

    Returned are the explanations that have to be believed (``fits``, each with its ``chance``), and what they say together; ``foreign``, the share of swapped molecules
    for every type that judges the soup, ``evidence``, ``n_types`` and ``history`` tell how it was found, for whoever looks.
    """
    dev, G, M = depth.device, len(theta), int(lineage.max()) + 1
    counted_as = lambda w: w / _added((M,), lineage, w).clamp(max=1)[lineage]          # a type of doublets only is still a type: it counts as one droplet
    weight, say = counted_as(weight), counted_as(_say(weight))
    S = int(state.max()) + 1
    parent, count = torch.zeros(S, dtype=torch.long, device=dev).index_put_((state,), lineage), torch.zeros(S * G, dtype=F64, device=dev)          # every state lies in one type
    for row, gene, x in blocks():
        count += _added((S * G,), state[row] * G + gene, weight[row] * x)
    count, n = count.view(S, G), _added((S,), state, weight)
    many = _added((M,), lineage, weight * depth) ** 2 / _added((M,), lineage, weight * depth ** 2).clamp(min=1e-12)          # droplets in which the RNA of every type effectively lies
    kind = _kinds(_added((M, G), parent, count), many, theta)
    lineage, parent, M = kind[lineage], kind[parent], int(kind.max()) + 1          # for the soup, types that only a few genes tell apart are one
    part = torch.unique(_parts(count, n, parent)[state], return_inverse=True)[1]
    size = _sizes(blocks, lineage, _added((M, G), parent, count), weight, depth, theta)
    types = _Types(blocks, lineage, part, say, size, M, theta)
    main = [int(c) for c in torch.argsort(-types.n) if types.many[c] >= ENOUGH and bool((types.Y[c] > 0).any())]
    if not main:
        warnings.warn(f"A sample of {len(depth)} droplets holds no cell type whose RNA lies in {ENOUGH} of them: its ambient RNA is judged on the largest type alone and may be missed.", UserWarning, stacklevel=4)
        main = [int(types.Y.sum(1).argmax())]
    bulk = types.Y.sum(0) + 1e-3 / G
    bulk = bulk / bulk.sum()
    whole = _added((M, G), parent, count) + bulk                               # all RNA, also that of the few droplets that stand out in a gene, which are left out of what is typical: when cells broke it went into the soup
    share = whole.sum(0) / whole.sum()
    guess, share = share, share if empties is None else _soup_profile(*empties[:2], share)
    seen = None if empties is None else empties[0] ** 2 / torch.maximum(empties[1], empties[0]).clamp(min=1e-9)          # independent looks at every gene
    plenty = math.exp(float(empties[2].sum() / empties[0].sum())) if empties is not None and bool(empties[1].any()) else 0.0

    better = lambda *found: max(found, key=lambda one: one["score"])

    def explain(types: _Types, genes: int, before: tuple[dict, dict] | None = None) -> tuple[list[dict], tuple[dict, dict]]:
        """Foreign RNA in these types, and which droplets hold a second lineage: all explanations that have to be believed; and what was found with soup, and without."""
        ground, chance, gain = _Ground(types, main, bulk, share, seen, plenty, genes), 1.0, math.inf
        nearest = torch.as_tensor(_alikeness(types.rate / types.depth.clamp(min=1e-300)[:, None])[:, main].argmax(1), device=dev)
        nearest[main] = torch.arange(len(main), device=dev)
        soup, none = (ground.fit(way, start) for way, start in zip((True, False), before or (None, None)))
        if before is None and plenty == 0:                                     # little soup may explain the counts as well as nothing does, and a search that begins there ends there: another begins with much
            soup = better(soup, ground.fit(True, first=0.3))
        if not ground.guess:                                                   # the empty droplets given may be those of other samples, or not hold what the cells' droplets do: what all cells hold is asked of the same genes, and what makes the counts likelier is believed
            cells = _Ground(types, main, bulk, guess, None, plenty, ground.best)
            other = cells.fit(True, (before or (None,))[0])
            if other["score"] > soup["score"]:
                ground, soup = cells, other
        while True:                                                            # laws may settle in more than one way: either explanation starts from where the other ended, too, until neither gains by it
            other = ground.fit(False, soup)
            none, again = better(none, other), ground.fit(True, none | dict(load=soup["load"])) if none["score"] > other["score"] + 1 else soup
            if again["score"] < soup["score"] + 1:
                break
            soup = again
        if before is not None:
            rival = better(none, ground.fit(True, soup, True))                 # the rival of soup is the same in all but one thing: it is in proportion to depth
            (error, apart), told = ground.witnesses(blocks, soup, rival), soup["each"] - rival["each"]
            gain, errors = soup["score"] - rival["score"] - max(apart, 0.0) + min(counted, 0.0), (error, math.sqrt(len(told)) * float(told.std(correction=0)))
            sure = gain - float(ndtri(1 - math.exp(-CLAIM))) * max(errors)     # droplets and genes are witnesses that may be wrong (Vuong 1989)
            chance = max(math.tanh((sure - CLAIM) / 2), 0.0)
            soup["history"] += [("none", none["history"][-1]), dict(gain=round(gain, 1), apart=round(apart, 1), over_none=round(soup["score"] - none["score"], 1), rival=round(rival["load"], 1), error_droplets=round(errors[0], 1), error_genes=round(errors[1], 1), sure=round(sure, 1), chance=round(chance, 3), lift=[soup["lift"].round(decimals=2).tolist(), none["lift"].round(decimals=2).tolist()], silent=soup["makes"][:, 1].round(decimals=2).tolist())]
        if before is not None and ground.guess and chance > 0:              # there is soup: which cells broke?  Whether there is any does not rest on it, for a profile that is free to choose explains own RNA, too
            profile, load, paid = ground.profile(soup, whole[main])
            if paid:
                mixed = _Ground(types, main, bulk, profile, seen, plenty, ground.best, paid)          # the same genes are asked: scores can be compared
                other = mixed.fit(True, soup | dict(load=load))
                if other["score"] > soup["score"]:
                    ground, soup = mixed, other | dict(history=soup["history"] + [("mixed", other["history"][-2], round(paid, 1))])
        under = ground.beneath(soup, before is not None)
        load, level, more = float(under["level"].sum()), under["level"], torch.ones(M, dtype=F64, device=dev).index_put_((ground.main,), torch.exp(soup["lift"]))
        silent, own, unmade = ground.judge(types, soup, under, nearest, types.typical(max(load, 1.0), soup["growth"].uneven), more)
        if before is not None:
            silent[main], own[main], unmade[main] = under["silent"], under["own"] * types.rate[main], under["unmade"]
        rest, exchange, expected = (1 - silent) * own, under["swapped"].expand(M, -1), types.expected(load, soup["growth"].uneven)
        profile, top = rest[main] / types.depth[main][:, None], _makers(types, main)[1]
        second, molecules, factor = _second_lineages(blocks, types, ground.place, profile, top, depth, level, exchange, unmade, rest, expected)
        soup["history"] += [dict(aside=round(float(second.mean()), 3), factor=[round(float(v), 2) for v in torch.quantile(factor, torch.tensor([0.1, 0.5, 0.9], dtype=F64, device=dev))])]
        held = second * (molecules.sum(1) / depth).clamp(max=1) ** 2
        fit = dict(aside=held / (held / second.clamp(min=1e-12) + DOUBLET ** 2), chance=chance, load=soup["load"], soup=load, uneven=soup["growth"].uneven, swapped=float(under["swapped"].sum()), level=level, exchange=exchange, silent=silent, own=own, unmade=unmade, second=second, molecules=molecules,
                   amount=factor * expected, swaps=factor * depth, profile=profile, top=top, place=ground.place, gain=gain,
                   judged=lambda states, before, amount: ground.judge(states, soup, under, nearest[parent], amount, more[parent], before))
        nothing = fit | dict(chance=1 - chance, load=0.0, soup=0.0, swapped=0.0, level=0 * level, exchange=0 * exchange)
        return [f for f in (fit, nothing) if f["chance"] > 1e-3], (soup, none)

    average = lambda name: sum(fit["chance"] * fit[name] for fit in fits) / sum(fit["chance"] for fit in fits)
    fits, found = explain(types, ROUGH_GENES)
    types = _Types(blocks, lineage, part, counted_as(_say(weight * (1 - average("aside"))).clamp(min=1e-6)), size, M, theta)          # droplets that hold two lineages are set aside
    fits, found = explain(types, SEARCH_GENES, found)

    # what the droplet's own state makes (states are finer than the types that agreed on the soup)
    states = _Types(blocks, state, state, (weight * (1 - average("aside"))).clamp(min=1e-6), size, S, theta)
    for fit in fits:
        if fit["load"] == 0:
            fit |= dict(silent=torch.zeros((S, G), dtype=F64, device=dev), own=states.rate, exchange=torch.zeros((S, G), dtype=F64, device=dev))
            continue
        amount = _added((S,), state, weight * types.expected(fit["soup"], fit["uneven"])) / _added((S,), state, weight).clamp(min=1e-12)
        fit["silent"], fit["own"], unmade = fit["judged"](states, (fit["unmade"][parent], (states.n / types.n[parent].clamp(min=1e-12)).clamp(max=1)), amount)
        fit["exchange"], expected = fit["exchange"][parent], types.expected(fit["soup"], fit["uneven"])
        fit["second"], fit["molecules"], factor = _second_lineages(blocks, states, fit["place"][parent], fit["profile"], fit["top"], depth, fit["level"], fit["exchange"], unmade, (1 - fit["silent"]) * fit["own"], expected)
        fit["amount"], fit["swaps"] = factor * expected, factor * depth
    needed = ("chance", "load", "swapped", "level", "exchange", "silent", "own", "second", "molecules", "amount", "swaps", "profile")
    return dict(fits=[{name: fit[name] for name in needed} for fit in fits], odd=states.odd, rel=states.rel, state=state, theta=theta, depth=depth, chance=sum(fit["chance"] for fit in fits if fit["load"] > 0), level=average("level"), load=average("soup"), swap_share=average("swapped"),
                soup=sum(fit["chance"] * (fit["soup"] * fit["amount"] + fit["exchange"].sum(1)[state] * fit["swaps"]) for fit in fits), foreign=[average("swapped")] * len(main), evidence=[fits[0]["gain"]], n_types=M, history=found[0]["history"])


def _sizes(blocks: Blocks, type_of: Tensor, count: Tensor, weight: Tensor, depth: Tensor, theta: Tensor) -> Tensor:
    """Size of every droplet in molecules: the likeliest, given what its type shows (``count`` [types, genes]), not just how many were counted.

    One molecule of a gene of which m are expected tells 1 / (1 + m / theta) of what one of a gene without noise of its own does.  With these weights the
    size owes as much to every gene as it tells, so all genes follow it alike; the bare depth would follow the noisiest genes, and all others would seem to lag behind, as soup does.
    """
    p = count / count.sum(1, keepdim=True).clamp(min=1e-12)
    log_depth = torch.log(depth.clamp(min=1.0))
    nodes = torch.linspace(float(log_depth.min()), float(log_depth.max()) + 1e-6, 64, dtype=F64, device=depth.device)          # depths (log) at which it is known how much of a type is heard
    heard = torch.stack([(p / (1 + d * p / theta)).sum(1) for d in torch.exp(nodes)])
    at = ((log_depth - nodes[0]) / (nodes[1] - nodes[0])).clamp(0, len(nodes) - 1.001)
    low = at.long()
    told = torch.zeros_like(depth)
    for row, gene, x in blocks():
        told += _added(told.shape, row, x / (1 + depth[row] * p[type_of[row], gene] / theta[gene]))
    size = told / torch.lerp(heard[low, type_of], heard[low + 1, type_of], at - low).clamp(min=1e-12)
    total = lambda v: _added((len(p),), type_of, weight * v)
    return (size * (total(depth) / total(size).clamp(min=1e-12))[type_of]).clamp(min=1.0)


def _say(single: Tensor) -> Tensor:
    """How much of a say about the soup droplets have, each given how likely it is a single cell: as much as that, and where two cells are likelier than one, less by these odds.  Such droplets are deep, and a few of them would else outweigh hundreds of cells."""
    return single * (single / (1 - single).clamp(min=1e-9)).clamp(max=1)


def _parts(count: Tensor, n: Tensor, type_of: Tensor) -> Tensor:
    """The part of its type to which every state belongs [states], given counts [states, genes] and droplets: it is asked inside parts how genes grow with depth.  States that no more than a FEW things tell apart are one part: how much there is of all RNA that another type clearly makes, and the share of single genes in it, and in the rest.  States made by the amount of soup, or of one gene, hold about the same share of it: it would seem to grow with depth like own RNA."""
    count, n, part = count.clone(), n.clone().clamp(min=1e-12), torch.arange(len(count), device=count.device)

    def apart(a: Tensor, others: Tensor, top: Tensor) -> Tensor:
        """How many things, effectively, tell a state from others: by what each adds to the log likelihood that they differ, without what chance does."""
        x, y = count[a].expand(len(others), -1), count[others]
        foreign = torch.maximum(x / n[a], y / n[others][:, None]) <= math.exp(-WITNESS) * top
        differ = lambda *states: sum(torch.special.xlogy(z, z / z.sum(1, keepdim=True).clamp(min=1e-300)) * sign for z, sign in zip((*states, sum(states)), (1, 1, -1)))
        tells = torch.cat([differ(x * foreign, y * foreign) + differ(x * ~foreign, y * ~foreign), differ(*(torch.stack([(z * foreign).sum(1), (z * ~foreign).sum(1)], 1) for z in (x, y))).sum(1, keepdim=True)], 1)
        tells = (tells - 0.5).clamp(min=0)
        return tells.sum(1) ** 2 / (tells ** 2).sum(1).clamp(min=1e-300)

    rate = ((count - torch.sqrt(count)) / n[:, None]).clamp(min=0)             # one standard deviation on the safe side
    for t in torch.unique(type_of):
        mine = torch.nonzero(type_of == t)[:, 0]
        top = torch.where((type_of == t)[:, None], 0.0, rate).amax(0)          # what a state of another type makes
        things = torch.stack([apart(a, mine, top) for a in mine]).fill_diagonal_(math.inf)
        while float(things.min()) <= FEW:
            i, j = sorted(divmod(int(things.argmin()), len(mine)))
            count[mine[i]] += count[mine[j]]
            n[mine[i]] += n[mine[j]]
            part[part == mine[j]] = mine[i].clone()
            things[j], things[:, j] = math.inf, math.inf
            left = torch.isfinite(things[i])
            left[i] = False
            things[i, left] = things[left, i] = apart(mine[i], mine[left], top)
    return part


def _kinds(count: Tensor, many: Tensor, theta: Tensor) -> Tensor:
    """The kind of cell to which every type belongs [types], given its counts [types, genes] and in how many droplets they effectively lie: types are of one kind if they do not differ any more without the FEW genes that tell them apart best.

    They differ as types do (see ``_merge_from_counts_matrix``): by ``DIFFER`` more than droplets of one type would.  Cells that hold more or less of one gene's RNA hold about
    as many molecules of all others, however deep they are.  As types of their own they would show all of these as if they were soup.
    Types that lie in too few droplets to be heard about the soup are not heard through another one either, unless together they are enough: a few deep droplets would bring much of the RNA of a type of shallow ones.
    """
    M, kind = len(count), torch.arange(len(count), device=count.device)
    count, many = count.clone(), many.clone().clamp(min=1.0)[:, None]

    def apart(a: int, others: Tensor) -> Tensor:
        """How much farther this type lies from others than it would if they were of one kind."""
        x, y = count[a].expand(len(others), -1), count[others]
        split = lambda x, y: (lambda p, q: 0.5 * (torch.special.xlogy(p, 2 * p / (p + q).clamp(min=1e-300)) + torch.special.xlogy(q, 2 * q / (p + q).clamp(min=1e-300))))(x / x.sum(1, keepdim=True).clamp(min=1e-12), y / y.sum(1, keepdim=True).clamp(min=1e-12))
        seen = (x + y >= 5).scatter_(1, split(x, y).topk(min(FEW, x.shape[1]), 1).indices, False)          # but for the few that differ most: when one gene makes up much of a cell, the shares of all others follow it
        x, y = x * seen, y * seen
        chance = sum((1 + z / k / theta) / z.sum(1, keepdim=True).clamp(min=1.0) for z, k in ((x, many[a]), (y, many[others]))) / 8
        more = (split(x, y) - chance) * seen                                   # what every gene adds, beyond what droplets of one type would
        far = more.sum(1).clamp(min=0) ** 2 / (more ** 2).sum(1).clamp(min=1e-300) - FEW          # so many genes, effectively, tell them apart: soup makes all differences smaller, but not fewer
        return far.masked_fill((many[a] >= ENOUGH) != (many[others, 0] >= ENOUGH), math.inf).cpu()

    far, left = torch.full((M, M), math.inf, dtype=F64), torch.arange(M)
    for a in range(1, M):
        far[a, :a] = far[:a, a] = apart(a, torch.arange(a))
    while float(far.min()) < 0:
        b, a = sorted(divmod(int(far.argmin()), M))
        count[b] += count[a]
        many[b] += many[a]
        kind[kind == a] = b
        far[a], far[:, a], left = math.inf, math.inf, left[left != a]
        others = left[left != b]
        if len(others):
            far[b, others] = far[others, b] = apart(b, others)
    return torch.unique(kind, return_inverse=True)[1]


def _own_share(F: dict, row: Tensor, gene: Tensor, x: Tensor, with_second: bool) -> Tensor:
    """Expected share of a count that belongs to the cell (or cells) of its droplet, if there is soup."""
    c, th = F["state"][row], F["theta"][gene]
    foreign = (F["amount"][row] * F["level"][gene] + F["swaps"][row] * F["exchange"][c, gene]).clamp(min=1e-12)
    silent, own, odd = F["silent"][c, gene], F["own"][c, gene] * F["rel"][row], F["odd"][c, gene]
    more = (F["molecules"][row] * F["profile"][:, gene].T).sum(1) if with_second else torch.zeros_like(x)
    const = torch.lgamma(x + th) - torch.lgamma(th) - torch.lgamma(x + 1)
    seen = lambda m: torch.exp(const + x * torch.log(m / (th + m)) - th * torch.log1p(m / th))
    start = (ODD_FOLD * (foreign + (1 - silent) * own)).clamp(min=1.5)
    stray = odd * torch.where(x > start, start / x ** 2, torch.zeros_like(x))
    not_made = (1 - odd) * silent * seen(foreign + more)
    made = (1 - odd) * (1 - silent) * seen(foreign + own + more)
    cells = own * (th + x) / (th + foreign + own + more) + more                # the cell's own rate, given what it shows
    kept = not_made * more / (foreign + more) + made * cells / (cells + foreign) + stray * (1 - foreign / x).clamp(min=0)
    return kept / (not_made + made + stray + 1e-300)


def _clean(F: dict, row: Tensor, gene: Tensor, x: Tensor) -> Tensor:
    """Share of every count that stays, on average over the explanations that have to be believed."""
    total, all_ = torch.zeros_like(x), sum(fit["chance"] for fit in F["fits"])
    for fit in F["fits"]:
        keep = torch.ones_like(x)
        if fit["load"] > 0 or fit["swapped"] > 0:
            keep, w = _own_share(F | fit, row, gene, x, False), fit["second"][row]
            two = torch.nonzero(w > 1e-3)[:, 0]
            keep[two] = (1 - w[two]) * keep[two] + w[two] * _own_share(F | fit, row[two], gene[two], x[two], True)
        total += fit["chance"] / all_ * keep
    return total


# --------------------------------------------------------------------------- cell types: micro-states merged where their profiles agree
def _merge_from_counts_matrix(Y_mg_f64: torch.Tensor, state_idx: torch.Tensor, M: int, variance: torch.Tensor | None = None) -> tuple[torch.Tensor, int]:
    """Cached O(M^2 * G) merge via exact unequal-depth harmonic JSD null + 0.025 nats floor.

    ``variance`` [M, G] of these counts, if droplets may differ by more than chance: the null then expects of two states that are alike as much as their own droplets make.
    """
    device = state_idx.device
    g_tot = Y_mg_f64.sum(dim=0)
    act_g = torch.nonzero(g_tot >= 5.0, as_tuple=False).squeeze(-1)
    if act_g.numel() == 0:
        return torch.zeros_like(state_idx), 1
    Y_sub = Y_mg_f64[:, act_g].cpu().numpy().astype(np.float64)
    totals = Y_sub.sum(axis=1)
    active = [m for m in range(M) if totals[m] > 1.0]
    if len(active) <= 1:
        return torch.zeros_like(state_idx), 1

    groups = [[m] for m in active]
    g_counts = [Y_sub[m].copy() for m in active]
    n_g = len(groups)
    V = None if variance is None else variance[:, act_g].cpu().numpy().astype(np.float64)[active]

    def null(c: np.ndarray, v: np.ndarray, seen: np.ndarray | slice = slice(None)) -> float:
        """What a state adds to eight times the JSD of two that are alike: its mean, and three standard deviations."""
        each = np.maximum(np.divide(v[seen], c[seen], out=np.ones_like(c[seen]), where=c[seen] > 0), 1.0) / max(float(c.sum()), 1.0)
        return float(each.sum() + 3.0 * math.sqrt(2.0 * float(each @ each)))

    def excess_jsd(c1: np.ndarray, c2: np.ndarray, *v: np.ndarray) -> float:
        L1 = float(c1.sum())
        L2 = float(c2.sum())
        p1 = (c1 + 1e-6) / (L1 + 1e-6 * len(c1))
        p2 = (c2 + 1e-6) / (L2 + 1e-6 * len(c2))
        mid = 0.5 * (p1 + p2)
        d = float(0.5 * (np.sum(p1 * np.log(p1 / mid)) + np.sum(p2 * np.log(p2 / mid))))
        df = max(float(np.sum((c1 + c2) >= 5.0)) - 1.0, 1.0)
        # Exact finite-sample null for equal-weight JSD at unequal cluster depths L1, L2:
        #   E[JSD] = (df / 8) * (1/L1 + 1/L2),  SD[JSD] = (sqrt(2*df) / 8) * (1/L1 + 1/L2)
        harm = (1.0 / max(L1, 1.0) + 1.0 / max(L2, 1.0)) / 8.0
        jsd_null = (null(c1, v[0], c1 + c2 >= 5.0) + null(c2, v[1], c1 + c2 >= 5.0)) / 8.0 if v else (df + 3.0 * math.sqrt(2.0 * df)) * harm
        return d if d < (jsd_null + DIFFER) else float("inf")

    # Certified single-GEMM Hellinger lower bound JSD(p, q) >= log(2) * (1 - <sqrt(p), sqrt(q)>)
    # with exact binary64 forward-error envelope: evaluates exact JSD lazily ONLY for candidate pairs
    # that could win the minimum or touch a merge threshold (exact identical merges & tie-breaking).
    g_len = Y_sub.shape[1]
    C = np.stack(g_counts, axis=0)
    L_arr = C.sum(axis=1)
    P_arr = (C + 1e-6) / (L_arr[:, None] + 1e-6 * g_len)
    R_arr = np.sqrt(P_arr)
    f64 = np.finfo(np.float64)
    cost = (g_len + f64.nmant + 1) * f64.eps
    delta_env = 2.0 * (1.0 + math.log(2.0) + 1.0 / math.e) * cost / (1.0 - cost)
    max_df = max(float(g_len) - 1.0, 1.0)
    max_coeff = (max_df + 3.0 * math.sqrt(2.0 * max_df)) / 8.0

    lb_mat = math.log(2.0) * np.maximum(0.0, 1.0 - (R_arr @ R_arr.T)) - delta_env
    np.fill_diagonal(lb_mat, np.inf)
    ex_mat = lb_mat.copy()
    exact_flag = np.zeros((n_g, n_g), dtype=bool)
    np.fill_diagonal(exact_flag, True)
    inv_L = 1.0 / np.maximum(L_arr, 1.0)
    most = max_coeff * inv_L if V is None else np.array([null(c, v) / 8.0 for c, v in zip(C, V)])
    max_cut = most[:, None] + most[None, :] + DIFFER
    impossible = lb_mat >= max_cut
    ex_mat[impossible] = np.inf
    exact_flag[impossible] = True

    alive = np.ones(n_g, dtype=bool)
    n_alive = n_g
    while n_alive > 1:
        while True:
            flat_idx = int(np.argmin(ex_mat))
            i, j = divmod(flat_idx, n_g)
            best_ex = float(ex_mat[i, j])
            if (not math.isfinite(best_ex)) or not (alive[i] and alive[j]) or i == j:
                best_ex = float("inf")
                break
            if exact_flag[i, j]:
                break
            v = excess_jsd(C[i], C[j]) if V is None else excess_jsd(C[i], C[j], V[i], V[j])
            ex_mat[i, j] = ex_mat[j, i] = v
            exact_flag[i, j] = exact_flag[j, i] = True
        if not math.isfinite(best_ex):
            break
        if i > j:
            i, j = j, i
        groups[i] = groups[i] + groups[j]
        C[i] = C[i] + C[j]
        L_arr[i] = float(C[i].sum())
        P_arr[i] = (C[i] + 1e-6) / (L_arr[i] + 1e-6 * g_len)
        R_arr[i] = np.sqrt(P_arr[i])
        inv_L[i] = 1.0 / max(L_arr[i], 1.0)
        if V is not None:
            V[i] = V[i] + V[j]
        most[i] = max_coeff * inv_L[i] if V is None else null(C[i], V[i]) / 8.0
        alive[j] = False
        n_alive -= 1
        ex_mat[j, :] = ex_mat[:, j] = np.inf
        exact_flag[j, :] = exact_flag[:, j] = True
        lb_row = math.log(2.0) * np.maximum(0.0, 1.0 - (R_arr @ R_arr[i])) - delta_env
        cut_row = most[i] + most + DIFFER
        imp_row = (~alive) | (lb_row >= cut_row)
        imp_row[i] = True
        lb_row[imp_row] = np.inf
        ex_mat[i, :] = ex_mat[:, i] = lb_row
        exact_flag[i, :] = exact_flag[:, i] = imp_row

    map_arr = np.zeros(M, dtype=np.int64)
    new_id = 0
    for idx_g in range(n_g):
        if alive[idx_g]:
            for m in groups[idx_g]:
                map_arr[m] = new_id
            new_id += 1
    map_t = torch.as_tensor(map_arr, dtype=torch.long, device=device)
    return map_t[state_idx], new_id


def _shard_sum(row: Tensor, values: Tensor, scale: Tensor, destination: Tensor,
               columns: Tensor | None = None, states: Tensor | None = None,
               weights: Tensor | None = None):
    """Accumulate one complete CPU shard in the exact units of ``_added``.

    Only one intermediate, the de-amplified count, has shard length. All
    terms in the shard see the *same* unit, even across split rows. Reduce
    the quantized integers first and convert back to double only once.
    """
    if not len(values):
        return
    terms = values.to(dtype=F64, copy=True)
    for i in range(0, len(row), CHUNK):
        q = slice(i, i + CHUNK)
        terms[q].div_(scale.index_select(0, row[q]))
        if weights is not None:
            terms[q].mul_(weights.index_select(0, row[q]))
    unit = _unit(torch.stack(torch.aminmax(terms)), len(terms))
    sums = torch.zeros_like(destination, dtype=torch.long).flatten()
    for i in range(0, len(row), CHUNK):
        q = slice(i, i + CHUNK)
        index = row[q].long() if states is None else (
            states.index_select(0, row[q]) * destination.shape[1] + columns[q].long()
        )
        sums.scatter_add_(0, index, terms[q].div_(unit).round_().long())
    destination.add_(sums.view_as(destination).double() * unit)


def _blocks_of(mat: RowBlockMatrix, phi_cell: Tensor) -> Iterator[tuple[Tensor, Tensor, Tensor]]:
    """All counts, in molecules: (droplet, gene, molecules)."""
    for r0, _, row, gene, x in mat.iter_blocks():
        for i in range(0, row.numel(), CHUNK):
            r = row[i:i + CHUNK].long() + r0
            yield r, gene[i:i + CHUNK].long(), x[i:i + CHUNK].double() / phi_cell[r].double()


def _scatter(blocks: Blocks, state: Tensor, M: int, G: int) -> tuple[Tensor, Tensor, Tensor]:
    """Counts of every state [M, G], their variance as its droplets tell it, and the share of a state's RNA that its typical molecule finds in its droplet [M].

    Every droplet is compared with what the others of its state lead one to expect, given its depth (jackknife); one that holds more than all others together, with their sum.
    """
    count, depth = torch.zeros(M * G, dtype=F64, device=state.device), torch.zeros(len(state), dtype=F64, device=state.device)
    for row, gene, x in blocks():
        count += _added(count.shape, state[row] * G + gene, x)
        depth += _added(depth.shape, row, x)
    held = _added((M,), state, depth)
    part = depth / torch.maximum(held[state] - depth, depth).clamp(min=1e-12)  # of what the others show, a droplet is expected to show so much
    near, far = torch.zeros((2, M * G), dtype=F64, device=state.device)
    for row, gene, x in blocks():
        more = x * (1 + part[row])
        near += _added(near.shape, state[row] * G + gene, more * part[row])
        far += _added(far.shape, state[row] * G + gene, more ** 2)
    variance = _added((M,), state, part ** 2)[:, None] * count.view(M, G) ** 2 + (far - 2 * count * near).view(M, G)
    return count.view(M, G), variance.clamp(min=0), _added((M,), state, depth ** 2) / held.clamp(min=1e-12) ** 2


def _noise(blocks: Blocks, state: Tensor, M: int, theta: Tensor) -> Tensor:
    """Size of the negative binomial with which own RNA differs from droplet to droplet [genes]: ``theta``, whose estimate ends at one, or less if the droplets of a state differ by more."""
    count, variance, single = _scatter(blocks, state, M, len(theta))
    return torch.minimum(theta, 1 / ((variance - count).sum(0) / (count ** 2 * single[:, None]).sum(0).clamp(min=1e-12)).clamp(min=1e-3))


def merge_states_by_chi2_jsd(
    mat_or_row,
    col_or_phi,
    val_or_state,
    state_or_sw,
    sw_or_M,
    M_or_G: int,
    G: int | None = None,
):
    """Merge micro-states via cached O(M^2*G) exact unequal-depth harmonic JSD null + 0.025 nats floor: a lineage of its own is what differs from others by more than its own droplets do.

    Supports both RowBlockMatrix (streamed, float64) and legacy COO tensor arguments.
    """
    if isinstance(mat_or_row, RowBlockMatrix):
        mat: RowBlockMatrix = mat_or_row
        phi_cell: torch.Tensor = col_or_phi
        state_idx: torch.Tensor = val_or_state
        singlet_w: torch.Tensor = state_or_sw
        M = int(sw_or_M)
        G_use = int(M_or_G)
        Y_mg = torch.zeros((M, G_use), dtype=torch.float64, device=mat.device)
        for r0, r1, rl, cl, vl in mat.iter_blocks():
            if rl.numel() == 0:
                continue
            if mat.device.type == "cpu":
                _shard_sum(rl, vl, phi_cell[r0:r1].double(), Y_mg, cl,
                           state_idx[r0:r1], singlet_w[r0:r1].double())
                continue
            r_g = rl.long() + r0
            ve = (vl.double() / phi_cell[r_g].double()) * singlet_w[r_g].double()
            Y_mg += _added((M * G_use,), state_idx[r_g] * G_use + cl.long(), ve).view(M, G_use)
        return _merge_from_counts_matrix(Y_mg, state_idx, M, _scatter(lambda: _blocks_of(mat, phi_cell), state_idx, M, G_use)[1])

    row, col, val_eff, state_idx, singlet_w = mat_or_row, col_or_phi, val_or_state, state_or_sw, sw_or_M
    M = int(M_or_G)
    assert G is not None
    device = val_eff.device
    nnz = row.numel()
    chunk = 16_000_000
    Y_mg = torch.zeros((M, G), dtype=torch.float64, device=device)
    for s0 in range(0, nnz, chunk):
        e0 = min(nnz, s0 + chunk)
        r_s = row[s0:e0].long()
        c_s = col[s0:e0].long()
        Y_mg += _added((M * G,), state_idx[r_s] * G + c_s, val_eff[s0:e0].double() * singlet_w[r_s].double()).view(M, G)
    return _merge_from_counts_matrix(Y_mg, state_idx, M)


SHARED = 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 0.9          # grid of the share of RNA of all cells together in a droplet, when droplets are sorted; the lowest is not nothing: what the few droplets of a state have not shown yet, it may still make


def _sparse(start: Tensor, column: Tensor, value: Tensor, width: int) -> Tensor:
    """A sparse matrix, row by row."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)                           # torch says once that such matrices are new to it
        return torch.sparse_csr_tensor(start, column, value, (len(start) - 1, width))


def sorted_droplets(mat: RowBlockMatrix, phi_cell: Tensor, state: Tensor, theta: Tensor, empties: np.ndarray | list[np.ndarray | None] | None = None) -> Tensor:
    """Every droplet in the state that explains its counts best.  States and droplets take turns until hardly any droplet moves.

    States are made in an embedding in which shallow droplets lie near the middle, whatever they hold.  They would form states of
    droplets of all types, which look like soup.  So a droplet may show soup besides the RNA of its state, but only as much as soup brings: the
    same number of molecules into every droplet, whatever its depth.  How many, all droplets say together.  What the soup is made of, ``empties``
    tell (see ``summarise_empties``), or else it is taken for RNA of all cells together.
    A deep droplet that lies between two types is no mixture of one of them and soup.

    What a state makes is as sure as its counts: the profile of T molecules is mixed with that of the soup in a share k / (T + k) (a Dirichlet
    prior).  k is one number, too, and also the one with which all droplets are predicted best, each from the others of its state.

    A count of which m are expected weighs 1 / (1 + m / ``theta``): own RNA differs from droplet to droplet by more than counting, that of
    some genes a lot, and droplets that show much of such genes by chance make no state.
    """
    G, W = mat.n_vars, torch.tensor(SHARED, dtype=torch.float32, device=mat.device)
    state = torch.unique(state, return_inverse=True)[1]
    N, M, K, before = len(state), int(state.max()) + 1, len(W), 1.0
    one = torch.ones((), device=mat.device)

    def tiles() -> Iterator[tuple[slice, Tensor, Tensor, Tensor, Tensor]]:
        """Droplets that are handled at once: which, where their counts begin, and droplet, gene and molecules of every count."""
        for r0, r1, row, gene, x in mat.iter_blocks():
            start, a = torch.nn.functional.pad(torch.cumsum(torch.bincount(row.long(), minlength=r1 - r0), 0), (1, 0)), 0
            while a < r1 - r0:
                b = max(a + 1, min(r1 - r0, a + 8 * CHUNK // (K * M), int(torch.searchsorted(start, start[a] + CHUNK, right=True)) - 1))
                i = slice(int(start[a]), int(start[b]))
                rows = row[i].long() - a
                yield slice(r0 + a, r0 + b), start[a:b + 1] - start[a], rows, gene[i].long(), x[i].double() / phi_cell[rows + (r0 + a)].double()
                a = b

    def tally(state: Tensor) -> Tensor:
        """Counts of every state [states, genes]."""
        counts = torch.zeros(M * G, dtype=F64, device=mat.device)
        for i, _, row, gene, y in tiles():
            counts += _added((M * G,), state[i][row] * G + gene, y)
        return counts.view(M, G)

    counts, depth = tally(state), torch.cat([_added((i.stop - i.start,), row, y) for i, _, row, _, y in tiles()]).clamp(min=1)
    common = (counts.sum(0) / counts.sum()).clamp(min=1e-300)
    doubt = common / _noise(lambda: _blocks_of(mat, phi_cell), state, M, theta.double()).clamp(min=0.1)          # by how much more than its mean a count varies, for every molecule in the droplet
    known = [one[:2] for one in (() if empties is None else empties) if one is not None]
    if known:
        common = _soup_profile(*torch.as_tensor(np.sum(known, 0), dtype=F64, device=mat.device), common).clamp(min=1e-300)
    nodes = torch.linspace(float(depth.min().log()), float(depth.max().log()) + 1e-6, 64, dtype=F64, device=mat.device)          # depths (log) at which it is known how much of a state is heard
    place = ((depth.log() - nodes[0]) / (nodes[1] - nodes[0])).clamp(0, len(nodes) - 1.001)
    heard, soups = 1 / (1 + nodes.exp()[:, None] * doubt), W.double() * depth.median()          # ``soups``: molecules of it in every droplet
    pairs = [(i, j) for i in range(K) for j in range(K)]                       # of a number of soup molecules, and one of prior ones: at first any, then those that differ from the best in one of the two
    while True:
        total, best, gain = counts.sum(1).clamp(min=1e-300), [], 0.0
        prior = W.double() / (1 - W.double()) * total[counts.sum(1) > 0].median()
        usual = total / torch.bincount(state, minlength=M).clamp(min=1)        # depth of the average droplet of a state: the soup in it is part of the state's profile
        excess = heard @ (counts / total[:, None] - common).T                  # [nodes, states]: how much more a state makes of what is heard than all cells together
        logs = torch.log(torch.lerp((counts / total[:, None] / common).float()[None], one, W[:, None, None])).view(-1, G).T.contiguous()          # [genes, shares * states]
        for i, start, row, gene, y in tiles():
            own, d, at = state[i], depth[i], place[i].long()
            says = (y / (1 + d[row] * doubt[gene])).float()
            fits = (_sparse(start, gene, says, G) @ logs).view(len(d), K, M)
            rest = ((counts[own[row], gene] - y) / ((total[own] - d)[row].clamp(min=1e-9) * common[gene])).clamp(min=0).float()          # no droplet speaks for its own state
            fits.scatter_(2, own[:, None, None].expand(-1, K, 1), _added((len(d), K), row, says[:, None] * torch.log(torch.lerp(rest[:, None], one, W))).float()[..., None])
            fits -= ((1 - W)[None, :, None] * (d[:, None] * torch.lerp(excess[at], excess[at + 1], (place[i] - at)[:, None])).float()[:, None])          # what a state makes and the droplet does not show speaks against it
            fits, most = fits.permute(1, 0, 2), []
            others = (total[None] - d[:, None] * torch.nn.functional.one_hot(own, M)).clamp(min=1e-9)          # molecules that tell the profile of every state
            for i, j in pairs:
                share = 1 - (1 - (soups[i] * (1 / d[:, None] - 1 / usual) / (1 - soups[i] / usual).clamp(min=0.01)).clamp(0, 1)) * others / (others + prior[j])          # [droplets, states]: RNA of all cells beyond what is in the counts of the state
                share = share.clamp(float(W[0]), float(W[-1])).float()
                low = (torch.searchsorted(W, share.contiguous(), right=True) - 1).clamp(0, K - 2)
                most.append(torch.lerp(fits.gather(0, low[None])[0], fits.gather(0, low[None] + 1)[0], ((share - W[low]) / (W[low + 1] - W[low])).clamp(0, 1)).masked_fill(counts.sum(1) == 0, -math.inf).max(1))
            best.append(torch.stack([m.indices for m in most]))
            gain = gain + torch.stack([m.values.double().sum() for m in most])
        top = int(torch.argmax(gain))
        best, (soup, firm) = torch.cat(best, 1)[top], pairs[top]
        pairs = [(i, j) for i in range(K) for j in range(K) if i == soup or j == firm]
        moved, state = float((best != state).double().mean()), best
        if moved < 0.01 or moved >= before:
            return torch.unique(state, return_inverse=True)[1]
        counts, before = tally(state), moved


# --------------------------------------------------------------------------- all samples
def _copies(counts: Iterator[Tensor]) -> int:
    """How many copies of every molecule were counted at least: the greatest common divisor of all counts; 1 if they are not whole."""
    found = 0
    for x in counts:
        if bool((x == 1).any()) or bool((x != x.round()).any()):
            return 1
        found = int(np.gcd.reduce(torch.unique(x).long().cpu().numpy(), initial=found))
    return max(found, 1)


class _CleanCSR:
    """Emit the retained nonzeros directly, in shard and row order.

    An in-memory sparse input gives an upper bound on the number of
    survivors. Use it once, rather than storing one CSR matrix per shard
    plus their concatenation. Drop unused trailing capacity at the end.
    """
    def __init__(self, mat, genes, active):
        self.shape = (mat.n_obs, genes)
        self.ptr = np.zeros(mat.n_obs + 1, dtype=np.int64)
        self.data = np.empty(mat.total_nnz, dtype=np.float32)
        dtype = np.int64 if max(*self.shape, mat.total_nnz) > np.iinfo(np.int32).max else np.int32
        self.col = np.empty(mat.total_nnz, dtype=dtype)
        self.active = active.astype(dtype, copy=False)

    def write(self, start, end, row, gene, counts):
        keep = counts > 0
        if keep.all():
            size = len(counts)
            keep = slice(None)
        else:
            size = int(keep.sum())
        first = int(self.ptr[start])
        part = slice(first, first + size)
        self.data[part] = counts[keep]
        self.col[part] = self.active[gene[keep]]
        ends = np.arange(1, end - start + 1, dtype=row.dtype)
        self.ptr[start + 1:end + 1] = first + np.searchsorted(row[keep], ends)

    def finish(self):
        size = int(self.ptr[-1])
        self.data.resize(size)
        self.col.resize(size)
        return sp.csr_matrix((self.data, self.col, self.ptr), shape=self.shape)


def remove_ambient_rna(
    mat: RowBlockMatrix,
    phi_cell: Tensor,
    state_idx: Tensor,
    singlet_w: Tensor,
    sample_starts: np.ndarray,
    theta_g: Tensor,
    M: int,
    G_full: int,
    active_idx_np: np.ndarray,
    empties: np.ndarray | list[np.ndarray | None] | None = None,
    materialize_clean: bool = True,
) -> dict:
    """Expected native counts of every droplet, sample by sample (each capture channel has its own soup).

    ``empties``: [samples, 3, genes] summaries of the empty droplets (``summarise_empties``), or None, also for single samples.
    """
    device, N, S, G = mat.device, mat.n_obs, len(sample_starts) - 1, mat.n_vars
    lineage, n_lineages = merge_states_by_chi2_jsd(mat, phi_cell, state_idx, torch.ones_like(singlet_w), M, G)
    theta = _noise(lambda: _blocks_of(mat, phi_cell), state_idx, M, theta_g.double()).clamp(0.1, 1e3)
    removed_share, soup_molecules, endo_molecules = (torch.zeros(N, dtype=torch.float32, device=device) for _ in range(3))
    profile = torch.full((S, G), 1.0 / max(G, 1), dtype=torch.float32, device=device)          # where there is no soup, no gene is preferred
    chance = np.zeros(S)
    parts: list[sp.csr_matrix] = []
    output = (_CleanCSR(mat, G_full, active_idx_np)
              if materialize_clean and mat.total_nnz >= 0 else None)

    def keep_block(r0: int, r1: int, row: Tensor, gene: Tensor, kept: Tensor) -> None:
        keep = kept > 0
        r_np, g_np, x_np = (v[keep].cpu().numpy() for v in (row, gene, kept))
        if output is not None:
            output.write(r0, r1, r_np, g_np, x_np)
        else:
            indptr = np.r_[0, np.cumsum(np.bincount(r_np, minlength=r1 - r0))]
            parts.append(sp.csr_matrix((x_np, active_idx_np[g_np].astype(np.int32), indptr), shape=(r1 - r0, G_full)))

    def clean_sample(s: int, store: Callable[..., None]) -> dict | None:
        """What is found in one sample; its cleaned counts go to ``store`` block by block."""
        a, b = int(sample_starts[s]), int(sample_starts[s + 1])
        if b == a:
            return None
        phi = phi_cell[a:b].double().clamp(min=_copies(x for *_, x in mat.iter_row_range(a, b)))

        def blocks() -> Iterator[tuple[Tensor, Tensor, Tensor]]:
            for r0, _, row, gene, x in mat.iter_row_range(a, b):
                for i in range(0, row.numel(), CHUNK):
                    r = row[i:i + CHUNK].long() + (r0 - a)
                    yield r, gene[i:i + CHUNK].long(), x[i:i + CHUNK].double() / phi[r]

        depth, left, fit = torch.zeros(b - a, dtype=F64, device=device), torch.zeros(b - a, dtype=F64, device=device), None
        for row, _, x in blocks():
            depth += _added((b - a,), row, x)
        if bool((depth > 0).any()):
            _, state = torch.unique(state_idx[a:b], return_inverse=True)
            _, line = torch.unique(lineage[a:b], return_inverse=True)
            given = None if empties is None or empties[s] is None else torch.as_tensor(np.array(empties[s]), dtype=F64, device=device)
            counted = _molecules(((row, gene, x * phi[row]) for row, gene, x in blocks()), line, int(line.max()) + 1, G)
            if counted < 0:
                warnings.warn(f"The values of a sample of {b - a} droplets differ less from droplet to droplet than counts of molecules can: ambient evidence is penalized accordingly.", UserWarning, stacklevel=5)
            fit = _fit_sample(blocks, line, state, singlet_w[a:b].double().clamp(min=1e-4), depth.clamp(min=1.0), theta, given, counted)
        for r0, r1, row, gene, x in mat.iter_row_range(a, b):
            kept = x.clone()
            for i in range(0, row.numel() * (fit is not None), CHUNK):
                q = slice(i, i + CHUNK)
                rows = row[q].long() + (r0 - a)
                kept[q] = (x[q].double() * _clean(fit, rows, gene[q].long(), x[q].double() / phi[rows])).float()
            if device.type == "cpu":
                local = slice(r0 - a, r1 - a)
                _shard_sum(row, kept, phi[local], left[local])
            else:
                rows = row.long() + (r0 - a)
                left += _added((b - a,), rows, kept.double() / phi[rows])
            if materialize_clean:
                store(r0, r1, row, gene, kept)
        found = dict(removed=(1 - left / depth.clamp(min=1e-300)).clamp(0, 1).float() * (depth > 0))
        if fit is not None:
            soup = torch.where(depth > 0, fit["soup"], torch.zeros_like(fit["soup"])).float()
            found |= dict(chance=fit["chance"], soup=soup, endo=(depth - soup.double()).clamp(min=0.0).float())
            if float(fit["level"].sum()) > 0:
                found["profile"] = (fit["level"] / fit["level"].sum()).float()
        release_memory(device)
        return found

    def apart(s: int) -> tuple[dict | None, list]:
        """``clean_sample`` for a process of its own, which hands over everything as numpy arrays."""
        blocks: list = []

        def hold(r0: int, r1: int, row: Tensor, gene: Tensor, kept: Tensor) -> None:
            keep = kept > 0
            blocks.append((r0, r1, row[keep].numpy(), gene[keep].numpy(), kept[keep].numpy()))

        found = clean_sample(s, hold)
        return found and {k: v.numpy() if isinstance(v, Tensor) else v for k, v in found.items()}, blocks

    side_by_side = sample_workers(S, mat) > 1
    for s, (found, blocks) in enumerate(map_samples(apart if side_by_side else lambda s: (clean_sample(s, keep_block), []), S, mat)):
        for r0, r1, *counts in blocks:
            keep_block(r0, r1, *map(torch.from_numpy, counts))
        if found is None:
            continue
        rows = slice(int(sample_starts[s]), int(sample_starts[s + 1]))
        removed_share[rows] = torch.as_tensor(found["removed"], device=device)
        if "chance" in found:
            chance[s] = found["chance"]
            soup_molecules[rows] = torch.as_tensor(found["soup"], device=device)
            endo_molecules[rows] = torch.as_tensor(found["endo"], device=device)
        if "profile" in found:
            profile[s] = torch.as_tensor(found["profile"], device=device)
    clean = None
    if output is not None:
        clean = output.finish()
    elif materialize_clean:
        clean = sp.vstack(parts, format="csr") if parts else sp.csr_matrix((N, G_full), dtype=np.float32)
    tot64 = soup_molecules.double() + endo_molecules.double()
    est_share = torch.where(
        tot64 > 0.0,
        (soup_molecules.double() / tot64.clamp(min=1.0)).clamp(0.0, 1.0),
        torch.zeros_like(tot64),
    ).float()
    return {
        "X_clean": clean,
        "ambient_fraction": removed_share,
        "estimated_ambient_fraction": est_share,
        "a": soup_molecules,
        "s": endo_molecules,
        "p_amb": profile,
        "soup_chance": chance,
        "M_lin": n_lineages,
    }


def empties_from_profile(profile: np.ndarray | Tensor, samples: int) -> np.ndarray:
    """A given soup profile [genes] or [samples, genes] in the form of ``summarise_empties`` [samples, 3, genes], at the precision of 100,000 molecules.  Squares of 0 say that nothing was counted."""
    p = np.atleast_2d(profile.detach().cpu().numpy() if isinstance(profile, Tensor) else np.asarray(profile)).astype(np.float64)
    p = np.broadcast_to(p / np.maximum(p.sum(1, keepdims=True), 1e-300) * 1e5, (samples, p.shape[1]))
    return np.stack([p, 0 * p, 0 * p], 1)


def decontaminate_ambient_spike_slab_streamed(
    mat: RowBlockMatrix,
    phi_cell: Tensor,
    state_idx: Tensor,
    singlet_w: Tensor,
    sample_starts: np.ndarray,
    L_eff: Tensor,
    theta_g: Tensor,
    M: int,
    S: int,
    G_act: int,
    G_full: int,
    active_idx_np: np.ndarray,
    empty_profile: np.ndarray | Tensor | None = None,
    materialize_clean: bool = True,
    empties: np.ndarray | list[np.ndarray | None] | None = None,
) -> dict:
    """Backward-compatible entry point delegating to ``remove_ambient_rna``."""
    del L_eff, G_act
    if empties is None and empty_profile is not None:
        empties = empties_from_profile(empty_profile, S)
    return remove_ambient_rna(
        mat, phi_cell, state_idx, singlet_w, sample_starts, theta_g, M, G_full, active_idx_np,
        empties=empties, materialize_clean=materialize_clean,
    )


def decontaminate_ambient_spike_slab(
    row: Tensor,
    col: Tensor,
    val_eff: Tensor,
    state_idx: Tensor,
    singlet_w: Tensor,
    sample_idx: Tensor,
    L_eff: Tensor,
    theta_g: Tensor,
    M: int,
    B: int,
    G: int,
    empty_profile: np.ndarray | Tensor | None = None,
    materialize_clean: bool = True,
) -> dict:
    """Backward-compatible COO entry point delegating to ``remove_ambient_rna``."""
    device = val_eff.device
    N = int(state_idx.shape[0])
    X_csr = sp.csr_matrix(
        (val_eff.detach().cpu().numpy().astype(np.float32), (row.detach().cpu().numpy(), col.detach().cpu().numpy())),
        shape=(N, G),
    )
    s_np = sample_idx.detach().cpu().numpy().astype(np.int64)
    order = np.argsort(s_np, kind="stable")
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(N)
    counts = np.bincount(s_np, minlength=B)
    starts = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    mat = RowBlockMatrix(X_csr, device=device, row_order=order)
    ord_t = torch.as_tensor(order, dtype=torch.long, device=device)
    inv_t = torch.as_tensor(inv_order, dtype=torch.long, device=device)
    res = decontaminate_ambient_spike_slab_streamed(
        mat,
        torch.ones(N, dtype=torch.float32, device=device),
        state_idx[ord_t],
        singlet_w[ord_t],
        starts,
        L_eff[ord_t],
        theta_g,
        M,
        B,
        G,
        G,
        np.arange(G, dtype=np.int64),
        empty_profile=empty_profile,
        materialize_clean=materialize_clean,
    )
    res["ambient_fraction"] = res["ambient_fraction"][inv_t]
    if "estimated_ambient_fraction" in res:
        res["estimated_ambient_fraction"] = res["estimated_ambient_fraction"][inv_t]
    res["a"] = res["a"][inv_t]
    res["s"] = res["s"][inv_t]
    if res["X_clean"] is not None:
        res["X_clean"] = res["X_clean"][inv_order].tocsr()
        r_np = np.array(row.detach().cpu().numpy(), dtype=np.int64, copy=True)
        c_np = np.array(col.detach().cpu().numpy(), dtype=np.int64, copy=True)
        res["x_cell_nz"] = torch.as_tensor(
            np.asarray(res["X_clean"][r_np, c_np]).ravel(), dtype=torch.float32, device=device
        )
    return res
