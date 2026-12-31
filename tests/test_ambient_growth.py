"""States of droplets, tissues without cell types, and what the empty droplets say: ambient RNA."""
import anndata as ad
import numpy as np
import scipy.sparse as sp
import torch

import meniscus._ambient as amb
from meniscus import Meniscus
from meniscus._matrix import RowBlockMatrix

CPU = torch.device("cpu")
EVENLY = torch.full((400,), 1e6)                # genes that differ from droplet to droplet by counting alone


def _types(rng, types=3, genes=400, own=60):
    P = rng.gamma(2.0, 1.0, (1, genes)).repeat(types, 0)
    for c in range(types):
        P[c, c * own:(c + 1) * own] *= 12.0
    return P / P.sum(1, keepdims=True)


def _shallow_together(seed=0, n=900):
    """Droplets of three types; the shallow ones of all types were put into one state."""
    rng = np.random.default_rng(seed)
    P, c = _types(rng), np.arange(n) % 3
    depth = rng.lognormal(np.log(1500.0), 0.8, n)
    X = sp.csr_matrix(rng.poisson(depth[:, None] * P[c]).astype(np.float32))
    return X, c, np.where(depth < np.quantile(depth, 0.3), 3, c)


def _purity(state, c):
    return sum(np.bincount(c[state == s]).max() for s in np.unique(state)) / len(c)


def test_shallow_droplets_leave_the_state_that_holds_all_types():
    X, c, state = _shallow_together()
    assert _purity(state, c) < 0.85
    found = amb.sorted_droplets(RowBlockMatrix(X, device=CPU), torch.ones(len(c)), torch.as_tensor(state), EVENLY).numpy()
    assert _purity(found, c) > 0.97


def test_sorting_does_not_depend_on_the_order_of_droplets():
    X, c, state = _shallow_together(1)
    order = np.random.default_rng(2).permutation(len(c))
    one = amb.sorted_droplets(RowBlockMatrix(X, device=CPU), torch.ones(len(c)), torch.as_tensor(state), EVENLY).numpy()
    two = amb.sorted_droplets(RowBlockMatrix(X[order], device=CPU), torch.ones(len(c)), torch.as_tensor(state[order]), EVENLY).numpy()
    np.testing.assert_array_equal(one[order], two)


def test_a_state_of_empty_rows_takes_no_droplets():
    X, c, state = _shallow_together(3)
    X, state = sp.vstack([sp.csr_matrix((5, X.shape[1]), dtype=np.float32), X], format="csr"), np.r_[np.full(5, 4), state]
    found = amb.sorted_droplets(RowBlockMatrix(X, device=CPU), torch.ones(len(state)), torch.as_tensor(state), EVENLY).numpy()
    assert _purity(found[5:], c) > 0.97


def test_one_kind_of_cell_is_not_cut_by_its_soup():
    """Shallow droplets hold a larger share of soup.  If droplets were put together by that, none of them could tell that soup does not follow the depth."""
    rng, n = np.random.default_rng(91), 800
    own = np.r_[np.full(200, 1 / 200), np.zeros(200)]
    soup, depth = 0.5 * own + 0.5 * own[::-1], 1000.0 * rng.lognormal(0.0, 0.35, n)
    X = sp.csr_matrix(rng.poisson(depth[:, None] * own + 150.0 * soup).astype(np.float32))
    share = np.asarray(X[:, 200:].sum(1) / X.sum(1)).ravel()
    state = np.searchsorted(np.quantile(share, [0.2, 0.4, 0.6, 0.8]), share)
    between = lambda state: 1 - sum(np.log(depth[state == s]).var() * (state == s).mean() for s in np.unique(state)) / np.log(depth).var()
    assert between(state) > 0.2
    found = amb.sorted_droplets(RowBlockMatrix(X, device=CPU), torch.ones(n), torch.as_tensor(state), EVENLY, amb.empties_from_profile(soup, 1)).numpy()
    assert between(found) < 0.05


def test_nothing_is_removed_from_cells_without_types_and_without_soup():
    """Cells spread over a plane of states: cut into types, neighbours share much RNA, which is no soup."""
    rng, n, genes = np.random.default_rng(40), 600, 500
    base = np.log(rng.lognormal(-1.5, 0.8, genes))
    M = base + sum(np.outer(rng.beta(1, 1, n), rng.normal(0, 1.0, genes)) for _ in range(2))
    P = np.exp(M)
    P /= P.sum(1, keepdims=True)
    depth = np.exp(rng.normal(np.log(5000.0), 0.45, n)).clip(200, 40000)
    X = sp.csr_matrix(rng.poisson(rng.gamma(5.0, depth[:, None] * P / 5.0)).astype(np.float32))
    for given in (dict(), dict(empty_profile=np.asarray(X.sum(0)).ravel())):
        clean = Meniscus(device="cpu", seed=0).fit_transform(X, **given)["X_clean"]
        assert abs(clean.sum() / X.sum() - 1) < 1e-6


def test_molecules_spilled_together_count_once_in_the_soup():
    genes = 60
    even = np.tile((np.arange(genes) % 3 + 1.0).astype(np.float32), (100, 1))
    spilled = even.copy()
    spilled[:2, 0] = 150.0
    shares = []
    for X in (even, spilled):
        m = RowBlockMatrix(sp.csr_matrix(X), device=CPU)
        count, squares, deep = amb.summarise_empties(lambda: ((r.long(), g.long(), x) for _, _, r, g, x in m.iter_blocks()), genes, CPU)
        np.testing.assert_allclose(count, X.sum(0))
        np.testing.assert_allclose(squares, (X ** 2).sum(0))
        np.testing.assert_allclose(deep, X.sum(0) * np.log(np.median(X.sum(1))))          # half of all molecules lie in deeper droplets
        bulk = torch.as_tensor(even.sum(0) / even.sum(), dtype=torch.float64)
        shares.append(float(amb._soup_profile(torch.as_tensor(count), torch.as_tensor(squares), bulk)[0]))
    raw = spilled[:, 0].sum() / spilled.sum()
    assert shares[1] < shares[0] + 0.3 * (raw - shares[0])


def _with_broken_cells(soup, seed=5, n=1500, genes=1200, types=10, markers=30, rare=0.06, uneven=0.25):
    """Droplets of ten types, all of about the same depth, beside soup that is nearly all of two genes, each of which one rare type makes: red cells and plasma cells broke.  The amount of soup differs from droplet to droplet by a quarter."""
    rng = np.random.default_rng(seed)
    P, shared = np.zeros((types, genes)), 2 + markers * types
    P[:, shared:] = rng.gamma(2.0, 1.0, genes - shared)                        # genes of all types
    P *= 0.8 / P.sum(1, keepdims=True)
    for c in range(types):
        P[c, 2 + markers * c:2 + markers * (c + 1)] = 0.2 / markers            # and of one
    for c in range(2):
        P[c] *= 0.5
        P[c, c] = 0.5
    broken = (0.45 * P[0] + 0.45 * P[1] + 0.1 * P[2:].mean(0)) * rng.lognormal(0.0, 0.5, genes)          # what is lost from broken cells differs from that of the cells, gene by gene
    c = rng.choice(types, n, p=np.r_[rare, rare, np.full(types - 2, (1 - 2 * rare) / (types - 2))])
    own = rng.poisson((rng.lognormal(0.0, 0.4, n) * 2000.0)[:, None] * P[c])
    foreign = rng.poisson((soup * rng.gamma(uneven ** -2, uneven ** 2, n))[:, None] * broken / broken.sum())
    return own, foreign, c


def test_soup_of_two_genes_that_every_droplet_shows_is_removed():
    own, foreign, c = _with_broken_cells(300.0)
    X = (own + foreign).astype(np.float32)
    assert (X[:, :2] > 0).mean() > 0.99                                        # no type can be seen not to make them
    clean = Meniscus(device="cpu", seed=0).fit_transform(sp.csr_matrix(X))["X_clean"].toarray()
    others = c > 1
    assert clean[others][:, :2].sum() < 0.25 * X[others][:, :2].sum()          # of the cells that do not make them, all is soup
    assert clean[:, 2:].sum() > 0.97 * own[:, 2:].sum()
    assert clean[c == 0, 0].sum() > 0.8 * own[c == 0, 0].sum() and clean[c == 1, 1].sum() > 0.8 * own[c == 1, 1].sum()


def test_nothing_is_removed_where_no_cell_broke():
    X = sp.csr_matrix(_with_broken_cells(0.0)[0].astype(np.float32))
    clean = Meniscus(device="cpu", seed=0).fit_transform(X)["X_clean"]
    assert abs(clean.sum() / X.sum() - 1) < 1e-6


def test_three_shallow_droplets():
    X = np.zeros((3, 20), dtype=np.float32)
    X[0, [4, 7, 9]] = 1.0
    X[2, [10, 13, 16, 18]] = 1.0
    out = Meniscus(device="cpu", seed=0).fit_transform(sp.csr_matrix(X))
    assert np.isfinite(out["ambient_fraction"]).all()


def test_a_type_without_droplets_shows_nothing():
    """Types that were joined leave numbers without droplets."""
    X = sp.csr_matrix(np.random.default_rng(6).poisson(3.0, (200, 30)).astype(np.float32))
    m, depth = RowBlockMatrix(X, device=CPU), torch.as_tensor(np.asarray(X.sum(1)).ravel(), dtype=torch.float64)
    blocks = lambda: ((r.long(), g.long(), x.double()) for _, _, r, g, x in m.iter_blocks())
    type_of = torch.arange(200) % 2 * 2                                        # types 0 and 2: there is no 1
    types = amb._Types(blocks, type_of, type_of, torch.ones(200, dtype=torch.float64), depth, 3, torch.full((30,), 10.0, dtype=torch.float64))
    assert torch.isfinite(types.rate).all() and torch.isfinite(types.Y).all()
    assert (types.Y[1] == 0).all() and (types.Y[[0, 2]] > 0).all()


def test_zeros_and_ones_are_no_soup():
    """If counts are cut at one, what every droplet shows is exactly one, in all types alike and whatever the depth, as if it were soup.  But molecules fall into droplets at random: some would hold none, and some two."""
    rng = np.random.default_rng(5)
    P = rng.gamma(0.5, 1.0, (4, 600)) * rng.lognormal(0.0, 1.0, 600)
    for c in range(4):
        P[c, 60 * c:60 * (c + 1)] = 0.0                                        # each type lacks some genes
    P /= P.sum(1, keepdims=True)
    X = rng.poisson((rng.lognormal(np.log(3000.0), 0.5, 1200))[:, None] * P[np.arange(1200) % 4])
    kind = torch.arange(1200) % 4
    given = lambda values: amb._molecules(((r.long(), g.long(), x.double()) for _, _, r, g, x in RowBlockMatrix(sp.csr_matrix(values.astype(np.float32)), device=CPU).iter_blocks()), kind, 4, 600)
    assert given(X) > 0 > max(given(X > 0), given(np.minimum(X, 2)), given(np.log1p(X)))
    ones = sp.csr_matrix((X > 0).astype(np.float32))
    assert Meniscus(device="cpu", seed=0).fit_transform(ones)["X_clean"].sum() > 0.999 * ones.sum()


def test_groups_of_one_noisy_kind_are_one_type():
    """Single genes differ much from droplet to droplet, and one droplet is thirty times deeper than the others of its group: the group has the profile of that droplet.  It is no type of its own."""
    rng, G = np.random.default_rng(0), 400
    P = rng.gamma(0.5, 1.0, (2, G))
    P /= P.sum(1, keepdims=True)
    state = np.repeat(np.arange(6), [60] * 5 + [20])
    depth = rng.lognormal(np.log(2000.0), 0.3, len(state))
    depth[-1] = 60000.0
    s, one = torch.as_tensor(state), torch.ones(len(state))
    for kinds in (1, 2):
        X = rng.poisson(depth[:, None] * P[state % kinds] * rng.gamma(1.0, 1.0, (len(state), G))).astype(np.float32)
        counts = torch.as_tensor(np.stack([X[state == k].sum(0) for k in range(6)])).double()
        assert amb._merge_from_counts_matrix(counts, s, 6)[1] == kinds + 1     # by chance alone they would not differ so much
        kind, found = amb.merge_states_by_chi2_jsd(RowBlockMatrix(sp.csr_matrix(X), torch.device("cpu")), one, s, one, 6, G)
        assert found == kinds
        assert len(set(zip((state % kinds).tolist(), kind.tolist()))) == kinds


def test_one_noisy_kind_of_cell_holds_no_soup():
    """One kind of cell, and depth and single genes differ widely from droplet to droplet.  Droplets that chance made alike pass for types, and what they lack for soup."""
    rng, n, G = np.random.default_rng(6), 600, 500
    p = rng.lognormal(0.0, 1.25, G)
    p /= p.sum()
    noise = rng.lognormal(0.0, 0.74, G) * np.exp(0.9 * rng.normal(size=n))[:, None] * 1.2
    X = sp.csr_matrix(rng.poisson(rng.gamma(1 / noise, noise * p) * (1200.0 * np.exp(1.4 * rng.normal(size=n)))[:, None]).astype(np.float32))
    out = Meniscus(device="cpu", seed=0).fit_transform(X)
    assert abs(sp.csr_matrix(out["X_clean"]) - X).sum() == 0


def _with_types(types, soup, seed=7, n=1600, genes=900, own=30):
    """Droplets of many types, each with genes that no other makes, beside soup of the profile of all cells together."""
    rng = np.random.default_rng(seed)
    P = np.zeros((types, genes))
    P[:, own * types:] = rng.gamma(2.0, 1.0, genes - own * types) if genes > own * types else 0.0
    for c in range(types):
        P[c, own * c:own * (c + 1)] = rng.gamma(2.0, 4.0, own)
    P *= rng.lognormal(0.0, 0.3, P.shape)
    P /= P.sum(1, keepdims=True)
    c = np.arange(n) % types
    native = rng.poisson((rng.lognormal(0.0, 0.4, n) * 3000.0)[:, None] * P[c])
    return native, rng.poisson((soup * rng.gamma(25.0, 1.0 / 25.0, n))[:, None] * P.mean(0)), c


def test_more_types_than_can_be_fitted_at_once():
    """Twenty types: some are joined to judge the soup, all are cleaned."""
    native, foreign, _ = _with_types(20, 250.0)
    clean = Meniscus(device="cpu", seed=0).fit_transform(sp.csr_matrix((native + foreign).astype(np.float32)))["X_clean"].toarray()
    removed = (native + foreign - clean).sum() / foreign.sum()
    assert 0.6 < removed < 1.2
    assert np.abs(clean - native).sum() < 0.8 * foreign.sum()


def _counts(rng, depth, profile, shape):
    """Counts [droplets, genes] of so many molecules of a profile, which differ from droplet to droplet by a gamma law."""
    mean = depth[:, None] * profile
    return rng.poisson(mean * rng.gamma(shape, 1.0 / shape, mean.shape))


def test_what_all_types_make_does_not_hide_the_soup():
    """Six types make every gene, thirty of them ten times as much as the others do: a third of what a type shows could as well be RNA of other cells.  An eighth of all counts is soup."""
    rng, genes, n = np.random.default_rng(444), 600, 100
    base, own, foreign = rng.gamma(1.0, 1.0, genes), [], []
    P = np.tile(base / base.sum(), (6, 1))
    for c in range(6):
        P[c, 30 * c:30 * (c + 1)] *= 10.0
    P /= P.sum(1, keepdims=True)
    for c in range(6):
        depth, soup = rng.lognormal(np.log(2000.0), 0.5, n), rng.lognormal(np.log(300.0), 0.2, n)
        own.append(_counts(rng, depth, P[c], 15.0))
        foreign.append(_counts(rng, soup, P.mean(0), 25.0))
    own, foreign = np.vstack(own), np.vstack(foreign)
    X = sp.csr_matrix((own + foreign).astype(np.float32))
    for given in (dict(), dict(empty_profile=P.mean(0))):
        clean = Meniscus(device="cpu", seed=0).fit_transform(X, **given)["X_clean"].toarray()
        assert 0.6 < (own + foreign - clean).sum() / foreign.sum() < 1.5
        assert np.minimum(clean, own).sum() > 0.9 * own.sum()


def test_a_burst_of_a_few_genes_is_no_soup():
    """Droplets of three types that differ in depth by sixty genes of their own only: what all types make alike does not follow the depth, as soup would not, but is their own."""
    rng, genes = np.random.default_rng(444), 600
    base, X = rng.gamma(1.0, 1.0, genes), []
    shared = np.r_[np.zeros(200), base[200:]] / base[200:].sum()
    for c in range(3):
        burst = np.zeros(genes)
        burst[60 * c:60 * (c + 1)] = 1.0 / 60.0
        X.append(_counts(rng, rng.lognormal(np.log(1000.0), 0.15, 250), shared, 20.0) + _counts(rng, rng.lognormal(np.log(1500.0), 0.9, 250), burst, 15.0))
    X = sp.csr_matrix(np.vstack(X).astype(np.float32))
    clean = Meniscus(device="cpu", seed=0).fit_transform(X)["X_clean"]
    assert clean[:, 200:].sum() > 0.99 * X[:, 200:].sum() and clean.sum() > 0.99 * X.sum()


def _tissue(soup, swapped=0.0, seed=0, types=5, n=1500, genes=2000, depth=3000.0):
    """Droplets of five types, each of which makes half of all genes, beside soup, whose profile is about that of all cells, and molecules swapped in from other droplets."""
    rng = np.random.default_rng(seed)
    P = rng.lognormal(0.0, 1.5, genes) * np.exp(rng.normal(0.0, 0.3, (types, genes))) * (rng.random((types, genes)) < 0.5)
    P /= P.sum(1, keepdims=True)
    c, profile = rng.integers(0, types, n), P.mean(0) * rng.lognormal(0.0, 0.4, genes)
    own = rng.poisson((rng.lognormal(np.log(depth), 0.5, n))[:, None] * P[c] * rng.gamma(20.0, 1 / 20.0, (n, genes)))
    X = own + rng.poisson((soup * rng.lognormal(0.0, 0.15, n))[:, None] * profile / profile.sum())
    X = X + rng.poisson(swapped * X.sum(1, keepdims=True) * X.sum(0) / X.sum())
    return own, X, P[c] == 0


def test_the_amount_of_soup_is_found():
    """Without empty droplets, whatever the amount: 0.7 to 10 % of all molecules."""
    for soup in (0.0, 20.0, 100.0, 300.0):
        own, X, not_made = _tissue(soup)
        clean = Meniscus(device="cpu", seed=0).fit_transform(sp.csr_matrix(X.astype(np.float32)))["X_clean"].toarray()
        assert abs((X - clean).sum() - (X - own).sum()) <= 0.2 * (X - own).sum()
        assert clean[not_made].sum() <= 0.1 * X[not_made].sum()
        assert own.sum() - np.minimum(clean, own).sum() <= 0.6 * (X - own).sum()          # which of its molecules are foreign no count can say: a part of every droplet's removal is off by chance


def test_swapped_molecules_are_removed_beside_soup():
    """Molecules that were swapped in from other droplets are in proportion to depth, as own RNA is; that they are the same share of all genes tells them."""
    own, X, not_made = _tissue(50.0, swapped=0.02)
    clean = Meniscus(device="cpu", seed=0).fit_transform(sp.csr_matrix(X.astype(np.float32)))["X_clean"].toarray()
    assert clean[not_made].sum() < 0.2 * X[not_made].sum()
    assert np.minimum(clean, own).sum() > 0.98 * own.sum()


def _grounds(X, look, **given):
    """Calls ``look`` with every ground on which explanations are weighed for these counts, and the best explanation with soup."""
    witnesses, seen = amb._Ground.witnesses, []

    def looking(self, blocks, soup, rival):
        seen.append(look(self, soup))
        return witnesses(self, blocks, soup, rival)

    amb._Ground.witnesses = looking
    try:
        Meniscus(device="cpu", seed=0).fit_transform(sp.csr_matrix(X.astype(np.float32)), **given)
    finally:
        amb._Ground.witnesses = witnesses
    assert seen
    return seen


def test_growth_does_not_hang_on_where_its_search_started():
    """How types and genes follow depth is solved for together.  One after the other they would creep, and stop where they started."""
    def again(self, soup):
        growth = self.growth(soup["load"])
        self.grown.clear()
        self.starts.clear()                                                    # as if it had not been asked before how genes grow without soup
        return growth, self.growth(soup["load"])

    for one, other in _grounds(_tissue(100.0)[1], again):
        torch.testing.assert_close(one.pace, other.pace, atol=5e-3, rtol=0)
        torch.testing.assert_close(one.stray, other.stray, atol=0, rtol=0.05)


def _straying(seed=12, types=4, n=1600, genes=2000):
    """Droplets of four types whose genes follow depth in ways of their own: each in all types alike, and besides in every type."""
    rng = np.random.default_rng(seed)
    P = rng.lognormal(0.0, 1.5, genes) * np.exp(rng.normal(0.0, 0.2, (types, genes))) * (rng.random((types, genes)) < 0.7)
    grows = 1 + 0.1 * rng.standard_t(4, genes) + 0.05 * rng.standard_t(4, (types, genes))
    c, depth = np.arange(n) % types, rng.lognormal(0.0, 0.5, n)
    P = (P / P.sum(1, keepdims=True))[c] * depth[:, None] ** grows[c]
    return rng.poisson(4000.0 * depth[:, None] * P / P.sum(1, keepdims=True))


def test_how_far_genes_stray_is_told_from_how_badly_they_are_measured():
    """Most exponents are measured too badly to see how far genes stray; their errors must not pass for a sign that genes hardly do."""
    for growth in _grounds(_straying(), lambda self, soup: self.growth(0.0)):
        assert ((growth.stray > 0.03) & (growth.stray < 0.08)).all()
        assert 0.03 < growth.alike[growth.alike != 0].std() < 0.15             # those that are measured badly are thought to stray less


def test_the_likelier_of_two_ways_in_which_genes_stray_is_taken():
    """Genes may stray each for itself in every type, or in all types alike.  Wherever the search starts, the likelihood of all counts decides."""
    both = lambda self, soup: [self.fit(False, soup | dict(growth=soup["growth"]._replace(way=way)))["score"] for way in (0, 1)]
    for one, other in _grounds(_straying(), both):
        assert abs(one - other) < 1.0


def test_one_droplet_under_the_wrong_type_does_not_decide():
    """Whether there is soup all droplets say together: one that is filed under the wrong type may stand out by more than all others."""
    witnesses, seen = amb._Ground.witnesses, []

    def looking(self, blocks, soup, rival):
        types = self.types.type_of
        a, b = int(torch.nonzero(types == 0)[0]), int(torch.nonzero(types == 1)[0])

        def exchanged():
            for row, gene, x in blocks():
                yield torch.where(row == a, b, torch.where(row == b, a, row)), gene, x

        seen.append((witnesses(self, blocks, soup, rival), witnesses(self, exchanged, soup, rival)))
        return witnesses(self, blocks, soup, rival)

    amb._Ground.witnesses = looking
    try:
        Meniscus(device="cpu", seed=0).fit_transform(sp.csr_matrix(_tissue(100.0)[1].astype(np.float32)))
    finally:
        amb._Ground.witnesses = witnesses
    for (error, _), (with_two, _) in seen:
        assert with_two < 1.1 * error


def test_how_many_genes_are_handled_at_once_changes_nothing():
    X, few, clean = sp.csr_matrix(_tissue(100.0, n=600, genes=800)[1].astype(np.float32)), amb.FEW_GENES, []
    try:
        for amb.FEW_GENES in (few, (37, 37)):
            clean.append(Meniscus(device="cpu", seed=0).fit_transform(X)["X_clean"])
    finally:
        amb.FEW_GENES = few
    assert clean[0].sum() < 0.99 * X.sum()
    assert abs(clean[0] - clean[1]).max() < 1e-2


def test_noisy_genes_do_not_make_the_size_of_a_droplet():
    """One gene is half of all RNA and differs threefold from droplet to droplet.  The depth follows it, and all others would seem to lag behind the depth, as soup does; the size is what all genes say."""
    rng, n, genes = np.random.default_rng(8), 1000, 300
    p, theta = np.r_[1.0, rng.gamma(1.0, 1.0, genes - 1)], np.r_[0.8, np.full(genes - 1, 50.0)]
    p[1:] /= p[1:].sum()
    true = 2000.0 * rng.lognormal(0.0, 0.3, n)
    X = rng.poisson(true[:, None] * p * rng.gamma(theta, 1 / theta, (n, genes))).astype(np.float64)
    row, gene = np.nonzero(X)
    blocks = lambda: iter([(torch.as_tensor(row), torch.as_tensor(gene), torch.as_tensor(X[row, gene]))])
    size = amb._sizes(blocks, torch.zeros(n, dtype=torch.long), torch.as_tensor(X.sum(0))[None], torch.ones(n, dtype=torch.float64), torch.as_tensor(X.sum(1)), torch.as_tensor(theta)).numpy()
    slope = lambda depth: np.polyfit(np.log(depth), np.log(X[:, 1:].sum(1)), 1)[0]          # how all the other genes together follow it
    assert slope(X.sum(1)) < 0.6 and abs(slope(size) - 1) < 0.05


def test_exponents_scatter_as_far_as_their_errors_say():
    """Droplets that are all as deep say next to nothing about how genes follow depth.  Exponents that scatter by chance must not seem better known than they are: they would pass for genes with ways of their own."""
    rng, n, genes = np.random.default_rng(5), 300, 4000
    P = rng.lognormal(0.0, 1.8, genes)
    X = rng.poisson((400.0 * rng.lognormal(0.0, 0.05, n))[:, None] * P / P.sum()).astype(np.float64)
    row, gene = np.nonzero(X)
    blocks = lambda: [(torch.as_tensor(row), torch.as_tensor(gene), torch.as_tensor(X[row, gene]))]
    one = torch.zeros(n, dtype=torch.long)
    types = amb._Types(blocks, one, one, torch.ones(n, dtype=torch.float64), torch.as_tensor(X.sum(1)), 1, torch.full((genes,), 1e6, dtype=torch.float64))
    exponent, variance = (v[0] for v in types.measured([0], torch.arange(genes)))
    error = torch.sqrt(variance)
    for low, high in ((0.5, 1.0), (1.0, 1.5), (1.5, 2.5)):
        off = ((exponent - 1) / error)[(error > low) & (error <= high)]
        assert len(off) > 30 and 0.75 < float(off.std()) < 1.25


def test_a_type_that_one_gene_splits_is_one_type():
    """Cells that make more or less of one dominant gene hold about as many molecules of every other, however deep they are.  Were they types of their own, that would look like soup."""
    rng, types, n, genes = np.random.default_rng(1), 4, 1600, 1500
    P = rng.lognormal(0.0, 1.5, genes) * np.exp(rng.normal(0.0, 0.3, (types, genes))) * np.where(rng.random((types, genes)) < 0.5, 1.0, 0.05)
    P /= P.sum(1, keepdims=True)
    c = np.arange(n) % types
    P = P[c]
    P[np.arange(n), c] = 0.6 * np.exp(rng.choice([-2.0, 0.0, 1.0], n))         # little, much, or most of what the cell holds
    X = rng.poisson((2000.0 * rng.lognormal(0.0, 0.3, n))[:, None] * P)
    for main in _grounds(X, lambda self, soup: len(self.main)):
        assert main == types
    assert Meniscus(device="cpu", seed=0).fit_transform(sp.csr_matrix(X.astype(np.float32)))["X_clean"].sum() >= 0.9999 * X.sum()


def test_soup_of_a_type_that_broke_more_than_others():
    """Without empty droplets the counts tell which cells the soup is made of: here four molecules of five come from a rare type of small cells."""
    rng, types, n, genes = np.random.default_rng(1), 5, 1000, 1500
    P = rng.lognormal(0.0, 1.5, genes) * np.exp(rng.normal(0.0, 0.7, (types, genes))) * (rng.random((types, genes)) < 0.9)
    P /= P.sum(1, keepdims=True)
    c = rng.choice(types, n, p=[0.23, 0.23, 0.23, 0.23, 0.08])
    own = rng.poisson((rng.lognormal(np.log(np.where(c == 4, 1000.0, 3000.0)), 0.5))[:, None] * P[c])
    foreign = rng.poisson((100.0 * rng.lognormal(0.0, 0.15, n))[:, None] * (0.8 * P[4] + 0.2 * P[:4].mean(0)))
    X = own + foreign
    gone = (X - Meniscus(device="cpu", seed=0).fit_transform(sp.csr_matrix(X.astype(np.float32)))["X_clean"].toarray()).sum(0)
    assert abs(gone.sum() / foreign.sum() - 1) < 0.15
    assert np.minimum(gone, foreign.sum(0)).sum() > 0.87 * foreign.sum()       # gene by gene


def test_next_to_no_soup_costs_what_none_does():
    """What it costs that genes follow depth in ways of their own is the same without soup and with next to none.  In two thousand genes the least inconsistency would pass for evidence that no count gives."""
    rng, n, genes = np.random.default_rng(4), 600, 2000
    P = rng.lognormal(0.0, 1.0, genes)
    mean = rng.lognormal(np.log(2500.0), 0.5, n)[:, None] * P / P.sum()
    X = rng.poisson(mean * rng.gamma(5.0, 0.2, mean.shape)).astype(np.float64)
    row, gene = np.nonzero(X)
    blocks = lambda: [(torch.as_tensor(row), torch.as_tensor(gene), torch.as_tensor(X[row, gene]))]
    one, weight = torch.zeros(n, dtype=torch.long), torch.ones(n, dtype=torch.float64)
    types = amb._Types(blocks, one, one, weight, torch.as_tensor(X.sum(1)), 1, torch.full((genes,), 5.0, dtype=torch.float64))
    bulk = types.Y.sum(0) / types.Y.sum()
    ground = amb._Ground(types, [0], bulk, bulk, None, 0.0, genes)
    price = lambda growth: float(growth.costs.sum()) + growth.cost
    for way in (0, 1):
        assert abs(price(ground.growth(0.0, way)) - price(ground.growth(0.5, way))) < 1.0


def test_soup_of_what_a_few_droplets_hold():
    """A gene of which a few droplets hold nearly all is typical of no type.  Where cells broke it went into the soup all the same, and what others show of it is foreign."""
    rng = np.random.default_rng(6)
    own, _, _ = _tissue(0.0, seed=6)
    own[:, 0] = 0
    own[:6, 0] = 3000                                                          # six red cells, say
    profile = own.sum(0) / own.sum()
    foreign = rng.poisson((100.0 * rng.lognormal(0.0, 0.15, len(own)))[:, None] * profile)
    clean = Meniscus(device="cpu", seed=0).fit_transform(sp.csr_matrix((own + foreign).astype(np.float32)))["X_clean"].toarray()
    assert clean[6:, 0].sum() < 0.3 * foreign[6:, 0].sum()
    assert clean[:6, 0].sum() > 0.99 * own[:6, 0].sum()


def test_a_few_deep_doublets_do_not_decide_about_the_soup():
    """Droplets that are likelier two cells than one may be deep enough to outweigh hundreds of cells: in the evidence for soup, and above all in how sure it is."""
    rng, types, few, n, genes = np.random.default_rng(8), 3, 40, 400, 600
    P = rng.lognormal(0.0, 1.5, genes) * np.exp(rng.normal(0.0, 0.3, (types, genes))) * (rng.random((types, genes)) < 0.5)
    P /= P.sum(1, keepdims=True)
    c = np.r_[np.zeros(few, int), 1 + np.arange(n - few) % (types - 1)]
    X = rng.poisson(rng.lognormal(np.log(np.where(c == 0, 1000.0, 3000.0)), 0.5)[:, None] * P[c] + 60.0 * P.mean(0))
    X = np.vstack([X, rng.poisson(6000.0 * (P[0] + P[1]), (4, genes))]).astype(np.float64)          # two cells each, filed under the first type, which is small and shallow
    of, single, seen = torch.as_tensor(np.r_[c, np.zeros(4, int)]), torch.as_tensor(np.r_[np.full(n, 0.95), np.full(4, 0.1)]), []
    for rows in (n, n + 4):
        row, gene = (torch.as_tensor(v) for v in np.nonzero(X[:rows]))
        blocks = lambda: [(row, gene, torch.as_tensor(X)[row, gene])]
        fit = amb._fit_sample(blocks, of[:rows], of[:rows], single[:rows], torch.as_tensor(X[:rows].sum(1)), torch.full((genes,), 1e6, dtype=torch.float64), None)
        seen += [(h["gain"], h["error_droplets"]) for h in fit["history"] if isinstance(h, dict) and "gain" in h]
    (gain, error), (gain_too, error_too) = seen
    assert abs(gain_too - gain) < 0.05 * gain and error_too < 1.2 * error


def test_a_type_of_too_few_droplets_is_heard_through_no_other():
    """A few deep droplets that look much like a type of shallow ones would bring much of its RNA.  Too few to be heard about the soup, they are not heard through it either; with others as few they may be enough."""
    rng = np.random.default_rng(9)
    p = rng.lognormal(0.0, 1.5, 2000)
    count = torch.as_tensor(rng.poisson(np.array([[120_000.0], [40_000.0], [40_000.0]]) * p / p.sum()), dtype=torch.float64)          # one profile
    kinds = lambda *many: amb._kinds(count[:len(many)], torch.tensor(many, dtype=torch.float64), torch.full((2000,), 10.0, dtype=torch.float64)).tolist()
    assert kinds(110.0, 40.0) == [0, 0]
    assert kinds(110.0, 4.0) == [0, 1]
    assert kinds(110.0, 6.0, 6.0) == [0, 0, 0]


def test_a_few_deep_droplets_of_another_kind_do_not_hide_the_soup():
    """The evidence for soup may rest on one type of shallow droplets: a few deep ones that look like the average cell, and so like shallow droplets full of soup, leave it as it is."""
    rng, types, few, n, genes = np.random.default_rng(10), 3, 60, 400, 600
    P = rng.lognormal(0.0, 1.5, genes) * np.exp(rng.normal(0.0, 0.3, (types, genes))) * (rng.random((types, genes)) < 0.5)
    P /= P.sum(1, keepdims=True)
    c = np.r_[np.zeros(few, int), 1 + np.arange(n - few) % (types - 1)]
    X = rng.poisson(rng.lognormal(np.log(np.where(c == 0, 1000.0, 3000.0)), 0.5)[:, None] * P[c] + 60.0 * P.mean(0))
    X = np.vstack([X, rng.poisson(np.array([9000.0] * 2 + [1500.0] * 6)[:, None] * (0.8 * P[0] + 0.2 * P.mean(0)))]).astype(np.float64)
    of, seen = torch.as_tensor(np.r_[c, np.full(8, types)]), []
    for rows in (n, n + 8):
        row, gene = (torch.as_tensor(v) for v in np.nonzero(X[:rows]))
        blocks = lambda: [(row, gene, torch.as_tensor(X)[row, gene])]
        fit = amb._fit_sample(blocks, of[:rows], of[:rows], torch.full((rows,), 0.95, dtype=torch.float64), torch.as_tensor(X[:rows].sum(1)), torch.full((genes,), 1e6, dtype=torch.float64), None)
        seen += [h["gain"] for h in fit["history"] if isinstance(h, dict) and "gain" in h]
    assert seen[1] > 0.9 * seen[0]
