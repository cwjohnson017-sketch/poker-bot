# `pokerbot.abstraction`: actions, isomorphism, card buckets

The abstractions of DESIGN.md section 5.3, shared by the blueprints, search
and agents.

| File | What |
|---|---|
| `actions.py` | The action abstraction: the Python `ActionSpec`, conversions to and from the Rust `poker_engine.ActionAbstraction`, legal abstract actions of a contract `GameState`, pseudo-harmonic off-tree mapping `map_offtree`. |
| `isomorphism.py` | Torch/numpy helpers around the Rust canonical hand index: `canonical_index_batch`, `unindex_batch`, `representatives`, `enumerate_canonical` (cached on disk), `orbit_sizes`. |
| `buckets.py` | Equity features per canonical class, EMD / 1-D k-means, bucket tables in the engine's format; CLI `scripts/build_buckets.py`. |

## Action abstraction (`actions.py`)

There is one Python spec type, `ActionSpec` (defined in
`pokerbot/env/actions.py`, where the torch env uses it, and re-exported
here), with `DEFAULT_SPEC` following DESIGN.md. Per street it lists
`("fold",)`, `("check_call",)`, `("raise", pot_fraction)`,
`("raise_x", multiple)` and `("allin",)`. `as_spec` also accepts four lists,
a dict keyed by street name (YAML shorthands such as `call` and
`[raise, 0.75]`), or a Rust `ActionAbstraction`.

`to_rust(spec)` returns a `poker_engine.ActionAbstraction` that gives the
**same abstract indices, legal sets and raise-to amounts** as the env's
`raise_targets` / `legal_mask` in every state. `from_rust` goes the other
way. `tests/abstraction/test_actions.py` checks this on 1,200 random states:
random stacks and blinds, off-tree raise sizes, every street, up to the raise
cap. There are no remaining differences. The conversion handles four
details:

* **Rounding.** The env rounds half up in exact integers
  (`(f_milli * X + 500) // 1000`, with `X = pot + to_call`). Rust computes
  `round(f * X)` in `f64`. With a raw fraction such as 0.35 or 1.005, some
  products land just below `.5` (`1.005 * 100 = 100.49999...`), and Rust is
  one chip lower. `to_rust` passes `f + 1e-10`, which is provably exact for
  `X < 10^7` chips. The test checks every `X < 2M` for several fractions,
  plus a concrete game state. Note that a Rust abstraction built directly
  from YAML floats, as the MCCFR config does, keeps the raw fractions, so it
  can differ from the env by one chip at such pots.
* **Preflop multiples.** `raise_x m` becomes pot fraction `(m - 1) / 2`.
  This is exact heads-up without antes, where the pot after calling is always
  twice the current bet. It is refused on later streets, and when a config
  with antes or more players is passed.
* **Duplicates.** `DEFAULT_SPEC` has both `3x` and a pot raise preflop, which
  are the same raise heads-up. Rust rejects equal entries, so the repeat gets
  one more epsilon. Both sides then drop it as a duplicate amount, and the
  index layout is unchanged.
* **All-in.** The env masks a size that would be all-in. Rust clamps the size
  and merges it into the all-in entry. The results are identical when the
  street has an `allin` entry. `dedupe=False` has no Rust equivalent and is
  refused.

`map_offtree(spec, state, action, rng, mode)` returns the abstract index for
a concrete action, using the pseudo-harmonic mapping (Ganzfried & Sandholm
2013). Consider a bet of pot fraction `x` between abstract sizes `a < x < b`.
It maps to `a` with probability
`f(x) = (b - x)(1 + a) / ((b - a)(1 + x))`. Otherwise:

* a bet below the smallest size maps to the smallest, and one above the
  largest maps to the largest;
* an all-in maps to the abstract all-in;
* a fold maps to fold, or to check/call where folding is not an option;
* a call maps to check/call.

`mode="randomized"` draws `u` from `rng`. `mode="deterministic"` uses
`u = 0.5`, the nearest size under this metric. For a `poker_engine.GameState`
the call delegates to `ActionAbstraction.translate`. Other contract states
(the reference engine, the match runner's masked view) use a line-by-line
Python mirror, and the tests check that the two agree. `abs_state=` passes
the abstract game's decision point when its pot differs from the real one.
`BlueprintAgent` uses it through the Rust `translate`, and
`NeuralBlueprintAgent` uses it by default (`offtree="harmonic"`; pass
`offtree="nearest"` for the nearest-amount token the env records). The search
agent adds off-tree sizes to its tree instead of mapping them.

## Canonical index (`isomorphism.py`)

The index is defined in `engine/src/isomorphism.rs`; its module docs give
the exact scheme. In brief, the cards form two rounds: the hole cards and
the whole board, unordered. Per suit, the rank sets of the rounds are indexed
colexicographically in mixed radix. Suits are sorted by (count vector,
index). The sorted configuration picks an offset, and groups of suits with
equal count vectors are indexed as multisets. The result is a dense id in
`0..canonical_size(street)`: 169 / 1,286,792 / 13,960,050 / 123,156,254. It
is equal for every suit permutation and every reordering within a round.
`canonical_unindex` returns the representative: suits dealt c, d, h, s in
canonical order, each round sorted ascending.

* `canonical_index_batch(street, cards)` sends `[N, 2 + board]` tensors or
  arrays through the Rust batch function (~5.7M rows/s) and returns an int64
  tensor on the input's device.
* `unindex_batch` returns representatives through `canonical_unindex`
  (~1.1M/s). `enumerate_canonical(street)` builds every representative once
  and caches it as `data/abstraction/canonical_<street>.npy`: 6.4 MB for
  the flop, 84 MB for the turn, 862 MB for the river (about 2 minutes of
  CPU). `representatives(street, indices)` gathers from that cache when it
  exists.
* `orbit_sizes(street, cards)` gives the number of raw `(hole set, board set)`
  hands a class stands for: 24 divided by the number of suit permutations
  that fix the hand. Over the flop these sum to exactly
  `C(52,2) * C(50,3) = 25,989,600` (tested). The k-means weights classes by
  it, so buckets reflect how often hands actually occur.

## Bucket tables (`buckets.py`)

### Features (per canonical class, on its representative)

| Street | Feature |
|---|---|
| river | exact equity (win + tie/2) against all 990 opponent hands |
| turn | `bins`-bin histogram (default 10 equal-width bins on [0, 1]) of the exact river equity over all 46 river cards |
| flop | the same histogram over all 1,081 (turn, river) runouts |

Each class also gets its mean equity (used to order buckets and for
statistics) and its orbit size (the weight).

There are two implementations, which agree bit for bit (tested):

* **Whole street, board by board** (`poker_engine.equity_features`,
  `engine/src/boards.rs`). Used when a street is built in full with
  `runouts: 0`, the normal case. All 1,081 hands of a five-card board are
  ranked and sorted once, and one sweep with card removal gives every hand's
  exact equity. That replaces 990 evaluations per hand with one, and
  isomorphic boards are computed once.
* **Per hand, on torch** (`street_features`, `pokerbot.env.equity`). Used for
  smoke runs on a subset (`limit`) and when `runouts: N` asks for sampled
  runouts.

### Clustering

* **River:** weighted 1-D k-means on equity. Lloyd's algorithm starts from
  the weighted `(j + 0.5)/k` quantiles. Centres are sorted and every class
  goes to the nearest centre (binary search), so bucket ids are monotone in
  equity (tested). River equity takes fewer than 2,000 distinct values, so
  1,000 requested buckets leave about 780 distinct centres.
* **Flop, turn:** weighted k-means under the earth mover's distance. For 1-D
  histograms on equally spaced bins, EMD is exactly the L1 distance between
  the cumulative sums. Points are therefore mapped to CDF space (`bins - 1`
  coordinates), and distances are `torch.cdist(p=1)`, batched over
  `fit_chunk` rows. Seeding is k-means++ (weighted D² sampling under EMD).
  Then come `iters` Lloyd iterations, stopping early when no label changes.
  The centre update is the weighted mean histogram, the usual choice for EMD
  k-means; the exact L1 minimiser would be the coordinate-wise median. An
  empty cluster is re-seeded at the point farthest from its centre. Buckets
  are numbered by the centres' mean equity.
* **Sampled fitting** (`sample: N`, or `--sample N`): centres are fitted on
  N random classes, then every class is assigned in chunks. Features are
  always computed once for all classes and stored, so sampling saves k-means
  time only.

### Pipeline, memory and outputs

For each street the features are computed first, then the fit (all rows or a
sample) and the chunked assignment. Peak host memory for the river is a few
GB. Whole-street features run on `threads` CPU threads (default: all cores)
and take seconds. The torch path computes `chunk` classes at a time on `device`,
with at most `max_rows` 7-card hands per kernel call. Either way they are also
written to `<out_dir>/features/` when `feature_cache: true`. The neural
blueprint's strength tables read them there, so keep it on for
`buckets_hunl.yaml`.

Per street, `out_dir` receives:

* `<street>.npy`: a 1-D `uint16` table (`uint32` above 65,535 buckets) of
  length `canonical_size(street)`. Entry `i` is the bucket of every hand with
  `canonical_index(street, hole, board) == i`. This is the format that
  `poker_engine.CardAbstraction(tables=[None, flop, turn, river])` and the
  MCCFR config's `cards.tables` load (`engine/src/abstraction.rs`,
  `engine/src/npy.rs`: any 1-D little-endian integer `.npy`, exact length,
  values below the street's bucket count). Preflop needs no table: the
  engine uses the 169 lossless classes when `buckets[0] == 169`.
* `<street>.json`, the sidecar. It records the full config, the git hash,
  the torch version, feature statistics (count, raw hands, weighted equity
  mean/std/min/max, mean histogram, time, indices/s) and the fit (rows,
  objective per iteration, time). It also has the assignment objective, raw
  hands per bucket, each bucket's mean equity, and the centres.

`limit: N` (`--limit N`) computes only N seeded random classes per street,
for smoke runs and tests. The engine requires full-length tables, so every
other entry is padded with `index % buckets`. That filler only keeps the
plumbing working and is not an abstraction; the sidecar's `padded` field
counts the padded entries.

### Running it

```bash
# smoke run on the CPU (~10 s): 256 classes per street, 8 buckets
python scripts/build_buckets.py --config configs/buckets_tiny.yaml

# 500 buckets, for the CPU-only bot: 1.5 minutes on 4 CPU cores
python scripts/build_buckets.py --config configs/buckets_500.yaml

# 1000 buckets and the feature cache, which the neural blueprint reads too
python scripts/build_buckets.py --config configs/buckets_hunl.yaml --device cuda
python scripts/build_buckets.py --config configs/buckets_hunl.yaml --streets river   # one street
```

The blueprint config names the tables it trains on (the script prints the
lines at the end), for example:

```yaml
  cards:
    buckets: [169, 500, 500, 500]
    tables: {preflop: null,
             flop: data/abstraction/buckets_500/flop.npy,
             turn: data/abstraction/buckets_500/turn.npy,
             river: data/abstraction/buckets_500/river.npy}
```

`pokerbot/blueprint/mccfr/train.py` already passes `cards.tables` (paths
relative to the repo root) to `poker_engine.Trainer`, and the Rust side
validates their length and range when it loads them.
`tests/abstraction/test_mccfr_glue.py` trains the small MCCFR config for a
few seconds on tiny generated tables. It checks that every infoset's bucket
is in range and that the solver's bucket equals `table[canonical_index]`.
Checkpoints and strategy files store the tables' absolute paths and load
them again; a strategy file prefers tables that lie next to it. Either way
playing a blueprint needs the very tables it was trained with, so do not
rebuild them under it.

### Build time

Measured on the 4-core development container (no GPU), 1000/1000/1000
buckets:

| Street | Classes | Exact features | k-means fit | Assignment |
|---|---|---|---|---|
| flop | 1,286,792 | 21 s | 35 s | 3 s |
| turn | 13,960,050 | 9 s | 35 s | 31 s |
| river | 123,156,254 | 8 s | 1 s | 3 s |

The whole build takes 2.5 minutes (1.5 with the 500 buckets of
`configs/buckets_500.yaml`). The per-hand torch kernels need about 43
hours for the same features on this CPU (6-7M evaluations/s), and an estimated
1.3 hours on an RTX 4070 Ti.

## Tests

`tests/abstraction/` covers:

* action-spec equivalence between Python and Rust (legal sets and amounts,
  three specs, 1,200 random states);
* the rounding epsilon;
* the conversions;
* pseudo-harmonic values: 0.75 pot between 0.5 and 1.0 maps down with
  probability 0.375/0.875, checked deterministically and by frequency;
* agreement between the Python mirror, Rust `translate` and reference-engine
  states;
* isomorphism invariance, unindex round trips, the cached enumeration and
  orbit sizes (brute force and the flop total);
* exact features, checked against `poker_engine.hand_strength`;
* EMD as the CDF L1 distance;
* EMD k-means recovering separated synthetic clusters;
* 1-D k-means;
* the tiny config producing valid tables that load into `CardAbstraction`;
* river buckets monotone in equity;
* sampled fitting with feature-cache reuse;
* the CLI;
* the MCCFR glue.

The suite takes about 25 s.
