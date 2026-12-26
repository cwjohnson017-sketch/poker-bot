//! Whole-range views of a board: all 1,326 hole-card combinations at once.
//!
//! The scalar code asks "what is this hand's bucket / equity on this board?".
//! Range-based training and bucket building ask it for *every* hand on the
//! board, which is far cheaper to answer in one go:
//!
//! * [`river_equities`] ranks the 1,081 possible hands once, sorts them, and
//!   reads off every hand's exact equity against a random hand in a single
//!   sweep with card removal, instead of 990 evaluations per hand;
//! * [`equity_features`] uses it to compute the bucket features of a whole
//!   street exactly (every runout, no sampling);
//! * [`BucketRows`] stores the bucket of every hand on every canonical board
//!   of a street, so a deal costs a table row instead of 1,081 canonical
//!   index computations.
//!
//! **Canonical boards.** A board is an unordered card set, so its class under
//! suit permutations is its four per-suit rank masks sorted in descending
//! order ([`canonical_board`]). There are 1,755 / 16,432 / 134,459 classes on
//! the flop / turn / river.

use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

use crate::abstraction::Bucketer;
use crate::cards::{make_card, rank, suit, Card};
use crate::eval::{evaluate_masks, HandRank};
use crate::isomorphism::{board_len, canonical_index, CANONICAL_SIZES};

/// Number of hole-card combinations.
pub const HANDS: usize = 1326;
/// Hole-card combinations left on a five-card board.
pub const RIVER_HANDS: usize = 1081;
/// Bucket value of hands that share a card with the board.
pub const BLOCKED: u16 = u16::MAX;

const fn hand_table() -> [[Card; 2]; HANDS] {
    let mut t = [[0; 2]; HANDS];
    let mut i = 0;
    let mut hi = 1u8;
    while hi < 52 {
        let mut lo = 0u8;
        while lo < hi {
            t[i] = [lo, hi];
            i += 1;
            lo += 1;
        }
        hi += 1;
    }
    t
}

/// The two cards (ascending) of each hand index.
pub static HAND_CARDS: [[Card; 2]; HANDS] = hand_table();

/// Index in `0..1326` of a hole-card pair (either order).
#[inline]
pub fn hand_index(a: Card, b: Card) -> usize {
    let (lo, hi) = if a < b { (a as usize, b as usize) } else { (b as usize, a as usize) };
    hi * (hi - 1) / 2 + lo
}

/// A suit relabelling: `map[s]` is the new suit of suit `s`.
pub type SuitMap = [u8; 4];

#[inline]
fn map_card(c: Card, m: &SuitMap) -> Card {
    make_card(rank(c), m[suit(c) as usize])
}

/// Per-suit rank masks of a card set.
#[inline]
pub fn suit_masks(cards: &[Card]) -> [u32; 4] {
    let mut m = [0u32; 4];
    for &c in cards {
        m[suit(c) as usize] |= 1 << rank(c);
    }
    m
}

/// Class key of a board under suit permutations, and the relabelling that
/// takes the board to the class representative.
#[inline]
pub fn canonical_board(board: &[Card]) -> (u64, SuitMap) {
    let m = suit_masks(board);
    let mut order = [0u8, 1, 2, 3];
    order.sort_by(|&a, &b| m[b as usize].cmp(&m[a as usize]));
    let mut map = [0u8; 4];
    let mut key = 0u64;
    for (new, &old) in order.iter().enumerate() {
        map[old as usize] = new as u8;
        key = (key << 13) | m[old as usize] as u64;
    }
    (key, map)
}

fn board_of_key(key: u64) -> Vec<Card> {
    let mut out = Vec::with_capacity(5);
    for s in 0..4u8 {
        let mut m = (key >> (13 * (3 - s as u32))) & 0x1FFF;
        while m != 0 {
            out.push(make_card(m.trailing_zeros() as u8, s));
            m &= m - 1;
        }
    }
    out
}

/// Every canonical board of a street, sorted by key, with the number of raw
/// boards each stands for.
pub struct CanonicalBoards {
    pub keys: Vec<u64>,
    pub counts: Vec<u32>,
}

impl CanonicalBoards {
    pub fn new(street: usize) -> CanonicalBoards {
        let k = board_len(street);
        assert!(k >= 3, "boards exist from the flop on");
        let mut all = Vec::new();
        let mut cards = [0u8; 5];
        fn rec(start: u8, depth: usize, k: usize, cards: &mut [Card; 5], out: &mut Vec<u64>) {
            if depth == k {
                out.push(canonical_board(&cards[..k]).0);
                return;
            }
            for c in start..52 {
                cards[depth] = c;
                rec(c + 1, depth + 1, k, cards, out);
            }
        }
        rec(0, 0, k, &mut cards, &mut all);
        all.sort_unstable();
        let mut keys = Vec::new();
        let mut counts: Vec<u32> = Vec::new();
        for key in all {
            if keys.last() == Some(&key) {
                *counts.last_mut().unwrap() += 1;
            } else {
                keys.push(key);
                counts.push(1);
            }
        }
        CanonicalBoards { keys, counts }
    }

    pub fn len(&self) -> usize {
        self.keys.len()
    }

    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    pub fn board(&self, i: usize) -> Vec<Card> {
        board_of_key(self.keys[i])
    }
}

/// Run `f(i)` for `i` in `0..n` on `threads` threads, handing out `chunk`
/// indices at a time. `init` builds per-thread scratch space.
pub fn parallel_for<S>(
    n: usize,
    threads: usize,
    chunk: usize,
    init: impl Fn() -> S + Sync,
    f: impl Fn(&mut S, usize) + Sync,
) {
    let next = AtomicUsize::new(0);
    let chunk = chunk.max(1);
    std::thread::scope(|scope| {
        for _ in 0..threads.max(1) {
            scope.spawn(|| {
                let mut s = init();
                loop {
                    let start = next.fetch_add(chunk, Ordering::Relaxed);
                    if start >= n {
                        break;
                    }
                    for i in start..(start + chunk).min(n) {
                        f(&mut s, i);
                    }
                }
            });
        }
    });
}

/// The hands possible on a river board as `(rank, hand index)`, weakest first.
pub fn ranked_hands(board: &[Card], out: &mut Vec<(HandRank, u16)>) {
    let bm = suit_masks(board);
    let dead: u64 = board.iter().fold(0, |m, &c| m | 1 << c);
    let mut live = [0u8; 52];
    let mut n = 0;
    for c in 0..52u8 {
        if dead & (1 << c) == 0 {
            live[n] = c;
            n += 1;
        }
    }
    out.clear();
    for i in 1..n {
        let hi = live[i];
        let mut m1 = bm;
        m1[suit(hi) as usize] |= 1 << rank(hi);
        for &lo in &live[..i] {
            let mut m = m1;
            m[suit(lo) as usize] |= 1 << rank(lo);
            out.push((evaluate_masks(m), hand_index(lo, hi) as u16));
        }
    }
    out.sort_unstable();
}

/// Exact equity (win + half tie) against a uniformly random hand of every
/// hand on a river board, written to `out[hand index]`; entries of hands
/// that share a card with the board are left alone.
pub fn river_equities(board: &[Card], scratch: &mut Vec<(HandRank, u16)>, out: &mut [f32]) {
    ranked_hands(board, scratch);
    let n = scratch.len();
    // Opponent hands: C(45, 2) = 990, i.e. all n hands minus those sharing a card.
    let opponents = 990.0f32;
    let mut below = 0i32;
    let mut card_below = [0i32; 52];
    let mut i = 0;
    while i < n {
        let r = scratch[i].0;
        let mut j = i;
        while j < n && scratch[j].0 == r {
            j += 1;
        }
        let start = i;
        for &(_, h) in &scratch[start..j] {
            let [a, b] = HAND_CARDS[h as usize];
            // Twice the hands beaten, first half of (lower + lower-or-equal).
            out[h as usize] = (below - card_below[a as usize] - card_below[b as usize]) as f32;
        }
        for &(_, h) in &scratch[start..j] {
            let [a, b] = HAND_CARDS[h as usize];
            card_below[a as usize] += 1;
            card_below[b as usize] += 1;
        }
        below += (j - i) as i32;
        for &(_, h) in &scratch[start..j] {
            let [a, b] = HAND_CARDS[h as usize];
            // `+ 1`: the hand itself is in both card counts and in `below`.
            let le = below - card_below[a as usize] - card_below[b as usize] + 1;
            let x = &mut out[h as usize];
            *x = 0.5 * (*x + le as f32) / opponents;
        }
        i = j;
    }
}

/// Exact bucket features of a whole street, indexed by `canonical_index`.
pub struct EquityFeatures {
    /// River: 1 column, the equity. Flop / turn: `bins` columns, the
    /// histogram of river equities over every runout (rows sum to 1).
    pub features: Vec<f32>,
    pub columns: usize,
    /// Mean equity.
    pub equity: Vec<f32>,
    /// Raw (hole, board) pairs each class stands for.
    pub weights: Vec<u32>,
}

fn atomic_zeros(n: usize) -> Vec<AtomicU32> {
    (0..n).map(|_| AtomicU32::new(0)).collect()
}

fn into_f32(v: Vec<AtomicU32>) -> Vec<f32> {
    v.into_iter().map(|x| f32::from_bits(x.into_inner())).collect()
}

/// Compute [`EquityFeatures`] for `street` in 1..=3. Every class is computed
/// exactly; isomorphic hands give identical integer counts, so the result
/// does not depend on the number of threads.
pub fn equity_features(street: usize, bins: usize, threads: usize) -> EquityFeatures {
    assert!((1..=3).contains(&street) && bins >= 1);
    let boards = CanonicalBoards::new(street);
    let size = CANONICAL_SIZES[street] as usize;
    let columns = if street == 3 { 1 } else { bins };
    let features = atomic_zeros(size * columns);
    let equity = atomic_zeros(if street == 3 { 0 } else { size });
    let weights = atomic_zeros(size);
    let missing = 5 - board_len(street);
    struct Scratch {
        ranked: Vec<(HandRank, u16)>,
        eq: Vec<f32>,
        hist: Vec<u32>,
        sum: Vec<f64>,
    }
    let init = || Scratch {
        ranked: Vec::with_capacity(RIVER_HANDS),
        eq: vec![-1.0; HANDS],
        hist: vec![0; HANDS * bins],
        sum: vec![0.0; HANDS],
    };
    parallel_for(boards.len(), threads, 1, init, |s, bi| {
        let board = boards.board(bi);
        let count = boards.counts[bi];
        let dead: u64 = board.iter().fold(0, |m, &c| m | 1 << c);
        let nb = board.len();
        let mut full = [0u8; 5];
        full[..nb].copy_from_slice(&board);
        if street == 3 {
            river_equities(&full, &mut s.ranked, &mut s.eq);
        } else {
            s.hist.fill(0);
            s.sum.fill(0.0);
            let live: Vec<Card> = (0..52u8).filter(|c| dead & (1 << c) == 0).collect();
            let mut runout = |full: &[Card; 5]| {
                river_equities(full, &mut s.ranked, &mut s.eq);
                for &(_, h) in &s.ranked {
                    let h = h as usize;
                    let e = s.eq[h];
                    let b = ((e * bins as f32) as usize).min(bins - 1);
                    s.hist[h * bins + b] += 1;
                    s.sum[h] += e as f64;
                }
            };
            for (i, &x) in live.iter().enumerate() {
                full[nb] = x;
                if missing == 1 {
                    runout(&full);
                } else {
                    for &y in &live[i + 1..] {
                        full[nb + 1] = y;
                        runout(&full);
                    }
                }
            }
        }
        // Runouts that avoid the hand: 46 on the turn, C(47, 2) on the flop.
        let runouts = match missing {
            0 => 1.0,
            1 => 46.0,
            _ => 1081.0,
        };
        for h in 0..HANDS {
            let [a, b] = HAND_CARDS[h];
            if dead & (1 << a | 1 << b) != 0 {
                continue;
            }
            let idx = canonical_index(street, [a, b], &board) as usize;
            weights[idx].fetch_add(count, Ordering::Relaxed);
            if street == 3 {
                features[idx].store(s.eq[h].to_bits(), Ordering::Relaxed);
            } else {
                for k in 0..bins {
                    let x = s.hist[h * bins + k] as f32 / runouts as f32;
                    features[idx * bins + k].store(x.to_bits(), Ordering::Relaxed);
                }
                equity[idx].store(((s.sum[h] / runouts) as f32).to_bits(), Ordering::Relaxed);
            }
        }
    });
    let features = into_f32(features);
    let equity = if street == 3 { features.clone() } else { into_f32(equity) };
    EquityFeatures { features, columns, equity, weights: weights.into_iter().map(|x| x.into_inner()).collect() }
}

/// Buckets of every hand on every canonical board of one postflop street.
pub struct BucketRows {
    keys: Vec<u64>,
    rows: Vec<u16>,
}

/// One board's row of [`BucketRows`] and the suit relabelling to read it with.
pub struct BucketRow<'a> {
    row: &'a [u16],
    map: SuitMap,
}

impl BucketRow<'_> {
    /// Bucket of a hand given in the original suits.
    #[inline]
    pub fn get(&self, hand: [Card; 2]) -> u16 {
        self.row[hand_index(map_card(hand[0], &self.map), map_card(hand[1], &self.map))]
    }
}

impl BucketRows {
    pub fn new(street: usize, cards: &dyn Bucketer, threads: usize) -> BucketRows {
        assert!(cards.num_buckets(street) < BLOCKED as u32, "bucket ids must fit below the blocked marker");
        let boards = CanonicalBoards::new(street);
        let mut rows = vec![BLOCKED; boards.len() * HANDS];
        let threads = threads.max(1);
        let per = boards.len().div_ceil(threads * 8).max(1);
        let queue = std::sync::Mutex::new(rows.chunks_mut(per * HANDS).enumerate());
        std::thread::scope(|scope| {
            for _ in 0..threads {
                scope.spawn(|| loop {
                    let Some((k, block)) = queue.lock().unwrap().next() else { break };
                    for (j, row) in block.chunks_mut(HANDS).enumerate() {
                        cards.bucket_board(street, &boards.board(k * per + j), row);
                    }
                });
            }
        });
        BucketRows { keys: boards.keys, rows }
    }

    #[inline]
    pub fn row(&self, board: &[Card]) -> BucketRow<'_> {
        let (key, map) = canonical_board(board);
        let i = self.keys.binary_search(&key).expect("board of this street");
        BucketRow { row: &self.rows[i * HANDS..(i + 1) * HANDS], map }
    }

    pub fn memory_bytes(&self) -> u64 {
        (self.rows.len() * 2 + self.keys.len() * 8) as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abstraction::{hand_strength, CardAbstraction, CardAbstractionSpec};
    use crate::sim::{shuffled_deck, Rng};

    #[test]
    fn hand_index_is_a_bijection() {
        for (i, &[a, b]) in HAND_CARDS.iter().enumerate() {
            assert!(a < b);
            assert_eq!(hand_index(a, b), i);
            assert_eq!(hand_index(b, a), i);
        }
    }

    #[test]
    fn canonical_board_counts() {
        for (street, classes, raw) in [(1, 1_755, 22_100u64), (2, 16_432, 270_725), (3, 134_459, 2_598_960)] {
            let b = CanonicalBoards::new(street);
            assert_eq!(b.len(), classes);
            assert_eq!(b.counts.iter().map(|&c| c as u64).sum::<u64>(), raw);
            let i = b.len() / 3;
            assert_eq!(canonical_board(&b.board(i)).0, b.keys[i]);
        }
    }

    #[test]
    fn river_sweep_matches_enumeration() {
        let mut rng = Rng::new(5);
        let mut scratch = Vec::new();
        let mut eq = vec![-1.0f32; HANDS];
        for _ in 0..40 {
            let deck = shuffled_deck(&mut rng);
            let board = &deck[..5];
            river_equities(board, &mut scratch, &mut eq);
            assert_eq!(scratch.len(), RIVER_HANDS);
            for k in 0..20 {
                let hole = [deck[5 + 2 * k], deck[6 + 2 * k]];
                let want = hand_strength(hole, board, 0, &mut rng);
                let got = eq[hand_index(hole[0], hole[1])] as f64;
                assert!((got - want).abs() < 1e-6, "{got} vs {want}");
            }
        }
    }

    #[test]
    fn bucket_rows_match_the_scalar_lookup() {
        let spec = CardAbstractionSpec { buckets: [169, 50, 50, 50], hs_samples: 8, tables: Default::default() };
        let ca = CardAbstraction::new(spec).unwrap();
        let rows = BucketRows::new(1, &ca, 2);
        let mut rng = Rng::new(9);
        for _ in 0..200 {
            let deck = shuffled_deck(&mut rng);
            let row = rows.row(&deck[..3]);
            for k in 0..10 {
                let hole = [deck[3 + 2 * k], deck[4 + 2 * k]];
                assert_eq!(row.get(hole) as u32, ca.bucket(1, hole, &deck[..3]));
            }
            assert_eq!(row.get([deck[0], deck[9]]), BLOCKED);
            // The river sweep agrees with the per-hand default bucket.
            let mut river = vec![BLOCKED; HANDS];
            ca.bucket_board(3, &deck[..5], &mut river);
            for k in 0..3 {
                let hole = [deck[5 + 2 * k], deck[6 + 2 * k]];
                assert_eq!(river[hand_index(hole[0], hole[1])] as u32, ca.bucket(3, hole, &deck[..5]));
            }
            assert_eq!(river.iter().filter(|&&b| b == BLOCKED).count(), HANDS - RIVER_HANDS);
        }
    }
}
