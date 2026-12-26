//! Range-based MCCFR on a precomputed betting tree.
//!
//! [`crate::mccfr`] walks the tree with one hand per player and finds each
//! infoset through a locked hash map. This solver trains the same abstract
//! game and exports the same strategy files, but does far more work per
//! sample:
//!
//! * **Flat tables.** The abstract betting tree does not depend on the cards
//!   and is small (73k decision nodes for the default 100bb game), so it is
//!   built once ([`BettingTree`]) and every infoset lives at a fixed offset.
//!   There is no hashing and no key storage; a traversal never touches
//!   [`GameState`].
//! * **Whole ranges.** One traversal samples a board and carries *every*
//!   hand of both players along it. At the traverser's decisions all actions
//!   are explored and the regrets of all ~1,081 hands are updated together.
//!   At the opponent's decisions one action is sampled for the whole range
//!   from the range's aggregate action frequencies `q(a)`, and each hand's
//!   reach is multiplied by `sigma(a | hand) / q(a)`. The expected reach of
//!   every hand is then its true reach, so regrets are unbiased, and adding
//!   `reach * sigma` to the strategy sum gives the correct average strategy.
//!   Folds on the turn and river are valued exactly instead of sampled.
//! * **Exact showdowns.** Terminal values are range against range with card
//!   removal, computed in one sweep over the hands sorted by strength.
//!
//! Compared with external sampling this integrates out both players' hole
//! cards, so each sample has lower variance, and it updates about a thousand
//! infosets per visited node instead of one.
//!
//! **Weighting.** Linear CFR: iteration `t` has weight `t + 1` up to
//! `lcfr_stop` and a constant weight after it, so the tables are never
//! rescaled. Negative regrets are kept in full. (Clipping them at zero as in
//! regret matching+ was tried and is much worse here: under sampling the
//! clipped noise turns into spurious positive regret.)
//!
//! **Layout.** A node's values are stored action by action, each action a
//! run of one value per bucket. Regret matching and the table updates then
//! stream over whole nodes with SIMD, without gathering rows.
//!
//! **Threads.** A decision node's rows are read and written under that
//! node's own lock. Runs on one thread are deterministic.

use std::cell::UnsafeCell;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::Instant;

use crate::abstraction::{ActionAbstraction, ActionList, Bucketer, CardAbstraction, CardAbstractionSpec};
use crate::boards::{parallel_for, ranked_hands, BucketRows, BLOCKED, HAND_CARDS, RIVER_HANDS};
use crate::cards::Card;
use crate::eval::HandRank;
use crate::game::{Action, GameState};
use crate::isomorphism::board_len;
use crate::mccfr::{
    make_key, put_bytes, put_u32, put_u64, read_u32, read_u64, read_vec, regret_matching, write_compact,
    BlueprintStrategy, ByteReader, RunStats, Seq, SolverConfig,
};
use crate::sim::{fresh_deck, Rng};

/// First street on which an opponent's fold is valued exactly rather than
/// sampled. Doing so cuts the variance, but the traversal then never stops at
/// a fold and fewer boards are sampled per second. For equal training time on
/// the 100bb game, turn and river only was the best of the combinations tried
/// (about 90 mbb/hand better than sampling all folds after one minute).
const EXACT_FOLDS_FROM: u8 = 2;

/// Length of the per-hand vectors: the 1,081 hands of a river board.
pub(crate) const H: usize = RIVER_HANDS;
pub(crate) type HandVec = [f32; H];

// ----------------------------------------------------------------------
// Betting tree
// ----------------------------------------------------------------------

/// A node of the abstract betting tree.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Node {
    /// `folder` gave up `amount` big blinds.
    Fold { folder: u8, amount: f32 },
    /// Showdown for `amount` big blinds each.
    Showdown { amount: f32 },
    /// Index into [`BettingTree::decisions`].
    Decision(u32),
}

/// A decision node.
#[derive(Clone, Copy, Debug)]
pub struct Decision {
    pub street: u8,
    pub player: u8,
    /// Number of actions.
    pub n: u8,
    /// Children are `children[first_child..first_child + n]`.
    pub first_child: u32,
    /// Offset of this node's values: action `a` in bucket `b` is at
    /// `offset + a * buckets + b`.
    pub offset: usize,
    /// Betting sequence (the infoset key without street and bucket).
    pub seq: Seq,
}

/// The abstract betting tree with table offsets.
#[derive(Clone)]
pub struct BettingTree {
    pub decisions: Vec<Decision>,
    pub children: Vec<Node>,
    /// Abstract index of the action leading to each of `children`.
    pub indices: Vec<u8>,
    pub root: Node,
    pub buckets: [u32; 4],
    /// Total number of (infoset, action) values.
    pub values: usize,
    pub infosets: u64,
    pub max_actions: usize,
    pub max_depth: usize,
}

impl BettingTree {
    pub fn new(config: &SolverConfig) -> Result<BettingTree, String> {
        config.validate()?;
        let deck: Vec<Card> = (0..52).collect();
        let root = GameState::new_hand(&config.game, 0, &deck).map_err(|e| e.to_string())?;
        Self::from_state(&root, &config.actions, config.cards.buckets, Seq::EMPTY, &[])
    }

    /// The tree below `root` (a decision), whose betting sequence is `seq`.
    /// `buckets` sets the table widths. The actions in `path`, taken from the
    /// root on, are part of the tree even where the abstraction lacks them.
    pub(crate) fn from_state(
        root: &GameState,
        actions: &ActionAbstraction,
        buckets: [u32; 4],
        seq: Seq,
        path: &[Action],
    ) -> Result<BettingTree, String> {
        let mut t = BettingTree {
            decisions: Vec::new(),
            children: Vec::new(),
            indices: Vec::new(),
            root: Node::Showdown { amount: 0.0 },
            buckets,
            values: 0,
            infosets: 0,
            max_actions: 0,
            max_depth: 0,
        };
        t.root = t.build(actions, root, seq, 0, Some(path))?;
        Ok(t)
    }

    fn build(
        &mut self,
        actions: &ActionAbstraction,
        s: &GameState,
        seq: Seq,
        depth: usize,
        path: Option<&[Action]>,
    ) -> Result<Node, String> {
        let bb = s.big_blind() as f32;
        if s.is_terminal() {
            let c = s.contributed();
            let f = s.folded();
            return Ok(match (f[0], f[1]) {
                (true, _) => Node::Fold { folder: 0, amount: c[0] as f32 / bb },
                (_, true) => Node::Fold { folder: 1, amount: c[1] as f32 / bb },
                _ => Node::Showdown { amount: c[0].min(c[1]) as f32 / bb },
            });
        }
        let list = tree_actions(actions, s, path);
        let n = list.len;
        let street = s.street();
        let id = self.decisions.len();
        if id > u32::MAX as usize / 2 {
            return Err("betting tree too large".into());
        }
        let first_child = self.children.len();
        let rows = self.buckets[street] as usize;
        self.decisions.push(Decision {
            street: street as u8,
            player: s.current_player().expect("non-terminal") as u8,
            n: n as u8,
            first_child: first_child as u32,
            offset: self.values,
            seq,
        });
        self.values += rows * n;
        self.infosets += rows as u64;
        self.max_actions = self.max_actions.max(n);
        self.max_depth = self.max_depth.max(depth + 1);
        self.children.resize(first_child + n, Node::Showdown { amount: 0.0 });
        self.indices.extend_from_slice(list.indices());
        for k in 0..n {
            let child = s.child(list.action[k]).map_err(|e| e.to_string())?;
            let path = path.and_then(|p| p.split_first()).filter(|(a, _)| **a == list.action[k]).map(|(_, p)| p);
            let node = self.build(actions, &child, seq.push(list.index[k]), depth + 1, path)?;
            self.children[first_child + k] = node;
        }
        Ok(Node::Decision(id as u32))
    }

    pub(crate) fn max_buckets(&self) -> u32 {
        *self.buckets.iter().max().expect("four streets")
    }

    #[inline]
    pub fn children_of(&self, d: &Decision) -> &[Node] {
        &self.children[d.first_child as usize..d.first_child as usize + d.n as usize]
    }

    /// Decision node with betting sequence `seq`, if any.
    pub fn find(&self, seq: Seq) -> Option<u32> {
        // Children are few; walk from the root.
        let mut node = self.root;
        let mut prefix = Seq::EMPTY;
        for idx in seq.indices() {
            let Node::Decision(id) = node else { return None };
            let d = &self.decisions[id as usize];
            prefix = prefix.push(idx);
            node = *self.children_of(d).iter().find(|c| match c {
                Node::Decision(j) => self.decisions[*j as usize].seq == prefix,
                _ => false,
            })?;
        }
        match node {
            Node::Decision(id) => Some(id),
            _ => None,
        }
    }
}

/// Abstract index of a played action that resembles no abstract one.
pub(crate) const OFF_TREE: u8 = 15;

/// Actions of a tree node at `s`: the abstract ones, plus the first action of
/// `path` when it is not among them (an observed bet of an unknown size). That
/// one gets the abstract index of the nearest known size.
pub(crate) fn tree_actions(actions: &ActionAbstraction, s: &GameState, path: Option<&[Action]>) -> ActionList {
    let mut list = actions.legal(s);
    if let Some(&a) = path.and_then(|p| p.first()) {
        if list.position_of_action(a).is_none() {
            list.index[list.len] = actions.translate(s, s, a, 0.5).unwrap_or(OFF_TREE);
            list.action[list.len] = a;
            list.len += 1;
        }
    }
    list
}

// ----------------------------------------------------------------------
// Shared tables
// ----------------------------------------------------------------------

/// `f32` storage shared between threads. Access goes through the per-node
/// locks of [`Core`], or through `&mut`.
struct SharedValues(Box<[UnsafeCell<f32>]>);

// SAFETY: all shared access is to one decision node's range while holding
// that node's lock (see `Core::lock`).
unsafe impl Sync for SharedValues {}

impl SharedValues {
    fn zeroed(n: usize) -> SharedValues {
        // SAFETY: `UnsafeCell<f32>` has the layout of `f32`, for which all
        // zero bytes are valid; `vec![0.0; n]` allocates zeroed pages lazily.
        let v: Box<[f32]> = vec![0.0f32; n].into_boxed_slice();
        advise_huge_pages(&v);
        SharedValues(unsafe { Box::from_raw(Box::into_raw(v) as *mut [UnsafeCell<f32>]) })
    }

    /// # Safety
    /// The caller must hold the lock of the node that owns `off..off + n`.
    #[inline]
    #[allow(clippy::mut_from_ref)]
    unsafe fn range(&self, off: usize, n: usize) -> &mut [f32] {
        debug_assert!(off + n <= self.0.len());
        std::slice::from_raw_parts_mut(self.0.as_ptr().add(off) as *mut f32, n)
    }

    fn as_mut(&mut self) -> &mut [f32] {
        let n = self.0.len();
        // SAFETY: `&mut self` is exclusive.
        unsafe { self.range(0, n) }
    }
}

/// Ask the kernel to back a large, still untouched table with huge pages.
/// Otherwise the first minutes of a run go into millions of page faults.
#[cfg(target_os = "linux")]
fn advise_huge_pages(v: &[f32]) {
    extern "C" {
        fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
    }
    const PAGE: usize = 4096;
    const MADV_HUGEPAGE: i32 = 14;
    let start = (v.as_ptr() as usize).next_multiple_of(PAGE);
    let end = (v.as_ptr() as usize + std::mem::size_of_val(v)) / PAGE * PAGE;
    if end > start {
        // SAFETY: the range is page-aligned memory owned by `v`, and the
        // advice does not change its contents. Failure is harmless.
        unsafe { madvise(start as *mut _, end - start, MADV_HUGEPAGE) };
    }
}

#[cfg(not(target_os = "linux"))]
fn advise_huge_pages(_: &[f32]) {}

// ----------------------------------------------------------------------
// Deals
// ----------------------------------------------------------------------

/// The card abstraction as whole-board rows.
pub struct RangeCards {
    preflop: Vec<u16>,
    rows: [BucketRows; 3],
}

impl RangeCards {
    pub fn new(cards: &CardAbstraction, threads: usize) -> RangeCards {
        let preflop = HAND_CARDS.iter().map(|&h| cards.bucket(0, h, &[]) as u16).collect();
        RangeCards { preflop, rows: [1, 2, 3].map(|s| BucketRows::new(s, cards, threads)) }
    }

    /// Like [`RangeCards::new`], but default buckets (which take a while to
    /// compute and depend on the spec alone) are shared with other users of
    /// the same spec in this process, as long as one of them is alive.
    pub fn shared(cards: &CardAbstraction, threads: usize) -> Arc<RangeCards> {
        static CACHE: Mutex<Vec<(CardAbstractionSpec, Weak<RangeCards>)>> = Mutex::new(Vec::new());
        if cards.spec.tables.iter().any(|t| t.is_some()) {
            return Arc::new(RangeCards::new(cards, threads));
        }
        let mut cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
        cache.retain(|(_, c)| c.strong_count() > 0);
        if let Some(c) = cache.iter().find(|(s, _)| *s == cards.spec).and_then(|(_, c)| c.upgrade()) {
            return c;
        }
        let new = Arc::new(RangeCards::new(cards, threads));
        cache.push((cards.spec.clone(), Arc::downgrade(&new)));
        new
    }

    /// Bucket of every hand on `board` (exactly the cards of `street`), by
    /// hand index; `None` for hands that share a card with the board.
    pub(crate) fn hand_buckets(&self, street: usize, board: &[Card]) -> Vec<Option<u16>> {
        if street == 0 {
            return self.preflop.iter().map(|&b| Some(b)).collect();
        }
        let row = self.rows[street - 1].row(board);
        HAND_CARDS.iter().map(|&h| Some(row.get(h)).filter(|&b| b != BLOCKED)).collect()
    }

    pub fn memory_bytes(&self) -> u64 {
        self.rows.iter().map(|r| r.memory_bytes()).sum()
    }
}

/// Bucket of each hand on one street. Entries are below the street's bucket
/// count (`DealBuckets::set`), which the unchecked indexing below relies on.
type Buckets = [u16; H];

/// Everything about one sampled board that the traversals need. Hands are
/// numbered `0..1081` by increasing showdown strength.
pub(crate) struct Deal {
    pub(crate) ranked: Vec<(HandRank, u16)>,
    c0: [u8; H],
    c1: [u8; H],
    /// Ends of the groups of equal strength.
    groups: Vec<u32>,
}

/// Buckets of all hands of a [`Deal`], per street.
pub(crate) struct DealBuckets([Buckets; 4]);

/// Where hands get their buckets: the rows of a card abstraction, except that
/// on street `exact` every hand is its own bucket (its hand index).
#[derive(Clone)]
pub struct CardView {
    pub(crate) rows: Arc<RangeCards>,
    pub(crate) exact: Option<usize>,
}

impl Deal {
    pub(crate) fn new() -> Deal {
        Deal { ranked: Vec::with_capacity(H), c0: [0; H], c1: [0; H], groups: Vec::with_capacity(H) }
    }

    pub(crate) fn set(&mut self, board: &[Card]) {
        ranked_hands(board, &mut self.ranked);
        assert_eq!(self.ranked.len(), H);
        self.groups.clear();
        for (i, &(r, h)) in self.ranked.iter().enumerate() {
            let [a, b] = HAND_CARDS[h as usize];
            self.c0[i] = a;
            self.c1[i] = b;
            if i > 0 && self.ranked[i - 1].0 != r {
                self.groups.push(i as u32);
            }
        }
        self.groups.push(H as u32);
    }
}

impl DealBuckets {
    pub(crate) fn set(&mut self, deal: &Deal, view: &CardView, counts: &[u32; 4], board: &[Card]) {
        let cards = &*view.rows;
        for street in 0..4 {
            let out = &mut self.0[street];
            if view.exact == Some(street) {
                for (x, &(_, h)) in out.iter_mut().zip(&deal.ranked) {
                    *x = h;
                }
            } else if street == 0 {
                for (x, &(_, h)) in out.iter_mut().zip(&deal.ranked) {
                    *x = cards.preflop[h as usize];
                }
            } else {
                let row = cards.rows[street - 1].row(&board[..board_len(street)]);
                for (i, x) in out.iter_mut().enumerate() {
                    *x = row.get([deal.c0[i], deal.c1[i]]);
                }
            }
            assert!(out.iter().all(|&b| (b as u32) < counts[street]), "bucket out of range");
        }
    }
}

/// Reach weights of the opponent's hands, with terminal values cached.
pub(crate) struct Reach {
    pub(crate) r: HandVec,
    /// Per traverser hand: opponent mass that does not share a card with it.
    live: HandVec,
    /// Per traverser hand: beaten minus beating opponent mass.
    edge: HandVec,
    has_live: bool,
    has_edge: bool,
}

impl Reach {
    pub(crate) fn new() -> Reach {
        Reach { r: [0.0; H], live: [0.0; H], edge: [0.0; H], has_live: false, has_edge: false }
    }

    /// Uniform range, scaled so that every hand faces a total mass of 1.
    fn reset(&mut self) {
        self.r = [1.0 / 990.0; H];
        self.has_live = false;
        self.has_edge = false;
    }

    /// Load the weights of a range over all 1,326 hands.
    pub(crate) fn load(&mut self, deal: &Deal, range: &[f32]) {
        for (x, &(_, h)) in self.r.iter_mut().zip(&deal.ranked) {
            *x = range[h as usize];
        }
        self.has_live = false;
        self.has_edge = false;
    }

    /// Become the reach after `from` plays an action with probability `p` per
    /// bucket, times `scale`.
    fn act(&mut self, from: &Reach, p: &[f32], buckets: &Buckets, scale: f32) {
        for i in 0..H {
            debug_assert!((buckets[i] as usize) < p.len());
            // SAFETY: `p` has one entry per bucket (`DealBuckets::set`).
            self.r[i] = from.r[i] * unsafe { *p.get_unchecked(buckets[i] as usize) } * scale;
        }
        self.has_live = false;
        self.has_edge = false;
    }

    pub(crate) fn live(&mut self, deal: &Deal) -> &HandVec {
        if !self.has_live {
            // Alternating accumulators: neighbouring hands often share a
            // card, and one table would serialize those additions.
            let mut parts = [[0.0f32; 64]; 4];
            for i in 0..H {
                let x = self.r[i];
                parts[i & 1][(deal.c0[i] & 63) as usize] += x;
                parts[2 + (i & 1)][(deal.c1[i] & 63) as usize] += x;
            }
            let mut card = [0.0f32; 64];
            for (c, x) in card.iter_mut().enumerate() {
                *x = parts[0][c] + parts[1][c] + parts[2][c] + parts[3][c];
            }
            // Every hand is in two card sums.
            let total = 0.5 * card.iter().sum::<f32>();
            for i in 0..H {
                let (a, b) = ((deal.c0[i] & 63) as usize, (deal.c1[i] & 63) as usize);
                self.live[i] = total - card[a] - card[b] + self.r[i];
            }
            self.has_live = true;
        }
        &self.live
    }

    pub(crate) fn edge(&mut self, deal: &Deal) -> &HandVec {
        if !self.has_edge {
            self.live(deal);
            let mut total = 0.0f32;
            let mut card = [0.0f32; 64];
            let mut start = 0usize;
            for &end in &deal.groups {
                let end = end as usize;
                for i in start..end {
                    let (a, b) = ((deal.c0[i] & 63) as usize, (deal.c1[i] & 63) as usize);
                    self.edge[i] = total - card[a] - card[b];
                }
                for i in start..end {
                    let x = self.r[i];
                    total += x;
                    card[(deal.c0[i] & 63) as usize] += x;
                    card[(deal.c1[i] & 63) as usize] += x;
                }
                for i in start..end {
                    let (a, b) = ((deal.c0[i] & 63) as usize, (deal.c1[i] & 63) as usize);
                    // (weaker) - (stronger) = weaker + not-stronger - live
                    self.edge[i] += total - card[a] - card[b] + self.r[i] - self.live[i];
                }
                start = end;
            }
            self.has_edge = true;
        }
        &self.edge
    }
}

/// Scratch space of one tree level. Bucket tables are laid out like the
/// solver's: action by action, one value per bucket.
pub(crate) struct Frame {
    /// Strategy per action and bucket.
    sigma: Vec<f32>,
    /// Regret updates per action and bucket.
    delta: Vec<f32>,
    /// Reach per bucket (plus working space).
    mass: Vec<f32>,
    /// Child values per action and hand.
    vals: Vec<HandVec>,
    reach: Box<Reach>,
}

/// Per-thread working memory.
pub(crate) struct Worker {
    pub(crate) deal: Box<Deal>,
    /// The solver's buckets, and the opponent's when they differ.
    pub(crate) buckets: Box<[DealBuckets; 2]>,
    pub(crate) frames: Vec<Frame>,
    pub(crate) reach: Box<Reach>,
    pub(crate) out: Box<HandVec>,
}

impl Worker {
    /// Working memory for `tree`, with room for `max_buckets` per street.
    pub(crate) fn new(tree: &BettingTree, max_buckets: u32) -> Worker {
        let buckets = max_buckets as usize;
        let frames = (0..tree.max_depth + 1)
            .map(|_| Frame {
                sigma: vec![0.0; tree.max_actions * buckets],
                delta: vec![0.0; tree.max_actions * buckets],
                mass: vec![0.0; 4 * buckets],
                vals: vec![[0.0; H]; tree.max_actions],
                reach: Box::new(Reach::new()),
            })
            .collect();
        Worker {
            deal: Box::new(Deal::new()),
            buckets: Box::new([(); 2].map(|_| DealBuckets([[0; H]; 4]))),
            frames,
            reach: Box::new(Reach::new()),
            out: Box::new([0.0; H]),
        }
    }
}

/// Regret matching in every bucket at once: `sigma` holds `n` runs of `b`
/// regrets on entry and probabilities on return. `sum` is working space.
fn regret_matching_buckets(sigma: &mut [f32], b: usize, sum: &mut [f32]) {
    let uniform = b as f32 / sigma.len() as f32;
    let sum = &mut sum[..b];
    sum.fill(0.0);
    for run in sigma.chunks_exact_mut(b) {
        for (x, s) in run.iter_mut().zip(sum.iter_mut()) {
            *x = x.max(0.0);
            *s += *x;
        }
    }
    for s in sum.iter_mut() {
        *s = if *s > 0.0 { 1.0 / *s } else { 0.0 };
    }
    for run in sigma.chunks_exact_mut(b) {
        for (x, &inv) in run.iter_mut().zip(sum.iter()) {
            *x = if inv > 0.0 { *x * inv } else { uniform };
        }
    }
}

/// The traverser's node: `out[i] = sum_a sigma[a][i] * vals[a][i]` for every
/// hand `i`, and the regrets `vals[a][i] - out[i]` summed per bucket.
fn node_values<const N: usize>(
    sigma: &[f32],
    vals: &[HandVec],
    buckets: &Buckets,
    b: usize,
    out: &mut HandVec,
    delta: &mut [f32],
) {
    let sigma: [&[f32]; N] = std::array::from_fn(|a| &sigma[a * b..(a + 1) * b]);
    let vals: [&HandVec; N] = std::array::from_fn(|a| &vals[a]);
    delta[..N * b].fill(0.0);
    let mut runs = delta.chunks_exact_mut(b);
    let delta: [&mut [f32]; N] = std::array::from_fn(|_| runs.next().unwrap());
    for i in 0..H {
        let j = buckets[i] as usize;
        let mut v = 0.0;
        for a in 0..N {
            debug_assert!(j < b);
            // SAFETY: `j < b`, the length of every run (`DealBuckets::set`).
            v += unsafe { *sigma[a].get_unchecked(j) } * vals[a][i];
        }
        out[i] = v;
        for a in 0..N {
            // SAFETY: as above.
            unsafe { *delta[a].get_unchecked_mut(j) += vals[a][i] - v };
        }
    }
}

/// [`node_values`] for `n` actions.
fn node_values_n(
    n: usize,
    sigma: &[f32],
    vals: &[HandVec],
    buckets: &Buckets,
    b: usize,
    out: &mut HandVec,
    delta: &mut [f32],
) {
    macro_rules! dispatch {
        ($($k:literal)*) => {
            match n {
                $($k => node_values::<$k>(sigma, vals, buckets, b, out, delta),)*
                _ => unreachable!("at most 16 abstract actions"),
            }
        };
    }
    dispatch!(1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16)
}

/// `out[i] += p[bucket of i] * v[i]`.
fn add_weighted(out: &mut HandVec, p: &[f32], v: &HandVec, buckets: &Buckets) {
    for i in 0..H {
        debug_assert!((buckets[i] as usize) < p.len());
        // SAFETY: `p` has one entry per bucket (`DealBuckets::set`).
        out[i] += unsafe { *p.get_unchecked(buckets[i] as usize) } * v[i];
    }
}

/// Sum the hands' reach per bucket into `mass[..b]` (`mass` holds `4 * b`).
fn bucket_mass(mass: &mut [f32], r: &HandVec, buckets: &Buckets, b: usize) {
    let mass = &mut mass[..4 * b];
    mass.fill(0.0);
    // Neighbouring hands often share a bucket; four alternating tables keep
    // the additions independent.
    for i in 0..H {
        let j = (i & 3) * b + buckets[i] as usize;
        debug_assert!((buckets[i] as usize) < b);
        // SAFETY: `buckets[i] < b` (`DealBuckets::set`), so `j < 4 * b`.
        unsafe { *mass.get_unchecked_mut(j) += r[i] };
    }
    let (m0, rest) = mass.split_at_mut(b);
    let (m1, rest) = rest.split_at(b);
    let (m2, m3) = rest.split_at(b);
    for j in 0..b {
        m0[j] += m1[j] + m2[j] + m3[j];
    }
}

/// Dot product with independent partial sums, so that it vectorizes.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0.0f32; 16];
    let (ca, cb) = (a.chunks_exact(16), b.chunks_exact(16));
    let tail: f32 = ca.remainder().iter().zip(cb.remainder()).map(|(x, y)| x * y).sum();
    for (x, y) in ca.zip(cb) {
        for k in 0..16 {
            acc[k] += x[k] * y[k];
        }
    }
    acc.iter().sum::<f32>() + tail
}

/// Sample an action of a range with bucket masses `mass` and strategy
/// `sigma`: the action, and `1 / probability`. Half of the samples go to
/// `prefer`, if the range plays it. `None` for an empty range.
fn sample_action(sigma: &[f32], mass: &[f32], prefer: Option<usize>, rng: &mut Rng) -> Option<(usize, f32)> {
    let mut q = [0.0f64; 16];
    let mut n = 0;
    for run in sigma.chunks_exact(mass.len()) {
        q[n] = dot(mass, run) as f64;
        n += 1;
    }
    let mut total: f64 = q[..n].iter().sum();
    if let Some(k) = prefer.filter(|&k| q[k] > 0.0) {
        q[k] += total;
        total *= 2.0;
    }
    let mut u = rng.uniform() * total;
    let mut pick = None;
    for (k, &qk) in q[..n].iter().enumerate() {
        if qk > 0.0 {
            pick = Some((k, (total / qk) as f32));
            if u < qk {
                break;
            }
            u -= qk;
        }
    }
    pick
}

// ----------------------------------------------------------------------
// Trainer
// ----------------------------------------------------------------------

/// Smallest probability of the actions that were really taken.
const TREMBLE: f32 = 0.02;

/// How much an iteration counts in the regrets and in the average strategy.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Weights {
    pub(crate) regret: f32,
    pub(crate) strategy: f32,
}

/// Regrets and strategy sums on a betting tree, and the traversal that
/// updates them: what full training and subgame solving share.
pub(crate) struct Core {
    pub(crate) tree: BettingTree,
    regrets: SharedValues,
    sums: SharedValues,
    locks: Box<[Mutex<()>]>,
    /// When set, the opponent always plays this strategy and only the
    /// traverser learns: solving then converges to a best response.
    pub(crate) fixed: Option<Contender>,
    /// Nodes whose strategy was already played and may not change (laid out
    /// like the node's table).
    pub(crate) played: HashMap<u32, Vec<f32>>,
    /// Nodes that were passed in the real hand, with the action taken there.
    /// What follows it is what the solve is for, so at least half of the
    /// samples take it, and unless the node's strategy is in `played`, its
    /// player takes it with every hand at least a share [`TREMBLE`] of the
    /// time. Otherwise a solution that never plays the action would leave the
    /// answer to it untrained.
    pub(crate) passed: HashMap<u32, usize>,
    /// Explore every opponent action instead of sampling one.
    pub(crate) expand: bool,
    /// Clip regrets at zero (regret matching+). Only without sampling.
    pub(crate) clip: bool,
}

impl Core {
    pub(crate) fn new(tree: BettingTree) -> Core {
        Core {
            regrets: SharedValues::zeroed(tree.values),
            sums: SharedValues::zeroed(tree.values),
            locks: tree.decisions.iter().map(|_| Mutex::new(())).collect(),
            tree,
            fixed: None,
            played: HashMap::new(),
            passed: HashMap::new(),
            expand: false,
            clip: false,
        }
    }

    pub(crate) fn worker(&self) -> Worker {
        let mine = self.tree.max_buckets();
        Worker::new(&self.tree, self.fixed.as_ref().map_or(mine, |f| mine.max(f.tree.max_buckets())))
    }

    #[inline]
    fn lock(&self, id: u32) -> std::sync::MutexGuard<'_, ()> {
        self.locks[id as usize].lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Counterfactual values (big blinds) of all hands of player `me` at
    /// `node`, written to `out`; updates `me`'s regrets and the opponent's
    /// strategy sums on the way.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn traverse(
        &self,
        node: Node,
        me: u8,
        weights: Weights,
        deal: &Deal,
        buckets: &[DealBuckets; 2],
        reach: &mut Reach,
        frames: &mut [Frame],
        rng: &mut Rng,
        nodes: &mut u64,
        out: &mut HandVec,
    ) {
        *nodes += 1;
        let id = match node {
            Node::Fold { folder, amount } => {
                let x = if folder == me { -amount } else { amount };
                let live = reach.live(deal);
                for (o, &l) in out.iter_mut().zip(live) {
                    *o = x * l;
                }
                return;
            }
            Node::Showdown { amount } => {
                let edge = reach.edge(deal);
                for (o, &e) in out.iter_mut().zip(edge) {
                    *o = amount * e;
                }
                return;
            }
            Node::Decision(id) => id,
        };
        let fixed = self.fixed.as_ref().filter(|_| self.tree.decisions[id as usize].player != me);
        let tree = fixed.map_or(&self.tree, |f| &f.tree);
        let d = &tree.decisions[id as usize];
        let n = d.n as usize;
        let hands = &buckets[fixed.is_some() as usize].0[d.street as usize];
        let b = tree.buckets[d.street as usize] as usize;
        let size = n * b;
        let (frame, rest) = frames.split_first_mut().expect("one frame per level");
        let Frame { sigma, delta, mass, vals, reach: next } = frame;
        let sigma = &mut sigma[..size];

        let played = if self.played.is_empty() { None } else { self.played.get(&id).map(|p| &p[..]) };
        let passed = if self.passed.is_empty() { None } else { self.passed.get(&id).copied() };
        let tremble = |sigma: &mut [f32]| {
            if let Some(taken) = passed {
                for (k, run) in sigma.chunks_exact_mut(b).enumerate() {
                    let floor = if k == taken { TREMBLE } else { 0.0 };
                    run.iter_mut().for_each(|x| *x = *x * (1.0 - TREMBLE) + floor);
                }
            }
        };
        if d.player == me {
            if let Some(p) = played {
                sigma.copy_from_slice(p);
            } else {
                {
                    let _guard = self.lock(id);
                    // SAFETY: this node's lock is held.
                    sigma.copy_from_slice(unsafe { self.regrets.range(d.offset, size) });
                }
                regret_matching_buckets(sigma, b, mass);
                tremble(sigma);
            }
            for (k, &child) in self.tree.children_of(d).iter().enumerate() {
                self.traverse(child, me, weights, deal, buckets, reach, rest, rng, nodes, &mut vals[k]);
            }
            if played.is_some() {
                *out = [0.0; H];
                for (run, v) in sigma.chunks_exact(b).zip(vals.iter()) {
                    add_weighted(out, run, v, hands);
                }
                return;
            }
            node_values_n(n, sigma, vals, hands, b, out, delta);
            let _guard = self.lock(id);
            // SAFETY: this node's lock is held.
            let table = unsafe { self.regrets.range(d.offset, size) };
            let floor = if self.clip { 0.0 } else { f32::NEG_INFINITY };
            for (x, &y) in table.iter_mut().zip(delta.iter()) {
                *x = (*x + weights.regret * y).max(floor);
            }
        } else {
            if let Some(p) = played.or(fixed.map(|f| &f.profile.p[d.offset..d.offset + size])) {
                sigma.copy_from_slice(p);
                bucket_mass(mass, &reach.r, hands, b);
            } else {
                let _guard = self.lock(id);
                // SAFETY: this node's lock is held.
                sigma.copy_from_slice(unsafe { self.regrets.range(d.offset, size) });
                regret_matching_buckets(sigma, b, mass);
                tremble(sigma);
                bucket_mass(mass, &reach.r, hands, b);
                // SAFETY: as above.
                let table = unsafe { self.sums.range(d.offset, size) };
                for (row, run) in table.chunks_exact_mut(b).zip(sigma.chunks_exact(b)) {
                    for ((x, &p), &m) in row.iter_mut().zip(run).zip(mass.iter()) {
                        *x += weights.strategy * m * p;
                    }
                }
            }
            let children = self.tree.children_of(d);
            if self.expand {
                *out = [0.0; H];
                for (k, &child) in children.iter().enumerate() {
                    let run = &sigma[k * b..(k + 1) * b];
                    if dot(run, &mass[..b]) > 0.0 {
                        next.act(reach, run, hands, 1.0);
                        self.traverse(child, me, weights, deal, buckets, next, rest, rng, nodes, &mut vals[0]);
                        for (o, &v) in out.iter_mut().zip(&vals[0]) {
                            *o += v;
                        }
                    }
                }
                return;
            }
            // A fold ends the hand at a known price, so its share of the
            // range is valued exactly and only the other actions are sampled.
            let mut fold = false;
            if d.street >= EXACT_FOLDS_FROM {
                if let Some(k) = children.iter().position(|c| matches!(c, Node::Fold { .. })) {
                    let run = &mut sigma[k * b..(k + 1) * b];
                    if dot(run, &mass[..b]) > 0.0 {
                        next.act(reach, run, hands, 1.0);
                        self.traverse(children[k], me, weights, deal, buckets, next, rest, rng, nodes, &mut vals[0]);
                        fold = true;
                    }
                    run.fill(0.0);
                }
            }
            match sample_action(sigma, &mass[..b], passed, rng) {
                Some((k, scale)) => {
                    next.act(reach, &sigma[k * b..(k + 1) * b], hands, scale);
                    self.traverse(children[k], me, weights, deal, buckets, next, rest, rng, nodes, out);
                }
                None => *out = [0.0; H],
            }
            if fold {
                for (o, &v) in out.iter_mut().zip(&vals[0]) {
                    *o += v;
                }
            }
        }
    }

    /// Average strategy (`average`) or current regret-matching strategy.
    /// Infosets without data fall back to the regrets, then to uniform.
    pub fn profile(&mut self, average: bool) -> Profile {
        let mut p = vec![0.0f32; self.tree.values];
        let regrets = &*self.regrets.as_mut();
        let sums = &*self.sums.as_mut();
        self.tree.for_each_row(|_, _, row| {
            let mut x = [0.0f32; 16];
            let probs = if average { row.normalized(sums, &mut x) } else { None };
            let probs = probs.unwrap_or_else(|| row.matched(regrets, &mut x).0);
            row.write(&mut p, probs);
        });
        Profile { p }
    }

    /// Start from a known strategy instead of from scratch: give the actions
    /// at node `id` regrets proportional to `probs` (laid out like the node's
    /// table).
    pub(crate) fn seed(&mut self, id: u32, probs: impl Iterator<Item = f32>, scale: f32) {
        let offset = self.tree.decisions[id as usize].offset;
        for (x, p) in self.regrets.as_mut()[offset..].iter_mut().zip(probs) {
            *x = p * scale;
        }
    }

    /// Average strategy at one node, laid out like the node's table; the
    /// current strategy in buckets without data.
    pub(crate) fn node_average(&mut self, id: u32) -> Vec<f32> {
        let d = self.tree.decisions[id as usize];
        let size = d.n as usize * self.tree.buckets[d.street as usize] as usize;
        let mut p = vec![0.0f32; size];
        let regrets = &*self.regrets.as_mut();
        let sums = &*self.sums.as_mut();
        for b in 0..self.tree.buckets[d.street as usize] {
            let row = self.tree.row(&d, b);
            let mut x = [0.0f32; 16];
            let probs = row.normalized(sums, &mut x).unwrap_or_else(|| row.matched(regrets, &mut x).0);
            Row { start: b as usize, ..row }.write(&mut p, probs);
        }
        p
    }

    /// The action with the highest regret at every infoset.
    pub fn greedy(&mut self) -> Profile {
        let mut p = vec![0.0f32; self.tree.values];
        let regrets = &*self.regrets.as_mut();
        self.tree.for_each_row(|_, _, row| {
            let best = row.indices().reduce(|x, y| if regrets[y] > regrets[x] { y } else { x });
            p[best.expect("at least one action")] = 1.0;
        });
        Profile { p }
    }
}

const CKPT_MAGIC: &[u8; 8] = b"PBRANGE1";

/// Range-based MCCFR trainer. See the module docs.
pub struct RangeTrainer {
    pub config: SolverConfig,
    core: Core,
    cards: CardView,
    iteration: AtomicU64,
    nodes: AtomicU64,
    pub meta: String,
    pub last_run: RunStats,
    last_checkpoint: Option<Instant>,
    pub total_seconds: f64,
}

impl RangeTrainer {
    pub fn new(config: SolverConfig, threads: usize) -> Result<RangeTrainer, String> {
        config.validate()?;
        let cards = CardAbstraction::new(config.cards.clone())?;
        Self::with_cards(config, RangeCards::shared(&cards, threads))
    }

    /// Use prepared bucket rows, which must come from `config.cards`.
    pub fn with_cards(config: SolverConfig, cards: Arc<RangeCards>) -> Result<RangeTrainer, String> {
        let core = Core::new(BettingTree::new(&config)?);
        Ok(RangeTrainer {
            config,
            core,
            cards: CardView { rows: cards, exact: None },
            iteration: AtomicU64::new(0),
            nodes: AtomicU64::new(0),
            meta: String::new(),
            last_run: RunStats::default(),
            last_checkpoint: None,
            total_seconds: 0.0,
        })
    }

    /// Restart training against a fixed opponent strategy. The regrets then
    /// lead to a best response, read with [`RangeTrainer::greedy`].
    /// The opponent may use another card abstraction.
    pub fn respond_to(&mut self, opponent: Contender) -> Result<(), String> {
        opponent.check_same_tree(&self.core.tree)?;
        self.core.regrets.as_mut().fill(0.0);
        self.core.sums.as_mut().fill(0.0);
        self.iteration.store(0, Ordering::Relaxed);
        self.core.fixed = Some(opponent);
        Ok(())
    }

    pub fn tree(&self) -> &BettingTree {
        &self.core.tree
    }

    pub fn iterations(&self) -> u64 {
        self.iteration.load(Ordering::Relaxed)
    }

    pub fn nodes(&self) -> u64 {
        self.nodes.load(Ordering::Relaxed)
    }

    /// Bytes of the regret and strategy tables plus the bucket rows.
    pub fn memory_bytes(&self) -> u64 {
        self.core.tree.values as u64 * 8 + self.cards.rows.memory_bytes()
    }

    fn sample_board(rng: &mut Rng) -> [Card; 5] {
        let mut deck = fresh_deck();
        rng.partial_shuffle(&mut deck, 5);
        [deck[0], deck[1], deck[2], deck[3], deck[4]]
    }

    fn iterate(&self, t: u64, w: &mut Worker) -> u64 {
        let mut rng = Rng::new(self.config.seed ^ t.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let board = Self::sample_board(&mut rng);
        w.deal.set(&board);
        w.buckets[0].set(&w.deal, &self.cards, &self.core.tree.buckets, &board);
        if let Some(f) = &self.core.fixed {
            w.buckets[1].set(&w.deal, &f.cards, &f.tree.buckets, &board);
        }
        let weight =
            if self.config.lcfr_discount_every == 0 { 1.0 } else { (t.min(self.config.lcfr_stop) + 1) as f32 * 1e-3 };
        let mut nodes = 0;
        for me in 0..2 {
            w.reach.reset();
            self.core.traverse(
                self.core.tree.root,
                me,
                Weights { regret: weight, strategy: weight },
                &w.deal,
                &w.buckets,
                &mut w.reach,
                &mut w.frames,
                &mut rng,
                &mut nodes,
                &mut w.out,
            );
        }
        nodes
    }

    /// Run `iterations` more iterations (one board, one traversal per
    /// player) on `threads` threads; `keep_going` is polled about four times
    /// a second. Checkpoints are written between batches.
    pub fn run(
        &mut self,
        iterations: u64,
        threads: usize,
        mut keep_going: impl FnMut() -> bool,
    ) -> Result<RunStats, String> {
        let threads = threads.max(1);
        let start = Instant::now();
        self.last_checkpoint.get_or_insert(start);
        let t0 = self.iterations();
        let target = t0 + iterations;
        let nodes0 = self.nodes();
        let mut workers: Vec<Worker> = (0..threads).map(|_| self.core.worker()).collect();
        let mut t = t0;
        while t < target {
            let deadline = Instant::now() + std::time::Duration::from_millis(250);
            let next = AtomicU64::new(t);
            let stop = AtomicBool::new(false);
            let this: &RangeTrainer = &*self;
            std::thread::scope(|scope| {
                for w in workers.iter_mut() {
                    let (next, stop) = (&next, &stop);
                    scope.spawn(move || {
                        let mut local = 0u64;
                        while !stop.load(Ordering::Relaxed) {
                            let it = next.fetch_add(1, Ordering::Relaxed);
                            if it >= target {
                                break;
                            }
                            local += this.iterate(it, w);
                            if threads > 1 && Instant::now() >= deadline {
                                stop.store(true, Ordering::Relaxed);
                            }
                        }
                        this.nodes.fetch_add(local, Ordering::Relaxed);
                    });
                }
            });
            // Every index handed out below `target` was completed.
            t = next.load(Ordering::Relaxed).min(target);
            self.iteration.store(t, Ordering::Relaxed);
            if self.config.checkpoint_interval > 0.0 {
                if let Some(path) = self.config.checkpoint_path.clone() {
                    let last = self.last_checkpoint.unwrap_or(start);
                    if last.elapsed().as_secs_f64() >= self.config.checkpoint_interval {
                        self.save(&path)?;
                        self.last_checkpoint = Some(Instant::now());
                    }
                }
            }
            if !keep_going() {
                break;
            }
        }
        let stats =
            RunStats { iterations: t - t0, nodes: self.nodes() - nodes0, seconds: start.elapsed().as_secs_f64() };
        self.total_seconds += stats.seconds;
        self.last_run = stats;
        Ok(stats)
    }

    /// See [`Core::profile`]: the average or the current strategy.
    pub fn profile(&mut self, average: bool) -> Profile {
        self.core.profile(average)
    }

    /// The action with the highest regret at every infoset.
    pub fn greedy(&mut self) -> Profile {
        self.core.greedy()
    }

    /// `profile` (of this trainer's tree) as a [`Contender`].
    pub fn contender(&self, profile: Profile) -> Contender {
        assert_eq!(profile.p.len(), self.core.tree.values, "profile of another betting tree");
        Contender { tree: self.core.tree.clone(), cards: self.cards.clone(), profile }
    }

    /// `(regrets, strategy sums)` of an infoset.
    pub fn get(&self, street: usize, bucket: u32, seq: Seq) -> Option<(Vec<f32>, Vec<f32>)> {
        let id = self.core.tree.find(seq)?;
        let d = &self.core.tree.decisions[id as usize];
        if d.street as usize != street || bucket >= self.core.tree.buckets[street] {
            return None;
        }
        let row = self.core.tree.row(d, bucket);
        let _guard = self.core.lock(id);
        // SAFETY: this node's lock is held, and the row lies inside the node.
        let read = |t: &SharedValues| row.indices().map(|i| unsafe { t.range(i, 1)[0] }).collect();
        Some((read(&self.core.regrets), read(&self.core.sums)))
    }

    // -- persistence --------------------------------------------------

    /// Write a checkpoint: config, counters and both tables.
    pub fn save(&mut self, path: &str) -> Result<(), String> {
        if let Some(dir) = std::path::Path::new(path).parent() {
            if !dir.as_os_str().is_empty() {
                std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
            }
        }
        let tmp = format!("{path}.tmp");
        let io = |e: std::io::Error| format!("{path}: {e}");
        let mut head = Vec::new();
        head.extend_from_slice(CKPT_MAGIC);
        put_u32(&mut head, 1);
        let mut cfg = Vec::new();
        self.config.write_bin(&mut cfg);
        put_bytes(&mut head, &cfg);
        put_bytes(&mut head, self.meta.as_bytes());
        put_u64(&mut head, self.iterations());
        put_u64(&mut head, self.nodes());
        head.extend_from_slice(&self.total_seconds.to_le_bytes());
        put_u64(&mut head, self.core.tree.values as u64);
        let mut w = BufWriter::with_capacity(1 << 20, File::create(&tmp).map_err(io)?);
        w.write_all(&head).map_err(io)?;
        let mut buf = Vec::with_capacity(4 << 16);
        for table in [&mut self.core.regrets, &mut self.core.sums] {
            for block in table.as_mut().chunks(1 << 16) {
                buf.clear();
                buf.extend(block.iter().flat_map(|x| x.to_le_bytes()));
                w.write_all(&buf).map_err(io)?;
            }
        }
        w.flush().map_err(io)?;
        drop(w);
        std::fs::rename(&tmp, path).map_err(io)
    }

    /// True when `path` starts like a checkpoint of this solver.
    pub fn is_checkpoint(path: &str) -> bool {
        let mut magic = [0u8; 8];
        File::open(path).and_then(|mut f| f.read_exact(&mut magic)).is_ok() && &magic == CKPT_MAGIC
    }

    /// Load a checkpoint written by [`RangeTrainer::save`].
    pub fn load(path: &str, threads: usize) -> Result<RangeTrainer, String> {
        let io = |e: std::io::Error| format!("{path}: {e}");
        let mut r = BufReader::with_capacity(1 << 20, File::open(path).map_err(io)?);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic).map_err(io)?;
        if &magic != CKPT_MAGIC {
            return Err(format!("{path}: not a range-solver checkpoint"));
        }
        let version = read_u32(&mut r)?;
        if version != 1 {
            return Err(format!("{path}: unsupported checkpoint version {version}"));
        }
        let config = SolverConfig::read_bin(&mut ByteReader::new(&read_vec(&mut r)?))?;
        let meta = String::from_utf8(read_vec(&mut r)?).map_err(|_| "bad meta")?;
        let iterations = read_u64(&mut r)?;
        let nodes = read_u64(&mut r)?;
        let seconds = f64::from_bits(read_u64(&mut r)?);
        let values = read_u64(&mut r)?;
        let mut t = RangeTrainer::new(config, threads)?;
        if t.core.tree.values as u64 != values {
            return Err(format!("{path}: has {values} values, its betting tree needs {}", t.core.tree.values));
        }
        t.meta = meta;
        t.iteration.store(iterations, Ordering::Relaxed);
        t.nodes.store(nodes, Ordering::Relaxed);
        t.total_seconds = seconds;
        let mut buf = vec![0u8; 4 << 16];
        for table in [&mut t.core.regrets, &mut t.core.sums] {
            for block in table.as_mut().chunks_mut(1 << 16) {
                let bytes = &mut buf[..4 * block.len()];
                r.read_exact(bytes).map_err(io)?;
                for (x, b) in block.iter_mut().zip(bytes.chunks_exact(4)) {
                    *x = f32::from_le_bytes(b.try_into().unwrap());
                }
            }
        }
        Ok(t)
    }

    /// Write the average strategy as a compact strategy file (`PBSTRAT2`,
    /// see [`BlueprintStrategy`]). Infosets that were never reached use the
    /// current strategy, or are left out when no regret is positive. Returns
    /// the number of infosets written.
    pub fn export_strategy(&mut self, path: &str) -> Result<u64, String> {
        let mut out = vec![0u8; self.core.tree.values];
        let regrets = &*self.core.regrets.as_mut();
        let sums = &*self.core.sums.as_mut();
        let mut count = 0;
        self.core.tree.for_each_row(|_, _, row| {
            let mut x = [0.0f32; 16];
            let probs = match row.normalized(sums, &mut x) {
                Some(p) => p,
                None => match row.matched(regrets, &mut x) {
                    (p, true) => p,
                    (_, false) => return,
                },
            };
            count += 1;
            for (i, p) in row.indices().zip(probs) {
                out[i] = (p * 255.0).round() as u8;
            }
        });
        write_compact(path, &self.config, &self.meta, count, &out)?;
        Ok(count)
    }
}

/// Where one infoset's values are: `n` of them, `stride` apart.
#[derive(Clone, Copy, Debug)]
pub struct Row {
    pub start: usize,
    pub stride: usize,
    pub n: usize,
}

impl Row {
    #[inline]
    pub fn indices(self) -> impl Iterator<Item = usize> {
        (0..self.n).map(move |a| self.start + a * self.stride)
    }

    /// The row divided by its sum, or `None` when that is zero.
    fn normalized(self, table: &[f32], out: &mut [f32; 16]) -> Option<[f32; 16]> {
        let total: f32 = self.indices().map(|i| table[i]).sum();
        if total <= 0.0 {
            return None;
        }
        for (x, i) in out.iter_mut().zip(self.indices()) {
            *x = table[i] / total;
        }
        Some(*out)
    }

    /// Regret matching on the row, and whether any regret is positive.
    fn matched(self, regrets: &[f32], out: &mut [f32; 16]) -> ([f32; 16], bool) {
        let mut r = [0.0f32; 16];
        for (x, i) in r.iter_mut().zip(self.indices()) {
            *x = regrets[i];
        }
        regret_matching(&r[..self.n], &mut out[..self.n]);
        (*out, r[..self.n].iter().any(|&x| x > 0.0))
    }

    fn write(self, table: &mut [f32], values: [f32; 16]) {
        for (i, v) in self.indices().zip(values) {
            table[i] = v;
        }
    }
}

impl BettingTree {
    /// Position of an infoset's values.
    #[inline]
    pub fn row(&self, d: &Decision, bucket: u32) -> Row {
        let stride = self.buckets[d.street as usize] as usize;
        Row { start: d.offset + bucket as usize, stride, n: d.n as usize }
    }

    /// Call `f(decision, bucket, row)` for every infoset.
    pub fn for_each_row(&self, mut f: impl FnMut(&Decision, u32, Row)) {
        for d in &self.decisions {
            for b in 0..self.buckets[d.street as usize] {
                f(d, b, self.row(d, b));
            }
        }
    }
}

// ----------------------------------------------------------------------
// Strategy against strategy
// ----------------------------------------------------------------------

/// A full strategy on a [`BettingTree`], as a flat probability table.
pub struct Profile {
    pub p: Vec<f32>,
}

impl Profile {
    /// A strategy file trained on the same abstract game (either solver);
    /// missing infosets play uniformly, as they do at the table.
    pub fn from_strategy(tree: &BettingTree, s: &BlueprintStrategy) -> Profile {
        let mut p = vec![0.0f32; tree.values];
        tree.for_each_row(|d, b, row| match s.lookup(make_key(d.street as usize, b, d.seq)) {
            Some(probs) if probs.len() == row.n => row.indices().zip(probs).for_each(|(i, x)| p[i] = x),
            _ => row.indices().for_each(|i| p[i] = 1.0 / row.n as f32),
        });
        Profile { p }
    }
}

/// A strategy together with the card abstraction it was made for.
pub struct Contender {
    pub tree: BettingTree,
    pub cards: CardView,
    pub profile: Profile,
}

impl Contender {
    pub fn new(s: &BlueprintStrategy, threads: usize) -> Result<Contender, String> {
        Self::with_cards(s, RangeCards::shared(&s.cards, threads))
    }

    /// Use prepared bucket rows, which must come from the strategy's config.
    pub fn with_cards(s: &BlueprintStrategy, cards: Arc<RangeCards>) -> Result<Contender, String> {
        let tree = BettingTree::new(&s.config)?;
        let profile = Profile::from_strategy(&tree, s);
        Ok(Contender { tree, cards: CardView { rows: cards, exact: None }, profile })
    }

    fn check_same_tree(&self, other: &BettingTree) -> Result<(), String> {
        let same = self.tree.children == other.children
            && self.tree.decisions.iter().map(|d| d.seq).eq(other.decisions.iter().map(|d| d.seq));
        same.then_some(()).ok_or_else(|| "the strategies use different games or action sets".into())
    }

    fn sigma(&self, id: u32) -> (&[f32], usize, usize) {
        let d = &self.tree.decisions[id as usize];
        let b = self.tree.buckets[d.street as usize] as usize;
        (&self.profile.p[d.offset..d.offset + d.n as usize * b], b, d.street as usize)
    }
}

/// Result of [`play`], in big blinds per hand.
#[derive(Clone, Copy, Debug)]
pub struct PlayResult {
    pub mean: f64,
    pub std_error: f64,
    pub boards: usize,
}

/// Expected winnings of `a` against `b`, averaged over both seats. They must
/// share the betting tree but may use different card abstractions, so this
/// also ranks abstractions against each other. Hole cards are integrated out
/// exactly (range against range) and both strategies get the same boards in
/// both seats; only the board and the sampled betting line contribute noise,
/// so far fewer deals are needed than in a match between agents.
pub fn play(a: &Contender, b: &Contender, boards: usize, seed: u64, threads: usize) -> Result<PlayResult, String> {
    a.check_same_tree(&b.tree)?;
    let max_buckets = a.tree.max_buckets().max(b.tree.max_buckets());
    let results: Vec<AtomicU64> = (0..boards).map(|_| AtomicU64::new(0)).collect();
    parallel_for(
        boards,
        threads,
        16,
        || Worker::new(&a.tree, max_buckets),
        |w, i| {
            let mut rng = Rng::new(seed ^ (i as u64 + 1).wrapping_mul(0xD6E8_FEB8_6659_FD93));
            let board = RangeTrainer::sample_board(&mut rng);
            w.deal.set(&board);
            for (x, c) in w.buckets.iter_mut().zip([a, b]) {
                x.set(&w.deal, &c.cards, &c.tree.buckets, &board);
            }
            let mut total = 0.0f64;
            for seat in 0..2u8 {
                w.reach.reset();
                let mut t = Table { a, b, seat, deal: &w.deal, buckets: &w.buckets, rng: Some(&mut rng) };
                t.value(a.tree.root, &mut w.reach, &mut w.frames, &mut w.out);
                total += w.out.iter().map(|&x| x as f64).sum::<f64>() / H as f64;
            }
            results[i].store((total / 2.0).to_bits(), Ordering::Relaxed);
        },
    );
    let xs: Vec<f64> = results.into_iter().map(|x| f64::from_bits(x.into_inner())).collect();
    let n = xs.len().max(1) as f64;
    let mean = xs.iter().sum::<f64>() / n;
    let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0).max(1.0);
    Ok(PlayResult { mean, std_error: (var / n).sqrt(), boards })
}

/// One board of a game between `a` in `seat` and `b`.
pub(crate) struct Table<'a> {
    pub(crate) a: &'a Contender,
    pub(crate) b: &'a Contender,
    pub(crate) seat: u8,
    pub(crate) deal: &'a Deal,
    pub(crate) buckets: &'a [DealBuckets; 2],
    /// Samples `b`'s actions; `None` explores all of them.
    pub(crate) rng: Option<&'a mut Rng>,
}

impl Table<'_> {
    /// Values of all of `a`'s hands at `node`.
    pub(crate) fn value(&mut self, node: Node, reach: &mut Reach, frames: &mut [Frame], out: &mut HandVec) {
        let id = match node {
            Node::Fold { folder, amount } => {
                let x = if folder == self.seat { -amount } else { amount };
                for (o, &l) in out.iter_mut().zip(reach.live(self.deal)) {
                    *o = x * l;
                }
                return;
            }
            Node::Showdown { amount } => {
                for (o, &e) in out.iter_mut().zip(reach.edge(self.deal)) {
                    *o = amount * e;
                }
                return;
            }
            Node::Decision(id) => id,
        };
        let d = &self.a.tree.decisions[id as usize];
        let children = self.a.tree.children_of(d);
        let (frame, rest) = frames.split_first_mut().expect("one frame per level");
        let Frame { mass, vals, reach: next, .. } = frame;
        if d.player == self.seat {
            let (sigma, b, street) = self.a.sigma(id);
            *out = [0.0; H];
            for (k, &child) in children.iter().enumerate() {
                let p = &sigma[k * b..(k + 1) * b];
                if p.iter().any(|&x| x > 0.0) {
                    self.value(child, reach, rest, &mut vals[k]);
                    add_weighted(out, p, &vals[k], &self.buckets[0].0[street]);
                }
            }
        } else {
            let (sigma, b, street) = self.b.sigma(id);
            let hands = &self.buckets[1].0[street];
            bucket_mass(mass, &reach.r, hands, b);
            let Some(rng) = self.rng.as_deref_mut() else {
                *out = [0.0; H];
                for (k, &child) in children.iter().enumerate() {
                    let run = &sigma[k * b..(k + 1) * b];
                    if dot(run, &mass[..b]) > 0.0 {
                        next.act(reach, run, hands, 1.0);
                        self.value(child, next, rest, &mut vals[0]);
                        for (o, &v) in out.iter_mut().zip(&vals[0]) {
                            *o += v;
                        }
                    }
                }
                return;
            };
            let Some((k, scale)) = sample_action(sigma, &mass[..b], None, rng) else {
                *out = [0.0; H];
                return;
            };
            next.act(reach, &sigma[k * b..(k + 1) * b], hands, scale);
            self.value(children[k], next, rest, out);
        }
    }
}

impl Table<'_> {
    /// Values of the best response to `b` from `seat`, which knows its exact
    /// hand and `b`'s strategy. Exact on the river only: earlier it would
    /// also know the cards to come.
    pub(crate) fn best_response(&mut self, node: Node, reach: &mut Reach, frames: &mut [Frame], out: &mut HandVec) {
        let id = match node {
            Node::Decision(id) => id,
            _ => return self.value(node, reach, frames, out),
        };
        let d = &self.b.tree.decisions[id as usize];
        let children = self.b.tree.children_of(d);
        let (frame, rest) = frames.split_first_mut().expect("one frame per level");
        let Frame { mass, vals, reach: next, .. } = frame;
        if d.player == self.seat {
            *out = [f32::NEG_INFINITY; H];
            for &child in children {
                self.best_response(child, reach, rest, &mut vals[0]);
                for (o, &v) in out.iter_mut().zip(&vals[0]) {
                    *o = o.max(v);
                }
            }
        } else {
            let (sigma, b, street) = self.b.sigma(id);
            let hands = &self.buckets[1].0[street];
            bucket_mass(mass, &reach.r, hands, b);
            *out = [0.0; H];
            for (k, &child) in children.iter().enumerate() {
                let run = &sigma[k * b..(k + 1) * b];
                if dot(run, &mass[..b]) > 0.0 {
                    next.act(reach, run, hands, 1.0);
                    self.best_response(child, next, rest, &mut vals[0]);
                    for (o, &v) in out.iter_mut().zip(&vals[0]) {
                        *o += v;
                    }
                }
            }
        }
    }
}

/// Lower bound on how much `strategy` can be exploited, in big blinds per
/// hand: trains a best response in `responder` (a fresh trainer on the same
/// betting tree, possibly with finer card buckets) for `iterations`
/// iterations and plays it against the strategy on fresh boards.
pub fn best_response_gain(
    strategy: Contender,
    mut responder: RangeTrainer,
    iterations: u64,
    boards: usize,
    seed: u64,
    threads: usize,
) -> Result<PlayResult, String> {
    responder.respond_to(strategy)?;
    responder.run(iterations, threads, || true)?;
    let greedy = responder.greedy();
    let best = responder.contender(greedy);
    play(&best, responder.core.fixed.as_ref().expect("set above"), boards, seed ^ 0x5EED, threads)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::abstraction::{AbstractAction::*, ActionAbstraction};
    use crate::game::GameConfig;
    use crate::mccfr::Trainer;
    use std::sync::OnceLock;

    pub(crate) fn tiny_config() -> SolverConfig {
        let street = vec![Fold, CheckCall, RaisePot(1.0), AllIn];
        SolverConfig {
            game: GameConfig::new(2, 1_000, 50, 100, 0),
            actions: ActionAbstraction { streets: [(); 4].map(|_| street.clone()), max_raises: 2, ..Default::default() },
            cards: CardAbstractionSpec { buckets: [169, 5, 5, 8], hs_samples: 8, tables: Default::default() },
            seed: 1,
            ..Default::default()
        }
    }

    /// The tiny card abstraction and its rows, prepared once for all tests.
    pub(crate) fn tiny_cards() -> &'static (CardAbstraction, Arc<RangeCards>) {
        static CARDS: OnceLock<(CardAbstraction, Arc<RangeCards>)> = OnceLock::new();
        CARDS.get_or_init(|| {
            let ca = CardAbstraction::new(tiny_config().cards).unwrap();
            let rows = RangeCards::shared(&ca, 4);
            (ca, rows)
        })
    }

    fn tiny_trainer() -> RangeTrainer {
        RangeTrainer::with_cards(tiny_config(), tiny_cards().1.clone()).unwrap()
    }

    fn temp_path(name: &str) -> String {
        let dir = std::env::temp_dir().join(format!("range_cfr_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir.join(name).to_string_lossy().to_string()
    }

    #[test]
    fn tree_matches_the_engine() {
        for config in [tiny_config(), SolverConfig::default()] {
            let tree = BettingTree::new(&config).unwrap();
            let counts = config.actions.count_tree(&config.game, 1 << 30).unwrap();
            let mut per = [0u64; 4];
            let mut end = 0;
            for (i, d) in tree.decisions.iter().enumerate() {
                per[d.street as usize] += 1;
                assert_eq!(d.offset, end, "rows are contiguous");
                end += tree.buckets[d.street as usize] as usize * d.n as usize;
                if i % 97 == 0 {
                    assert_eq!(tree.find(d.seq), Some(i as u32));
                }
            }
            assert_eq!(per, counts);
            assert_eq!(end, tree.values);
        }
    }

    #[test]
    fn terminal_values_match_brute_force() {
        let mut deal = Deal::new();
        let mut rng = Rng::new(11);
        for _ in 0..3 {
            let board = RangeTrainer::sample_board(&mut rng);
            deal.set(&board);
            let mut reach = Reach::new();
            reach.reset();
            for x in &mut reach.r {
                *x *= rng.uniform() as f32;
            }
            let edge = *reach.edge(&deal);
            let live = *reach.live(&deal);
            for i in (0..H).step_by(37) {
                let (mut l, mut e) = (0.0f64, 0.0f64);
                for j in 0..H {
                    let (a, b) = (deal.c0[j], deal.c1[j]);
                    if [deal.c0[i], deal.c1[i]].iter().any(|&c| c == a || c == b) {
                        continue;
                    }
                    l += reach.r[j] as f64;
                    e += reach.r[j] as f64
                        * (deal.ranked[i].0 as f64 - deal.ranked[j].0 as f64).signum()
                        * (deal.ranked[i].0 != deal.ranked[j].0) as u8 as f64;
                }
                assert!((live[i] as f64 - l).abs() < 1e-5, "live {} vs {l}", live[i]);
                assert!((edge[i] as f64 - e).abs() < 1e-5, "edge {} vs {e}", edge[i]);
            }
        }
    }

    #[test]
    fn sampling_is_unbiased_and_favours_the_line_played() {
        let (sigma, mass) = ([0.7f32, 0.2, 0.25, 0.8, 0.05, 0.0], [3.0f32, 1.0]);
        let mut rng = Rng::new(4);
        let n = 200_000;
        for prefer in [None, Some(2), Some(0)] {
            let (mut hits, mut weights) = ([0u32; 3], [0.0f64; 3]);
            for _ in 0..n {
                let (k, scale) = sample_action(&sigma, &mass, prefer, &mut rng).unwrap();
                hits[k] += 1;
                weights[k] += scale as f64;
            }
            for (k, w) in weights.iter().enumerate() {
                assert!((w / n as f64 - 1.0).abs() < 0.03, "action {k}: {w}");
            }
            if let Some(k) = prefer {
                assert!(hits[k] > n / 2);
            }
        }
        assert!(sample_action(&[0.0, 0.0, 1.0, 1.0], &mass, Some(0), &mut rng).unwrap().0 == 1);
        assert!(sample_action(&sigma, &[0.0, 0.0], Some(1), &mut rng).is_none());
    }

    #[test]
    fn deal_buckets_match_the_card_abstraction() {
        let (ca, cards) = tiny_cards();
        let buckets = tiny_config().cards.buckets;
        let mut deal = Deal::new();
        let board = RangeTrainer::sample_board(&mut Rng::new(2));
        deal.set(&board);
        let mut hands = DealBuckets([[0; H]; 4]);
        hands.set(&deal, &CardView { rows: cards.clone(), exact: None }, &buckets, &board);
        for i in (0..H).step_by(13) {
            for street in 0..4 {
                let b = hands.0[street][i] as u32;
                assert_eq!(b, ca.bucket(street, [deal.c0[i], deal.c1[i]], &board));
            }
        }
    }

    #[test]
    fn save_load_export_and_determinism() {
        let mut a = tiny_trainer();
        let mut b = tiny_trainer();
        a.run(300, 1, || true).unwrap();
        let ck = temp_path("c.bin");
        b.run(200, 1, || true).unwrap();
        b.save(&ck).unwrap();
        assert!(RangeTrainer::is_checkpoint(&ck));
        let mut b = RangeTrainer::load(&ck, 4).unwrap();
        assert_eq!((b.iterations(), &b.config), (200, &a.config));
        b.run(100, 1, || true).unwrap();
        // Resuming continues the same run bit for bit.
        assert_eq!(a.core.regrets.as_mut(), b.core.regrets.as_mut());
        assert_eq!(a.core.sums.as_mut(), b.core.sums.as_mut());

        let path = temp_path("s.bin");
        let n = a.export_strategy(&path).unwrap();
        let s = BlueprintStrategy::load(&path).unwrap();
        assert_eq!((s.len() as u64, s.keys().len() as u64), (n, n));
        let loaded = Profile::from_strategy(a.tree(), &s);
        let avg = a.profile(true);
        for (x, y) in loaded.p.iter().zip(&avg.p) {
            assert!((x - y).abs() < 0.01, "{x} vs {y}");
        }
    }

    #[test]
    fn training_beats_the_starting_strategy_and_play_is_fair() {
        let mut t = tiny_trainer();
        let p = t.profile(true);
        let uniform = t.contender(p);
        t.run(3_000, 4, || true).unwrap();
        let p = t.profile(true);
        let avg = t.contender(p);
        let r = play(&avg, &uniform, 4_000, 1, 4).unwrap();
        assert!(r.mean > 0.3, "{r:?}");
        let back = play(&uniform, &avg, 4_000, 2, 4).unwrap();
        assert!((r.mean + back.mean).abs() < 5.0 * (r.std_error + back.std_error), "{r:?} {back:?}");
        let same = play(&avg, &avg, 4_000, 3, 4).unwrap();
        assert!(same.mean.abs() < 5.0 * same.std_error, "{same:?}");
        // A trained best response gains far more from the uniform strategy
        // than from the trained one.
        let gain = |c: Contender| best_response_gain(c, tiny_trainer(), 3_000, 4_000, 4, 4).unwrap().mean;
        let (weak, strong) = (gain(uniform), gain(avg));
        assert!(weak > 1.0 && strong < 0.25 * weak, "{weak} vs {strong}");
        assert!(strong > -0.02, "a best response cannot lose: {strong}");
    }

    #[test]
    fn agrees_with_external_sampling() {
        // Two solvers of one game: neither average strategy may beat the other.
        let mut range = tiny_trainer();
        range.run(8_000, 4, || true).unwrap();
        let config =
            SolverConfig { lcfr_discount_every: 10_000, lcfr_stop: 400_000, prune_start: u64::MAX, ..tiny_config() };
        let mut scalar = Trainer::new(config).unwrap();
        scalar.run(400_000, 4, || true).unwrap();
        let path = temp_path("scalar.bin");
        scalar.export_strategy(&path).unwrap();
        let other = Contender::with_cards(&BlueprintStrategy::load(&path).unwrap(), tiny_cards().1.clone()).unwrap();
        let p = range.profile(true);
        let r = play(&range.contender(p), &other, 20_000, 1, 4).unwrap();
        assert!(r.mean > -3.0 * r.std_error && r.mean < 0.15, "{r:?}");
    }

    #[test]
    fn strategies_of_different_games_do_not_play() {
        let mut t = tiny_trainer();
        let p = t.profile(true);
        let a = t.contender(p);
        let game = GameConfig::new(2, 1_500, 50, 100, 0);
        let mut u = RangeTrainer::with_cards(SolverConfig { game, ..tiny_config() }, tiny_cards().1.clone()).unwrap();
        let p = u.profile(true);
        assert!(play(&a, &u.contender(p), 10, 0, 1).is_err());
    }
}
