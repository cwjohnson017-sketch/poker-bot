//! Real-time search: re-solve the rest of the hand from the current street.
//!
//! A subgame is the betting tree below the start of the current street with
//! the real stacks and board, and a range (weights over all 1,326 hands) for
//! each player. [`Subgame`] solves it with the traversal of
//! [`crate::range_cfr`]:
//!
//! * On the **current street** every hand has its own strategy. Nothing is
//!   bucketed where the decision is made.
//! * **Later streets** use the blueprint's card buckets, and one runout is
//!   sampled per iteration. The solve goes to the end of the hand, so there
//!   is no depth limit and no value estimate to trust.
//! * On the **river** there is nothing left to sample. The whole tree is
//!   traversed every iteration with regret matching+, which converges to an
//!   exact equilibrium of the subgame in milliseconds.
//!
//! [`Searcher`] plays a hand with it. It takes both ranges from the blueprint
//! preflop, and from its own solutions after that: when a street ends, each
//! player's range is multiplied by the solved probability of what they did.
//! Observed bet sizes outside the action abstraction become extra branches
//! of the tree instead of being rounded to a known size.
//!
//! Seats are relative to the button inside this module: player 0 is the
//! button (small blind), as in the blueprint's betting tree.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::abstraction::{config_of, AbstractAction, ActionAbstraction, ActionList};
use crate::boards::{parallel_for, HANDS, HAND_CARDS};
use crate::cards::Card;
use crate::game::{Action, GameState};
use crate::isomorphism::board_len;
use crate::mccfr::{Seq, SolverConfig};
use crate::range_cfr::{
    tree_actions, BettingTree, CardView, Contender, Core, Decision, Node, Profile, RangeCards, Table, Weights, Worker,
    H,
};
use crate::sim::Rng;

/// Weights of all 1,326 hands.
pub type Range = Vec<f32>;

/// Zero the hands that share a card with `board` and scale to sum 1. A range
/// with nothing left becomes uniform.
fn normalize(range: &mut Range, board: &[Card]) {
    let dead: u64 = board.iter().fold(0, |m, &c| m | 1 << c);
    let live = |h: usize| dead & (1 << HAND_CARDS[h][0] | 1 << HAND_CARDS[h][1]) == 0;
    for (h, x) in range.iter_mut().enumerate() {
        if !live(h) || !x.is_finite() || *x < 0.0 {
            *x = 0.0;
        }
    }
    let mut total: f32 = range.iter().sum();
    if total <= 0.0 {
        for (h, x) in range.iter_mut().enumerate() {
            *x = live(h) as u8 as f32;
        }
        total = range.iter().sum();
    }
    range.iter_mut().for_each(|x| *x /= total);
}

/// Mix a share `eps` of the uniform range into a normalized range, so that
/// hands the model rules out are not ignored completely.
fn mix_uniform(range: &mut Range, board: &[Card], eps: f32) {
    let mut uniform = vec![1.0; HANDS];
    normalize(&mut uniform, board);
    for (x, u) in range.iter_mut().zip(uniform) {
        *x = (1.0 - eps) * *x + eps * u;
    }
}

/// Decisions that two betting trees share, matched from the given nodes on by
/// abstract action: `(node of a, node of b, for each action of a the same
/// action of b)`. The trees may offer different actions and have other pots.
fn matching(a: &BettingTree, from_a: Node, b: &BettingTree, from_b: Node) -> Vec<(u32, u32, Vec<Option<usize>>)> {
    let mut out = Vec::new();
    let mut stack = vec![(from_a, from_b)];
    while let Some(pair) = stack.pop() {
        let (Node::Decision(i), Node::Decision(j)) = pair else { continue };
        let (x, y) = (&a.decisions[i as usize], &b.decisions[j as usize]);
        if (x.street, x.player) != (y.street, y.player) {
            continue;
        }
        let of = |t: &'_ BettingTree, d: &Decision| {
            t.indices[d.first_child as usize..d.first_child as usize + d.n as usize].to_vec()
        };
        let theirs = of(b, y);
        let twin: Vec<Option<usize>> = of(a, x).iter().map(|k| theirs.iter().position(|j| j == k)).collect();
        for (k, t) in twin.iter().enumerate() {
            if let Some(t) = t {
                stack.push((a.children_of(x)[k], b.children_of(y)[*t]));
            }
        }
        out.push((i, j, twin));
    }
    out
}

/// The game from the start of the current street on.
pub struct Subgame {
    core: Core,
    view: CardView,
    root: GameState,
    board: Vec<Card>,
    street: usize,
    actions: ActionAbstraction,
    /// Actions taken on this street when the tree was built.
    path: Vec<Action>,
    ranges: [Range; 2],
    seed: u64,
    iterations: u64,
}

impl Subgame {
    /// `root` is the state at the start of the street (button 0), `board`
    /// the real board, `path` the actions taken on the street so far and
    /// `ranges` both players' ranges at the start of the street. `rows` and
    /// `buckets` are the blueprint's card abstraction.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        root: &GameState,
        board: &[Card],
        path: &[Action],
        mut ranges: [Range; 2],
        actions: &ActionAbstraction,
        rows: Arc<RangeCards>,
        mut buckets: [u32; 4],
        seed: u64,
    ) -> Result<Subgame, String> {
        let street = root.street();
        if root.is_terminal() || street == 0 || board.len() != board_len(street) {
            return Err("a subgame starts at the beginning of a street after the flop".into());
        }
        for r in &mut ranges {
            if r.len() != HANDS {
                return Err(format!("a range has {HANDS} weights"));
            }
            normalize(r, board);
        }
        buckets[street] = HANDS as u32;
        let tree = BettingTree::from_state(root, actions, buckets, Seq::EMPTY, path)?;
        let mut core = Core::new(tree);
        core.expand = street == 3;
        core.clip = street == 3;
        Ok(Subgame {
            core,
            view: CardView { rows, exact: Some(street) },
            root: root.clone(),
            board: board.to_vec(),
            street,
            actions: actions.clone(),
            path: path.to_vec(),
            ranges,
            seed,
            iterations: 0,
        })
    }

    /// Start from the blueprint's strategy below its decision node `at`,
    /// which must correspond to the root. The blueprint counts for about as
    /// much as the first `strength` iterations, so later ones override it.
    fn warm_start(&mut self, bp: &Blueprint, at: u32, strength: f32) {
        let pot = self.root.pot() as f32 / self.root.big_blind() as f32;
        // Regret noise after n iterations of weight 1, 2, ..., n.
        let scale = pot * strength.powf(1.5) / 3f32.sqrt();
        let from = &bp.strategy;
        let buckets = from.cards.rows.hand_buckets(self.street, &self.board);
        for (i, j, twin) in matching(&self.core.tree, self.core.tree.root, &from.tree, Node::Decision(at)) {
            let (x, y) = (self.core.tree.decisions[i as usize], from.tree.decisions[j as usize]);
            let width = from.tree.buckets[y.street as usize] as usize;
            let mut probs = Vec::with_capacity(x.n as usize * HANDS);
            for t in &twin {
                let run = t.map(|t| &from.profile.p[y.offset + t * width..y.offset + (t + 1) * width]);
                match run {
                    Some(run) if x.street as usize == self.street => {
                        probs.extend(buckets.iter().map(|b| b.map_or(0.0, |b| run[b as usize])))
                    }
                    Some(run) => probs.extend_from_slice(run),
                    None => probs.resize(probs.len() + self.core.tree.buckets[x.street as usize] as usize, 0.0),
                }
            }
            self.core.seed(i, probs.into_iter(), scale);
        }
    }

    pub fn iterations(&self) -> u64 {
        self.iterations
    }

    pub fn decisions(&self) -> usize {
        self.core.tree.decisions.len()
    }

    /// A random completion of the board.
    fn runout(&self, rng: &mut Rng) -> [Card; 5] {
        let mut out = [0; 5];
        let k = self.board.len();
        out[..k].copy_from_slice(&self.board);
        let mut live: Vec<Card> = (0..52).filter(|c| !self.board.contains(c)).collect();
        rng.partial_shuffle(&mut live, 5 - k);
        out[k..].copy_from_slice(&live[..5 - k]);
        out
    }

    fn deal(&self, w: &mut Worker, board: &[Card; 5]) {
        w.deal.set(board);
        w.buckets[0].set(&w.deal, &self.view, &self.core.tree.buckets, board);
    }

    fn iterate(&self, t: u64, w: &mut Worker) {
        let mut rng = Rng::new(self.seed ^ t.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        if self.street < 3 {
            let board = self.runout(&mut rng);
            self.deal(w, &board);
        }
        let weight = (t + 1) as f32;
        let weights = Weights { regret: if self.core.clip { 1.0 } else { weight }, strategy: weight };
        let mut nodes = 0;
        for me in 0..2u8 {
            w.reach.load(&w.deal, &self.ranges[1 - me as usize]);
            self.core.traverse(
                self.core.tree.root,
                me,
                weights,
                &w.deal,
                &w.buckets,
                &mut w.reach,
                &mut w.frames,
                &mut rng,
                &mut nodes,
                &mut w.out,
            );
        }
    }

    /// Improve the solution for `budget`, or until `max_iterations` in all.
    pub fn solve(&mut self, budget: Duration, max_iterations: u64, threads: usize) {
        let deadline = Instant::now() + budget;
        // A river iteration is far cheaper than handing it to other threads.
        let threads = if self.street == 3 { 1 } else { threads.max(1) };
        let next = AtomicU64::new(self.iterations);
        let stop = AtomicBool::new(false);
        let this = &*self;
        std::thread::scope(|scope| {
            for _ in 0..threads {
                scope.spawn(|| {
                    let mut w = this.core.worker();
                    if this.street == 3 {
                        this.deal(&mut w, &this.board[..].try_into().expect("river board"));
                    }
                    while !stop.load(Ordering::Relaxed) {
                        let t = next.fetch_add(1, Ordering::Relaxed);
                        if t >= max_iterations {
                            break;
                        }
                        this.iterate(t, &mut w);
                        if Instant::now() >= deadline {
                            stop.store(true, Ordering::Relaxed);
                        }
                    }
                });
            }
        });
        self.iterations = next.into_inner().min(max_iterations.max(self.iterations));
    }

    /// The decision nodes along `path` (from the start of the street) with
    /// the actions available there, ending with the node after the last
    /// action if that is a decision. `None` when `path` leaves the tree.
    fn walk(&self, path: &[Action]) -> Option<Vec<(u32, ActionList)>> {
        let mut s = self.root.clone();
        let mut node = self.core.tree.root;
        let mut forced = Some(&self.path[..]);
        let mut out = Vec::new();
        for i in 0..=path.len() {
            let Node::Decision(id) = node else { return (i == path.len()).then_some(out) };
            let list = tree_actions(&self.actions, &s, forced);
            out.push((id, list));
            let Some(&a) = path.get(i) else { break };
            let k = list.position_of_action(a)?;
            forced = forced.and_then(|p| p.split_first()).filter(|(x, _)| **x == a).map(|(_, p)| p);
            node = self.core.tree.children_of(&self.core.tree.decisions[id as usize])[k];
            s.apply(a).ok()?;
        }
        Some(out)
    }

    /// Tell the solver what happened so far: the actions of the street and the
    /// strategies already played (by position in `path`).
    fn observe(&mut self, path: &[Action], played: &[(usize, Vec<f32>)]) -> Result<(), String> {
        let nodes = self.walk(path).ok_or("the path is part of the tree")?;
        for ((id, list), a) in nodes.iter().zip(path) {
            self.core.passed.insert(*id, list.position_of_action(*a).ok_or("the path is part of the tree")?);
        }
        for (at, p) in played {
            self.core.played.insert(nodes[*at].0, p.clone());
        }
        Ok(())
    }

    /// Average strategy of all hands at a node of the current street:
    /// `probs[a * 1326 + hand]`.
    fn strategy(&mut self, id: u32) -> Vec<f32> {
        if let Some(p) = self.core.played.get(&id) {
            return p.clone();
        }
        self.core.node_average(id)
    }

    /// Both ranges after `path`, which ends the street.
    fn ranges_after(&mut self, path: &[Action]) -> Option<[Range; 2]> {
        let nodes = self.walk(path)?;
        let mut ranges = self.ranges.clone();
        for (&(id, list), &a) in nodes.iter().zip(path) {
            let k = list.position_of_action(a)?;
            let player = self.core.tree.decisions[id as usize].player as usize;
            let p = self.strategy(id);
            for (x, p) in ranges[player].iter_mut().zip(&p[k * HANDS..(k + 1) * HANDS]) {
                *x *= p;
            }
        }
        Some(ranges)
    }

    /// The solution as a strategy for the whole subgame.
    fn contender(&mut self) -> Contender {
        Contender { profile: self.core.profile(true), tree: self.core.tree.clone(), cards: self.view.clone() }
    }
}

/// The blueprint, indexed for lookups along a hand.
pub struct Blueprint {
    pub config: SolverConfig,
    pub strategy: Contender,
    nodes: HashMap<u128, u32>,
}

impl Blueprint {
    pub fn new(config: SolverConfig, strategy: Contender) -> Blueprint {
        let nodes = strategy.tree.decisions.iter().enumerate().map(|(i, d)| (d.seq.0, i as u32)).collect();
        Blueprint { config, strategy, nodes }
    }

    /// Multiply `range` by the blueprint probability of action `k` at node
    /// `id`, for every hand that fits the board.
    fn weigh(&self, id: u32, k: usize, board: &[Card], range: &mut Range) {
        let d = &self.strategy.tree.decisions[id as usize];
        let b = self.strategy.tree.buckets[d.street as usize] as usize;
        let run = &self.strategy.profile.p[d.offset + k * b..d.offset + (k + 1) * b];
        let buckets = self.strategy.cards.rows.hand_buckets(d.street as usize, board);
        for (x, b) in range.iter_mut().zip(buckets) {
            *x = b.map_or(0.0, |b| *x * run[b as usize]);
        }
    }

    /// Both players' ranges when they play the blueprint through the first
    /// `actions` actions of `state` (button 0) on `board`. Sizes the
    /// blueprint does not know are mapped to a neighbour. Also returns the
    /// blueprint's decision node there, while its game keeps up with the real
    /// one.
    pub fn ranges(
        &self,
        state: &GameState,
        actions: usize,
        board: &[Card],
    ) -> Result<([Range; 2], Option<u32>), String> {
        let e = |e: crate::game::GameError| e.to_string();
        let deck: Vec<Card> = (0..52).collect();
        let mut abs = GameState::new_hand(&self.config.game, 0, &deck).map_err(e)?;
        let mut real = GameState::new_hand(&config_of(state), 0, &deck).map_err(e)?;
        let mut seq = Seq::EMPTY;
        let mut ranges = [vec![1.0f32; HANDS], vec![1.0f32; HANDS]];
        for h in &state.history()[..actions] {
            let in_step = abs.current_player() == real.current_player() && abs.street() == real.street();
            if in_step {
                if let Some(idx) = self.config.actions.translate(&abs, &real, h.action, 0.5) {
                    let list = self.config.actions.legal(&abs);
                    let k = list.position_of_index(idx).ok_or("translated action is not legal")?;
                    let id = *self.nodes.get(&seq.0).ok_or("betting sequence not in the blueprint")?;
                    let street = abs.street();
                    self.weigh(id, k, &board[..board_len(street)], &mut ranges[h.player as usize]);
                    abs.apply(list.action[k]).map_err(e)?;
                    seq = seq.push(idx);
                }
            }
            real.apply(h.action).map_err(e)?;
        }
        for r in &mut ranges {
            normalize(r, board);
        }
        let in_step = abs.current_player() == real.current_player() && abs.street() == real.street();
        Ok((ranges, self.nodes.get(&seq.0).copied().filter(|_| in_step && !abs.is_terminal())))
    }

    /// The blueprint restricted to the tree of a subgame that starts at its
    /// node with sequence `seq`.
    fn below(&self, root: &GameState, seq: Seq) -> Result<Contender, String> {
        let from = &self.strategy;
        let tree = BettingTree::from_state(root, &self.config.actions, from.tree.buckets, seq, &[])?;
        let mut p = Vec::with_capacity(tree.values);
        for d in &tree.decisions {
            let x = &from.tree.decisions[*self.nodes.get(&d.seq.0).ok_or("not a blueprint subtree")? as usize];
            let size = d.n as usize * tree.buckets[d.street as usize] as usize;
            p.extend_from_slice(&from.profile.p[x.offset..x.offset + size]);
        }
        Ok(Contender { tree, cards: from.cards.clone(), profile: Profile { p } })
    }
}

/// `state` with the button in seat 0, and whether the seats were swapped.
fn button_first(state: &GameState) -> Result<(GameState, bool), String> {
    if state.num_players() != 2 {
        return Err("the search plays heads-up only".into());
    }
    let mut config = config_of(state);
    let swap = state.button() == 1;
    if swap {
        config.stacks.reverse();
    }
    let deck: Vec<Card> = (0..52).collect();
    let mut s = GameState::new_hand(&config, 0, &deck).map_err(|e| e.to_string())?;
    for h in state.history() {
        s.apply(h.action).map_err(|e| e.to_string())?;
    }
    Ok((s, swap))
}

/// Settings of a [`Searcher`].
#[derive(Clone, Debug)]
pub struct SearchOptions {
    /// Thinking time per decision on each street, in seconds.
    pub seconds: [f64; 4],
    /// Iteration caps per street; the river usually stops here.
    pub max_iterations: [u64; 4],
    pub threads: usize,
    /// How many iterations the blueprint's strategy counts for at the start
    /// of a solve, per street (0 = start from scratch).
    pub warm_start: [f32; 4],
    /// Share of the uniform range mixed into both players' ranges.
    pub range_mix: f32,
    pub seed: u64,
}

impl Default for SearchOptions {
    fn default() -> Self {
        SearchOptions {
            seconds: [0.0, 2.0, 1.0, 1.0],
            max_iterations: [0, u64::MAX, u64::MAX, 1000],
            threads: 1,
            // From measurements with `search_gain` (pokerbot/search/ENGINE.md).
            warm_start: [0.0, 10_000.0, 10_000.0, 0.0],
            range_mix: 0.02,
            seed: 0,
        }
    }
}

/// A searched decision: every hand's strategy, not only the held one's.
#[derive(Clone, Debug)]
pub struct SearchResult {
    pub actions: ActionList,
    /// `probs[a * 1326 + hand]`.
    pub probs: Vec<f32>,
    pub iterations: u64,
    pub decisions: usize,
    pub seconds: f64,
    /// The tree of the previous decision was still valid and kept solving.
    pub reused: bool,
}

/// The current street of the hand being played.
struct Street {
    /// History length at the start of the street.
    start: usize,
    history: Vec<Action>,
    /// Strategies already played on this street, by position in its path.
    played: Vec<(usize, Vec<f32>)>,
    game: Subgame,
}

/// Plays hands with the blueprint before the flop and search after it. The
/// result depends only on public information, so it can also be asked for
/// the strategy of every hand at once.
pub struct Searcher {
    pub blueprint: Blueprint,
    pub options: SearchOptions,
    hand: Option<Street>,
}

impl Searcher {
    pub fn new(blueprint: Blueprint, options: SearchOptions) -> Searcher {
        Searcher { blueprint, options, hand: None }
    }

    /// Forget the current hand.
    pub fn new_hand(&mut self) {
        self.hand = None;
    }

    /// Strategy of the player to act at `state` (after the flop) on `board`.
    /// The answer counts as played: later solves of the street keep it.
    pub fn decide(&mut self, state: &GameState, board: &[Card]) -> Result<SearchResult, String> {
        let begin = Instant::now();
        let (path, reused) = self.solve(state, board, None)?;
        let hand = self.hand.as_mut().expect("just solved");
        let nodes = hand.game.walk(&path).ok_or("the path is part of the tree")?;
        let &(id, actions) = nodes.last().filter(|_| nodes.len() > path.len()).ok_or("no decision here")?;
        let probs = hand.game.strategy(id);
        hand.played.push((path.len(), probs.clone()));
        Ok(SearchResult {
            actions,
            probs,
            iterations: hand.game.iterations,
            decisions: hand.game.decisions(),
            seconds: begin.elapsed().as_secs_f64(),
            reused,
        })
    }

    /// Solve the street of `state` for its time budget. Returns the actions
    /// of the street so far, and whether an earlier solve was continued.
    /// A new street starts from the ranges `belief`, by default those that
    /// follow from the previous street.
    fn solve(
        &mut self,
        state: &GameState,
        board: &[Card],
        belief: Option<[Range; 2]>,
    ) -> Result<(Vec<Action>, bool), String> {
        let begin = Instant::now();
        let (state, _) = button_first(state)?;
        let street = state.street();
        if state.is_terminal() || street == 0 {
            return Err("search starts on the flop".into());
        }
        let board = &board[..board_len(street)];
        let history: Vec<Action> = state.history().iter().map(|h| h.action).collect();
        let start = state.history().iter().take_while(|h| (h.street as usize) < street).count();
        let path = history[start..].to_vec();

        let (from_blueprint, at) = self.blueprint.ranges(&state, start, board)?;
        let previous = self.hand.take();
        let mut reused = false;
        let mut hand = match previous {
            // Same street: keep solving, or rebuild around an unforeseen bet.
            Some(mut h) if h.start == start && h.history[..] == history[..start] && h.game.board == board => {
                if h.game.walk(&path).is_some() {
                    reused = true;
                } else {
                    let ranges = h.game.ranges.clone();
                    h.game = self.subgame(&state, start, board, &path, ranges, at)?;
                }
                h
            }
            // A new street: the ranges follow from the last one's solution.
            previous => {
                let after = previous.and_then(|mut h| {
                    let whole = h.history.len() + (start - h.start.min(start));
                    let ours = h.game.street + 1 == street
                        && whole == start
                        && h.history[..] == history[..h.start]
                        && board.starts_with(&h.game.board);
                    if ours {
                        h.game.ranges_after(&history[h.start..start])
                    } else {
                        None
                    }
                });
                let mut ranges = belief.or(after).unwrap_or(from_blueprint);
                for r in &mut ranges {
                    normalize(r, board);
                    mix_uniform(r, board, self.options.range_mix);
                }
                let game = self.subgame(&state, start, board, &path, ranges, at)?;
                Street { start, history: history[..start].to_vec(), played: Vec::new(), game }
            }
        };
        hand.game.observe(&path, &hand.played)?;
        let budget = Duration::from_secs_f64(self.options.seconds[street]).saturating_sub(begin.elapsed());
        hand.game.solve(budget, self.options.max_iterations[street], self.options.threads);
        self.hand = Some(hand);
        Ok((path, reused))
    }

    fn subgame(
        &self,
        state: &GameState,
        start: usize,
        board: &[Card],
        path: &[Action],
        ranges: [Range; 2],
        at: Option<u32>,
    ) -> Result<Subgame, String> {
        let deck: Vec<Card> = (0..52).collect();
        let mut root = GameState::new_hand(&config_of(state), 0, &deck).map_err(|e| e.to_string())?;
        for h in &state.history()[..start] {
            root.apply(h.action).map_err(|e| e.to_string())?;
        }
        let bp = &self.blueprint;
        let seed = self.options.seed ^ (state.pot() as u64) << 32 ^ board.iter().fold(0, |m, &c| m | 1u64 << c);
        let mut game = Subgame::new(
            &root,
            board,
            path,
            ranges,
            &bp.config.actions,
            bp.strategy.cards.rows.clone(),
            bp.config.cards.buckets,
            seed,
        )?;
        let strength = self.options.warm_start[root.street()];
        if let Some(at) = at.filter(|_| strength > 0.0) {
            game.warm_start(bp, at, strength);
        }
        Ok(game)
    }
}

// ----------------------------------------------------------------------
// What does searching a street gain?
// ----------------------------------------------------------------------

/// Exact best response to `x` on the turn, from `seat`.
struct TurnResponse<'a> {
    x: &'a Contender,
    seat: u8,
    board: &'a [Card],
    /// Buckets of all hands on the turn.
    buckets: Vec<Option<u16>>,
    /// Workers holding the deal of each possible river card.
    rivers: Vec<Mutex<Worker>>,
    threads: usize,
}

impl<'a> TurnResponse<'a> {
    fn new(x: &'a Contender, seat: u8, board: &'a [Card], threads: usize) -> Self {
        let buckets = match x.cards.exact {
            Some(2) => (0..HANDS as u16).map(Some).collect(),
            _ => x.cards.rows.hand_buckets(2, board),
        };
        let rivers = (0..52u8)
            .filter(|c| !board.contains(c))
            .map(|c| {
                let mut w = Worker::new(&x.tree, x.tree.max_buckets());
                let full = [board[0], board[1], board[2], board[3], c];
                w.deal.set(&full);
                w.buckets[1].set(&w.deal, &x.cards, &x.tree.buckets, &full);
                Mutex::new(w)
            })
            .collect();
        TurnResponse { x, seat, board, buckets, rivers, threads }
    }

    /// Values of all 1,326 hands at `node` against the opponent's `reach`.
    fn value(&self, node: Node, reach: &[f32]) -> Vec<f32> {
        if let Node::Decision(id) = node {
            let d = self.x.tree.decisions[id as usize];
            let children = self.x.tree.children_of(&d);
            if d.street == 2 && d.player == self.seat {
                return children
                    .iter()
                    .map(|&c| self.value(c, reach))
                    .fold(vec![f32::NEG_INFINITY; HANDS], |a, v| a.iter().zip(v).map(|(x, y)| x.max(y)).collect());
            }
            if d.street == 2 {
                let mut out = vec![0.0; HANDS];
                let b = self.x.tree.buckets[2] as usize;
                for (k, &c) in children.iter().enumerate() {
                    let run = &self.x.profile.p[d.offset + k * b..d.offset + (k + 1) * b];
                    let next: Vec<f32> =
                        reach.iter().zip(&self.buckets).map(|(r, j)| j.map_or(0.0, |j| r * run[j as usize])).collect();
                    for (o, v) in out.iter_mut().zip(self.value(c, &next)) {
                        *o += v;
                    }
                }
                return out;
            }
        }
        // The betting on the turn is over: average over the river cards.
        let out = Mutex::new(vec![0.0f32; HANDS]);
        parallel_for(
            self.rivers.len(),
            self.threads,
            1,
            || (),
            |_, i| {
                let w = &mut *self.rivers[i].lock().unwrap();
                w.reach.load(&w.deal, reach);
                let mut t =
                    Table { a: self.x, b: self.x, seat: self.seat, deal: &w.deal, buckets: &w.buckets, rng: None };
                t.best_response(node, &mut w.reach, &mut w.frames, &mut w.out);
                let mut out = out.lock().unwrap();
                for (&v, &(_, h)) in w.out.iter().zip(&w.deal.ranked) {
                    // Two disjoint hands leave 44 river cards.
                    out[h as usize] += v / 44.0;
                }
            },
        );
        debug_assert_eq!(self.board.len(), 4);
        out.into_inner().unwrap()
    }
}

/// How much best responses win from `x` in a turn spot, averaged over seats.
fn turn_exploitability(x: &Contender, board: &[Card], ranges: &[Range; 2], threads: usize) -> f64 {
    (0..2u8)
        .map(|seat| {
            let v = TurnResponse::new(x, seat, board, threads).value(x.tree.root, &ranges[1 - seat as usize]);
            v.iter().zip(&ranges[seat as usize]).map(|(&v, &r)| v as f64 * r as f64).sum::<f64>()
        })
        .sum()
}

/// A public situation at the start of a street, with the ranges the players
/// really have there. Their products sum to a hand's weight in the averages.
struct Spot {
    root: GameState,
    seq: Seq,
    board: Vec<Card>,
    ranges: [Range; 2],
}

/// Opponents a solution is scored against: the blueprint, and the blueprint
/// folding, calling or raising far too often. A solution that only fits the
/// blueprint shows up as a loss against one of the others.
pub const OPPONENTS: [&str; 4] = ["blueprint", "folder", "caller", "raiser"];

/// How much more often the biased opponents take their favourite action.
const BIAS: f32 = 10.0;

/// Scores of a solution in a [`Spot`]: big blinds, summed over the weights of
/// all pairs of hands.
#[derive(Clone, Copy, Debug, Default)]
struct Score {
    /// Per opponent and seat: winnings of playing the solution on this street
    /// and the blueprint after it, minus those of playing the blueprint.
    gain: [[f64; 2]; OPPONENTS.len()],
    /// Best responses to the whole solution and to the blueprint (river only).
    response: [f64; 2],
    /// Weight of all pairs of hands.
    pairs: f64,
}

impl Spot {
    /// `solution` on this street, and the blueprint `base` after it.
    fn then_blueprint(&self, solution: &Contender, base: &Contender) -> Contender {
        let mut p = solution.profile.p.clone();
        for (d, b) in solution.tree.decisions.iter().zip(&base.tree.decisions) {
            if d.street as usize > self.root.street() {
                let size = d.n as usize * base.tree.buckets[d.street as usize] as usize;
                p[d.offset..d.offset + size].copy_from_slice(&base.profile.p[b.offset..b.offset + size]);
            }
        }
        Contender { tree: solution.tree.clone(), cards: solution.cards.clone(), profile: Profile { p } }
    }

    /// The blueprint `base` with a taste for one kind of action:
    /// 0 fold, 1 check or call, 2 raise.
    fn biased(&self, bp: &Blueprint, base: &Contender, kind: usize) -> Contender {
        let mut p = base.profile.p.clone();
        for d in &base.tree.decisions {
            let width = base.tree.buckets[d.street as usize] as usize;
            let list = &bp.config.actions.streets[d.street as usize];
            let favourite: Vec<bool> = (0..d.n as usize)
                .map(|k| {
                    let action = list[base.tree.indices[d.first_child as usize + k] as usize];
                    kind == match action {
                        AbstractAction::Fold => 0,
                        AbstractAction::CheckCall => 1,
                        _ => 2,
                    }
                })
                .collect();
            for b in 0..width {
                let at = |k: usize| d.offset + k * width + b;
                favourite.iter().enumerate().filter(|(_, &f)| f).for_each(|(k, _)| p[at(k)] *= BIAS);
                let total: f32 = (0..d.n as usize).map(|k| p[at(k)]).sum();
                (0..d.n as usize).for_each(|k| p[at(k)] /= total.max(1e-9));
            }
        }
        Contender { tree: base.tree.clone(), cards: base.cards.clone(), profile: Profile { p } }
    }

    /// Score `whole`, a solution of this spot. Turn and river spots are scored
    /// exactly, flop spots on `runouts` random runouts. Also returns the
    /// blueprint for this spot.
    fn score(
        &self,
        bp: &Blueprint,
        whole: &Contender,
        runouts: usize,
        threads: usize,
        rng: &mut Rng,
    ) -> Result<(Score, Contender), String> {
        let street = self.root.street();
        let base = bp.below(&self.root, self.seq)?;
        let found = self.then_blueprint(whole, &base);
        let others: Vec<Contender> = (0..OPPONENTS.len() - 1).map(|k| self.biased(bp, &base, k)).collect();
        let opponents: Vec<&Contender> = std::iter::once(&base).chain(&others).collect();
        let live: Vec<Card> = (0..52).filter(|c| !self.board.contains(c)).collect();
        let mut full = [0; 5];
        full[..self.board.len()].copy_from_slice(&self.board);
        let boards: Vec<[Card; 5]> = match street {
            3 => vec![full],
            2 => live.iter().map(|&c| [full[0], full[1], full[2], full[3], c]).collect(),
            _ => (0..runouts)
                .map(|_| {
                    let mut cards = live.clone();
                    rng.partial_shuffle(&mut cards, 2);
                    [full[0], full[1], full[2], cards[0], cards[1]]
                })
                .collect(),
        };
        // The share of runouts that fit two disjoint hands.
        let fit = [0.0, 45.0 * 44.0 / (49.0 * 48.0), 44.0 / 48.0, 1.0][street] * boards.len() as f64;
        let total = Mutex::new(Score::default());
        let worker = || Worker::new(&found.tree, found.tree.max_buckets().max(base.tree.max_buckets()));
        parallel_for(boards.len(), threads, 1, worker, |w, i| {
            let b = &boards[i];
            let mut part = Score::default();
            w.deal.set(b);
            for seat in 0..2usize {
                let mine: Vec<f32> = w.deal.ranked.iter().map(|&(_, h)| self.ranges[seat][h as usize]).collect();
                let weigh = |out: &[f32; H]| out.iter().zip(&mine).map(|(&v, &r)| v as f64 * r as f64).sum::<f64>();
                w.reach.load(&w.deal, &self.ranges[1 - seat]);
                part.pairs += weigh(w.reach.live(&w.deal)) / 2.0;
                let mut play = |a: &Contender, b_: &Contender, respond: bool| {
                    for (x, c) in w.buckets.iter_mut().zip([a, b_]) {
                        x.set(&w.deal, &c.cards, &c.tree.buckets, b);
                    }
                    w.reach.load(&w.deal, &self.ranges[1 - seat]);
                    let mut t = Table { a, b: b_, seat: seat as u8, deal: &w.deal, buckets: &w.buckets, rng: None };
                    if respond {
                        t.best_response(a.tree.root, &mut w.reach, &mut w.frames, &mut w.out);
                    } else {
                        t.value(a.tree.root, &mut w.reach, &mut w.frames, &mut w.out);
                    }
                    weigh(&w.out)
                };
                for (gain, o) in part.gain.iter_mut().zip(&opponents) {
                    gain[seat] = play(&found, o, false) - play(&base, o, false);
                }
                if street == 3 {
                    part.response[0] += play(whole, whole, true) / 2.0;
                    part.response[1] += play(&base, &base, true) / 2.0;
                }
            }
            let mut t = total.lock().unwrap();
            for (x, y) in t.gain.iter_mut().flatten().zip(part.gain.iter().flatten()) {
                *x += y / fit;
            }
            for (x, y) in t.response.iter_mut().zip(part.response) {
                *x += y / fit;
            }
            t.pairs += part.pairs / fit;
        });
        Ok((total.into_inner().unwrap(), base))
    }
}

/// One spot of [`search_gain`], in big blinds, averaged over both seats.
#[derive(Clone, Copy, Debug)]
pub struct GainSample {
    pub pot: f64,
    /// Against each of [`OPPONENTS`]: what playing the searched strategy on
    /// this street and the blueprint after it wins, minus what playing the
    /// blueprint throughout wins.
    pub gain: [f64; OPPONENTS.len()],
    /// What best responses win in the spot, averaged over both seats, against
    /// the solution's own plan and against the blueprint (turn and river).
    pub exploit_search: f64,
    pub exploit_blueprint: f64,
    pub iterations: u64,
    pub decisions: usize,
    /// Hands dealt until one reached the street.
    pub dealt: u64,
}

/// Sample an action from the frequencies of whole ranges: `options[k]` is
/// the acting range after action `k`. Returns the action and the range,
/// reweighted so that its expected mass does not change.
fn sample_range(options: Vec<Range>, board: &[Card], rng: &mut Rng) -> Option<(usize, Range)> {
    let dead: u64 = board.iter().fold(0, |m, &c| m | 1 << c);
    let fits = |h: usize| dead & (1 << HAND_CARDS[h][0] | 1 << HAND_CARDS[h][1]) == 0;
    let q: Vec<f64> = options.iter().map(|r| (0..HANDS).filter(|&h| fits(h)).map(|h| r[h] as f64).sum()).collect();
    let total: f64 = q.iter().sum();
    let last = q.iter().rposition(|&x| x > 0.0)?;
    let mut u = rng.uniform() * total;
    let mut pick = last;
    for (k, &x) in q.iter().enumerate() {
        if u < x {
            pick = k;
            break;
        }
        u -= x;
    }
    let scale = (total / q[pick]) as f32;
    let range = options.into_iter().nth(pick)?.into_iter().map(|x| x * scale).collect();
    Some((pick, range))
}

/// The acting range after each action of blueprint node `id`.
fn blueprint_options(bp: &Blueprint, id: u32, n: usize, board: &[Card], range: &Range) -> Vec<Range> {
    (0..n)
        .map(|k| {
            let mut r = range.clone();
            bp.weigh(id, k, board, &mut r);
            r
        })
        .collect()
}

/// Deal blueprint-against-blueprint hands until one reaches `street`, search
/// that spot once, and compare the solution with the blueprint. Hole cards
/// are integrated out.
pub fn search_gain(
    bp: &Blueprint,
    street: usize,
    options: &SearchOptions,
    runouts: usize,
    seed: u64,
) -> Result<GainSample, String> {
    let e = |e: crate::game::GameError| e.to_string();
    let mut rng = Rng::new(seed.wrapping_mul(0xD6E8_FEB8_6659_FD93) ^ 0x005E_A6C4);
    let deck: Vec<Card> = (0..52).collect();
    let mut dealt = 0;
    let mut spot = 'hand: loop {
        dealt += 1;
        let mut cards = deck.clone();
        rng.partial_shuffle(&mut cards, 5);
        let mut s = GameState::new_hand(&bp.config.game, 0, &deck).map_err(e)?;
        let mut seq = Seq::EMPTY;
        let mut ranges = [vec![1.0; HANDS], vec![1.0; HANDS]];
        while let Some(p) = s.current_player() {
            let board = &cards[..board_len(s.street())];
            if s.street() == street {
                break 'hand Spot { root: s, seq, board: board.to_vec(), ranges };
            }
            let list = bp.config.actions.legal(&s);
            let next = blueprint_options(bp, bp.nodes[&seq.0], list.len, board, &ranges[p]);
            let Some((k, r)) = sample_range(next, board, &mut rng) else { continue 'hand };
            ranges[p] = r;
            s.apply(list.action[k]).map_err(e)?;
            seq = seq.push(list.index[k]);
        }
    };
    for r in &mut spot.ranges {
        normalize(r, &spot.board);
    }
    let mut searched = spot.ranges.clone();
    searched.iter_mut().for_each(|r| mix_uniform(r, &spot.board, options.range_mix));
    let begin = Instant::now();
    let rows = bp.strategy.cards.rows.clone();
    let buckets = bp.config.cards.buckets;
    let mut game = Subgame::new(&spot.root, &spot.board, &[], searched, &bp.config.actions, rows, buckets, seed)?;
    if options.warm_start[street] > 0.0 {
        game.warm_start(bp, bp.nodes[&spot.seq.0], options.warm_start[street]);
    }
    let budget = Duration::from_secs_f64(options.seconds[street]).saturating_sub(begin.elapsed());
    game.solve(budget, options.max_iterations[street], options.threads);

    let whole = game.contender();
    let (score, base) = spot.score(bp, &whole, runouts, options.threads, &mut rng)?;
    let response = match street {
        2 => [&whole, &base].map(|x| turn_exploitability(x, &spot.board, &spot.ranges, options.threads) / 2.0),
        _ => score.response,
    };
    Ok(GainSample {
        pot: spot.root.pot() as f64 / spot.root.big_blind() as f64,
        gain: score.gain.map(|x| (x[0] + x[1]) / 2.0 / score.pairs),
        exploit_search: response[0] / score.pairs,
        exploit_blueprint: response[1] / score.pairs,
        iterations: game.iterations,
        decisions: game.decisions(),
        dealt,
    })
}

/// What a [`Searcher`] in `seat` gains over the blueprint in one dealt hand,
/// in big blinds, against each of [`OPPONENTS`] by street (index 0 unused).
/// The hands leading to a street are those of a blueprint opponent.
///
/// The hand is played by whole ranges. At the start of every street the
/// searcher solves it as it would at the table, with the ranges it believes
/// in, and the solution is scored with the ranges the players really have:
/// this street searched and the rest of the hand on the blueprint, against
/// the blueprint alone. Those differences add up to the difference between
/// searching every street and never searching, and they carry far less noise
/// than results of played hands. Each searched street is continued in
/// `branches` ways (by street), because later streets are quicker to solve
/// and vary more.
pub fn search_hand(
    searcher: &mut Searcher,
    seat: u8,
    runouts: usize,
    branches: [usize; 4],
    seed: u64,
) -> Result<[[f64; 4]; OPPONENTS.len()], String> {
    let deck: Vec<Card> = (0..52).collect();
    let state = GameState::new_hand(&searcher.blueprint.config.game, 0, &deck).map_err(|e| e.to_string())?;
    let rng = Rng::new(seed.wrapping_mul(0xD6E8_FEB8_6659_FD93) ^ 0x3A_7C15);
    let mut m = MeasuredHand { searcher, seat, runouts, branches, rng, gains: Default::default() };
    let spot = Spot { root: state, seq: Seq::EMPTY, board: Vec::new(), ranges: [vec![1.0; HANDS], vec![1.0; HANDS]] };
    m.street(spot, None, 1.0)?;
    Ok(m.gains)
}

struct MeasuredHand<'a> {
    searcher: &'a mut Searcher,
    seat: u8,
    runouts: usize,
    branches: [usize; 4],
    rng: Rng,
    gains: [[f64; 4]; OPPONENTS.len()],
}

impl MeasuredHand<'_> {
    /// Score the street that starts at `spot`, where the searcher believes
    /// in the ranges `belief`, then play it on.
    fn street(&mut self, spot: Spot, belief: Option<[Range; 2]>, weight: f64) -> Result<(), String> {
        let street = spot.root.street();
        let mut solved = None;
        if street > 0 {
            self.searcher.hand = None;
            self.searcher.solve(&spot.root, &spot.board, belief)?;
            let mut game = self.searcher.hand.take().expect("just solved").game;
            let threads = self.searcher.options.threads;
            let whole = game.contender();
            let (score, _) = spot.score(&self.searcher.blueprint, &whole, self.runouts, threads, &mut self.rng)?;
            // All pairs of hands: C(52, 2) * C(50, 2), of which this many
            // fit the board; the others would have been dealt another one.
            let fitting = (HANDS * 1225) as f64 * FIT[street];
            for (total, gain) in self.gains.iter_mut().zip(score.gain) {
                total[street] += weight * gain[self.seat as usize] / fitting;
            }
            solved = Some(game);
        }
        for _ in 0..self.branches[street] {
            self.play(&spot, solved.as_mut(), weight / self.branches[street] as f64)?;
        }
        Ok(())
    }

    /// Play the street of `spot` once, and go on to the next one.
    fn play(&mut self, spot: &Spot, mut solved: Option<&mut Subgame>, weight: f64) -> Result<(), String> {
        let street = spot.root.street();
        let start = spot.root.history().len();
        let (mut s, mut seq, mut ranges) = (spot.root.clone(), spot.seq, spot.ranges.clone());
        while s.street() == street {
            let Some(p) = s.current_player() else { return Ok(()) };
            let bp = &self.searcher.blueprint;
            let list = bp.config.actions.legal(&s);
            let next = match &mut solved {
                Some(game) if p as u8 == self.seat => {
                    let path: Vec<Action> = s.history()[start..].iter().map(|h| h.action).collect();
                    let nodes = game.walk(&path).ok_or("the hand is on the tree")?;
                    let probs = game.strategy(nodes[path.len()].0);
                    let range = &ranges[p];
                    probs.chunks_exact(HANDS).map(|run| run.iter().zip(range).map(|(p, x)| p * x).collect()).collect()
                }
                _ => blueprint_options(bp, bp.nodes[&seq.0], list.len, &spot.board, &ranges[p]),
            };
            let Some((k, r)) = sample_range(next, &spot.board, &mut self.rng) else { return Ok(()) };
            ranges[p] = r;
            s.apply(list.action[k]).map_err(|e| e.to_string())?;
            seq = seq.push(list.index[k]);
        }
        if s.is_terminal() {
            return Ok(());
        }
        let path: Vec<Action> = s.history()[start..].iter().map(|h| h.action).collect();
        let belief = solved.and_then(|game| game.ranges_after(&path));
        let mut live: Vec<Card> = (0..52).filter(|c| !spot.board.contains(c)).collect();
        let new = board_len(s.street()) - spot.board.len();
        self.rng.partial_shuffle(&mut live, new);
        let mut board = spot.board.clone();
        board.extend_from_slice(&live[..new]);
        self.street(Spot { root: s, seq, board, ranges }, belief, weight)
    }
}

/// Share of the disjoint pairs of hands that fit a random board, by street.
const FIT: [f64; 4] = [
    1.0,
    (48.0 * 47.0 * 46.0) / (52.0 * 51.0 * 50.0),
    (48.0 * 47.0 * 46.0 * 45.0) / (52.0 * 51.0 * 50.0 * 49.0),
    (48.0 * 47.0 * 46.0 * 45.0 * 44.0) / (52.0 * 51.0 * 50.0 * 49.0 * 48.0),
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abstraction::AbstractAction::*;
    use crate::boards::hand_index;
    use crate::cards::cards_from_str;
    use crate::game::GameConfig;
    use crate::range_cfr::tests::{tiny_cards, tiny_config};
    use crate::range_cfr::RangeTrainer;

    const LONG: f64 = 600.0;

    fn hand(s: &str) -> usize {
        let c = cards_from_str(s).unwrap();
        hand_index(c[0], c[1])
    }

    fn state(stack: i64, button: usize, actions: &[Action]) -> GameState {
        let deck: Vec<Card> = (0..52).collect();
        let mut s = GameState::new_hand(&GameConfig::new(2, stack, 50, 100, 0), button, &deck).unwrap();
        for &a in actions {
            s.apply(a).unwrap();
        }
        s
    }

    /// The tiny game (10 big blinds) with 20 instead, briefly trained.
    fn blueprint(iterations: u64) -> Blueprint {
        let config = SolverConfig { game: GameConfig::new(2, 2_000, 50, 100, 0), ..tiny_config() };
        let mut t = RangeTrainer::with_cards(config.clone(), tiny_cards().1.clone()).unwrap();
        t.run(iterations, 4, || true).unwrap();
        let p = t.profile(true);
        Blueprint::new(config, t.contender(p))
    }

    /// Search that stops at `iterations`, so that one thread is repeatable.
    fn options(iterations: u64) -> SearchOptions {
        SearchOptions { seconds: [LONG; 4], max_iterations: [iterations; 4], ..Default::default() }
    }

    #[test]
    fn river_solution_matches_poker_theory() {
        // Player 1 acts first with the nuts or nothing, half each; player 0
        // can only beat a bluff. With one pot-sized bet, player 1 bets every
        // nut hand and half as many bluffs, and player 0 calls half the time.
        let street = vec![Fold, CheckCall, RaisePot(1.0)];
        let actions = ActionAbstraction { streets: [(); 4].map(|_| street.clone()), max_raises: 1, ..Default::default() };
        let check = Action::check_call();
        let root = state(10_000, 0, &[check; 6]);
        assert_eq!((root.street(), root.current_player()), (3, Some(1)));
        let board = cards_from_str("KsQd7h4c2s").unwrap();
        let (nuts, air) = (["KdKc", "KdKh", "KcKh"], ["5d3d", "6c3c", "6h5h"]);
        let mut first = vec![0.0; HANDS];
        nuts.iter().chain(&air).for_each(|h| first[hand(h)] = 1.0);
        let mut second = vec![0.0; HANDS];
        ["JsJd", "TsTd", "9s9d"].iter().for_each(|h| second[hand(h)] = 1.0);
        let rows = tiny_cards().1.clone();
        let mut g = Subgame::new(&root, &board, &[], [second, first], &actions, rows, [169, 5, 5, 8], 0).unwrap();
        g.solve(Duration::from_secs_f64(LONG), 4_000, 1);
        let bet = actions.legal(&root).action[1];
        assert_eq!(bet, Action::raise_to(200), "a pot-sized bet");
        let id = g.walk(&[]).unwrap()[0].0;
        let p = g.strategy(id);
        for h in nuts {
            assert!(p[HANDS + hand(h)] > 0.98, "{h} bets {}", p[HANDS + hand(h)]);
        }
        let bluffs: f32 = air.iter().map(|h| p[HANDS + hand(h)]).sum();
        assert!((bluffs - 1.5).abs() < 0.06, "{bluffs} bluffs for 3 value bets");
        let (id, list) = *g.walk(&[bet]).unwrap().last().unwrap();
        assert_eq!(list.actions(), &[Action::fold(), check]);
        let p = g.strategy(id);
        let calls: f32 = ["JsJd", "TsTd", "9s9d"].iter().map(|h| p[HANDS + hand(h)]).sum();
        assert!((calls / 3.0 - 0.5).abs() < 0.03, "calls {}", calls / 3.0);
    }

    #[test]
    fn search_is_harder_to_exploit_than_the_blueprint() {
        let bp = blueprint(2_000);
        let mean = |street: usize, o: &SearchOptions| {
            let s: Vec<GainSample> = (0..6).map(|i| search_gain(&bp, street, o, 4, i).unwrap()).collect();
            let avg = |f: fn(&GainSample) -> f64| s.iter().map(f).sum::<f64>() / s.len() as f64;
            assert!(s.iter().all(|x| x.exploit_search > -1e-3 && x.exploit_blueprint > -1e-3), "{s:?}");
            (avg(|x| x.exploit_search), avg(|x| x.exploit_blueprint), avg(|x| x.pot))
        };
        let (river, before, pot) = mean(3, &options(1_000));
        assert!(river < 0.01 * pot && river < 0.1 * before, "river: {river} of {pot}, blueprint {before}");
        let turn = SearchOptions { threads: 4, warm_start: [0.0; 4], ..options(4_000) };
        let (long, before, _) = mean(2, &turn);
        let (short, _, _) = mean(2, &SearchOptions { max_iterations: [100; 4], ..turn });
        assert!(long < 0.5 * short && long < before, "turn: {long}, short solve {short}, blueprint {before}");
    }

    #[test]
    fn warm_start_reproduces_the_blueprint() {
        // Without any iterations a warm-started solve plays the blueprint.
        let bp = blueprint(1_000);
        let o = SearchOptions { warm_start: [100.0; 4], ..options(0) };
        for street in 1..4 {
            let s = search_gain(&bp, street, &o, 4, 1).unwrap();
            assert_eq!(s.iterations, 0);
            assert!(s.gain.iter().all(|x| x.abs() < 1e-4), "street {street}: {s:?}");
        }
    }

    #[test]
    fn blueprint_ranges_follow_the_betting() {
        let bp = blueprint(1_000);
        let check = Action::check_call();
        let s = state(2_000, 0, &[check, check, check]);
        let board = cards_from_str("AhKd7c").unwrap();
        // Only the preflop actions, then the flop check as well.
        let (r, at) = bp.ranges(&s, 2, &board).unwrap();
        let (r2, _) = bp.ranges(&s, 3, &board).unwrap();
        assert_eq!(bp.strategy.tree.decisions[at.unwrap() as usize].street, 1);
        assert_eq!((r[0][hand("AhQd")], r[1][hand("AhQd")]), (0.0, 0.0), "blocked by the board");
        let prob = |id: u32, street: usize, h: usize, k: usize| {
            let d = bp.strategy.tree.decisions[id as usize];
            let bucket = bp.strategy.cards.rows.hand_buckets(street, &board[..board_len(street)])[h].unwrap();
            bp.strategy.profile.p
                [bp.strategy.tree.row(&d, bucket as u32).start + k * bp.strategy.tree.buckets[street] as usize]
        };
        let Node::Decision(top) = bp.strategy.tree.root else { panic!("the root is a decision") };
        let (a, b) = (hand("QsQh"), hand("7h2c"));
        let want = prob(top, 0, a, 1) / prob(top, 0, b, 1);
        assert!((r[0][a] / r[0][b] / want - 1.0).abs() < 1e-4);
        // Player 1 checked the flop.
        let want = prob(at.unwrap(), 1, a, 0) / prob(at.unwrap(), 1, b, 0);
        assert!((r2[1][a] / r2[1][b] / (r[1][a] / r[1][b]) / want - 1.0).abs() < 1e-3);
    }

    #[test]
    fn searcher_plays_a_hand_with_unforeseen_bets() {
        let mut s = Searcher::new(blueprint(500), options(60));
        let board = cards_from_str("AhKd7c2s9h").unwrap();
        let (check, bet) = (Action::check_call(), Action::raise_to);
        // Preflop limp; player 1 bets 137 into 200, which no abstraction has.
        let mut line = vec![check, check, bet(137)];
        let flop = s.decide(&state(2_000, 0, &line), &board[..3]).unwrap();
        assert_eq!(flop.actions.actions()[..2], [Action::fold(), check]);
        assert!(!flop.reused);
        for h in (0..HANDS).step_by(101) {
            let total: f32 = (0..flop.actions.len).map(|a| flop.probs[a * HANDS + h]).sum();
            assert!((total - 1.0).abs() < 1e-4);
        }
        // We raise and get a raise of an odd size: a new tree, in which our
        // first decision stays as it was played.
        let raise = flop.actions.action[2];
        line.extend([raise, bet(raise.amount * 2 + 13)]);
        let second = s.decide(&state(2_000, 0, &line), &board[..3]).unwrap();
        let g = &s.hand.as_ref().unwrap().game;
        assert_eq!(g.core.played.values().collect::<Vec<_>>(), vec![&flop.probs]);
        let before = g.ranges[0].clone();
        // Our turn range is the flop range times the probability with which
        // each hand played our two actions there: the raise and the call.
        line.extend([check, check]);
        let turn = state(2_000, 0, &line);
        assert_eq!((turn.street(), turn.current_player()), (2, Some(0)));
        s.decide(&turn, &board[..4]).unwrap();
        let call = second.actions.position_of_action(check).unwrap();
        let played = |h: usize| flop.probs[2 * HANDS + h] * second.probs[call * HANDS + h];
        let mut want: Range = (0..HANDS).map(|h| before[h] * played(h)).collect();
        assert!(want.iter().any(|&x| x > 0.0));
        normalize(&mut want, &board[..4]);
        mix_uniform(&mut want, &board[..4], s.options.range_mix);
        let ours = &s.hand.as_ref().unwrap().game.ranges[0];
        for (h, (x, y)) in ours.iter().zip(&want).enumerate() {
            assert!((x - y).abs() < 1e-6, "hand {h}: {x} instead of {y}");
        }
        // Checking behind and asking again on the same street continues.
        assert!(s.decide(&turn, &board[..4]).unwrap().reused);
        assert!(s.decide(&state(2_000, 0, &[]), &[]).is_err(), "preflop is not searched");
    }

    #[test]
    fn unforeseen_bets_get_a_trained_answer() {
        // A bet the solver would never make has no weight in its solution.
        // The answer to it must still be worked out, on every street and with
        // very few iterations, and not stay at a uniform guess.
        let board = cards_from_str("AhKd7c2s9h").unwrap();
        let (check, bet) = (Action::check_call(), Action::raise_to);
        let mut s = Searcher::new(blueprint(3_000), options(40));
        for street in 1..4usize {
            let mut line = vec![check; 2 * street];
            for (first, known) in [(137, false), (200, true)] {
                line.truncate(2 * street);
                line.push(bet(first));
                s.new_hand();
                let r = s.decide(&state(2_000, 0, &line), &board[..street + 2]).unwrap();
                let p = |h: &str, a: usize| r.probs[a * HANDS + hand(h)];
                let last = r.actions.len - 1;
                assert_eq!(r.actions.action[last], bet(1_900), "all-in is an option");
                assert!(p("AsAc", 0) < 0.02, "street {street}, known {known}: folds aces {}", p("AsAc", 0));
                let shove: f32 = ["4d3d", "5s3c", "6s4c", "8d3s"].iter().map(|h| p(h, last)).sum::<f32>() / 4.0;
                assert!(shove < 0.1, "street {street}, known {known}: shoves junk {shove}");
            }
        }
    }

    #[test]
    fn seats_are_relative_to_the_button() {
        let bp = blueprint(300);
        let board = cards_from_str("AhKd7c2s9h").unwrap();
        let line = [Action::check_call(); 5];
        let mut s = Searcher::new(bp, options(30));
        let a = s.decide(&state(2_000, 0, &line), &board[..4]).unwrap();
        s.new_hand();
        let b = s.decide(&state(2_000, 1, &line), &board[..4]).unwrap();
        assert_eq!((a.actions.actions(), &a.probs), (b.actions.actions(), &b.probs));
    }
}
