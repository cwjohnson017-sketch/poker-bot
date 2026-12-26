//! Throughput of the range-based trainer.
//!
//! ```text
//! cargo run --release --example range_bench [-- <threads> <seconds> <stack_bb> <buckets>]
//! ```
use std::time::Instant;

use poker_engine::abstraction::{ActionAbstraction, CardAbstractionSpec};
use poker_engine::game::GameConfig;
use poker_engine::mccfr::SolverConfig;
use poker_engine::range_cfr::RangeTrainer;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let threads: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(4);
    let secs: f64 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(10.0);
    let stack_bb: i64 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(100);
    let buckets: u32 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(1000);
    let dir = std::env::var("BUCKETS").ok();
    let tables = match &dir {
        Some(d) => [None, Some(format!("{d}/flop.npy")), Some(format!("{d}/turn.npy")), Some(format!("{d}/river.npy"))],
        None => Default::default(),
    };
    let config = SolverConfig {
        game: GameConfig::new(2, stack_bb * 100, 50, 100, 0),
        actions: ActionAbstraction::default(),
        cards: CardAbstractionSpec { buckets: [169, buckets, buckets, buckets], hs_samples: 8, tables },
        ..Default::default()
    };
    let t = Instant::now();
    let mut tr = RangeTrainer::new(config, threads).unwrap();
    println!(
        "setup {:.1}s: {} decision nodes, {} infosets, {} values, depth {}, {:.2} GB",
        t.elapsed().as_secs_f64(),
        tr.tree().decisions.len(),
        tr.tree().infosets,
        tr.tree().values,
        tr.tree().max_depth,
        tr.memory_bytes() as f64 / 1e9
    );
    let start = Instant::now();
    let mut chunk = 200;
    while start.elapsed().as_secs_f64() < secs {
        let st = tr.run(chunk, threads, || true).unwrap();
        println!(
            "{:>6.1}s it={:>8} it/s={:>7.0} nodes/s={:>9.0} nodes/it={:.0}",
            start.elapsed().as_secs_f64(),
            tr.iterations(),
            st.iterations as f64 / st.seconds,
            st.nodes as f64 / st.seconds,
            st.nodes as f64 / st.iterations as f64
        );
        chunk = (st.iterations as f64 / st.seconds * 3.0) as u64 + 1;
    }
}
