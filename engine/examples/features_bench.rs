//! Time the exact whole-street bucket features.
//!
//! ```text
//! cargo run --release --example features_bench [-- <threads>]
//! ```
use std::time::Instant;

use poker_engine::boards::equity_features;

fn main() {
    let threads = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(4);
    for (street, name) in [(3, "river"), (2, "turn"), (1, "flop")] {
        let t = Instant::now();
        let f = equity_features(street, 10, threads);
        let w: f64 = f.weights.iter().map(|&x| x as f64).sum();
        let mean: f64 = f.equity.iter().zip(&f.weights).map(|(&e, &w)| e as f64 * w as f64).sum::<f64>() / w;
        println!(
            "{name}: {} classes, {w} raw hands, mean equity {mean:.6}, {:.1}s",
            f.weights.len(),
            t.elapsed().as_secs_f64()
        );
    }
}
