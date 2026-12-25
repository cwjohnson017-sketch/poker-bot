//! What searching a street gains over the blueprint, in mbb per hand.
//!
//! ```text
//! cargo run --release --example search_gain -- <strategy.bin> <street 1-3> <spots> <seconds> [threads] [warm start]
//! ```
//!
//! Each spot comes from blueprint self-play. River spots run one per thread;
//! earlier streets use all threads for each spot.

use std::sync::Mutex;

use poker_engine::boards::parallel_for;
use poker_engine::mccfr::BlueprintStrategy;
use poker_engine::range_cfr::Contender;
use poker_engine::subgame::{search_gain, Blueprint, SearchOptions};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let num = |i: usize, default: f64| args.get(i).and_then(|s| s.parse::<f64>().ok()).unwrap_or(default);
    let (street, spots, seconds, threads) =
        (num(2, 3.0) as usize, num(3, 100.0) as usize, num(4, 0.5), num(5, 4.0) as usize);
    let strategy = BlueprintStrategy::load(&args[1]).expect("strategy file");
    let bp = Blueprint::new(strategy.config.clone(), Contender::new(&strategy, threads).expect("strategy"));
    let each = if street == 3 { 1 } else { threads };
    let options = SearchOptions { seconds: [seconds; 4], threads: each, ..Default::default() };
    let options = match args.get(6) {
        Some(w) => SearchOptions { warm_start: [w.parse().expect("warm start"); 4], ..options },
        None => options,
    };
    let samples = Mutex::new(Vec::new());
    parallel_for(
        spots,
        threads / each,
        1,
        || (),
        |_, i| {
            let s = search_gain(&bp, street, &options, 12, i as u64).expect("search");
            samples.lock().unwrap().push(s);
        },
    );
    let samples = samples.into_inner().unwrap();
    let n = samples.len() as f64;
    let mean = |f: &dyn Fn(&poker_engine::subgame::GainSample) -> f64| samples.iter().map(f).sum::<f64>() / n;
    let gain = mean(&|s| s.gain);
    let se = (mean(&|s| (s.gain - gain).powi(2)) / (n - 1.0).max(1.0)).sqrt();
    let reach = 1.0 / mean(&|s| s.dealt as f64);
    println!(
        "street {street}, {n} spots, {seconds}s: gain {:+.0} +- {:.0} mbb per spot = {:+.1} +- {:.1} mbb per hand dealt",
        1e3 * gain, 1960.0 * se, 1e3 * gain * reach, 1960.0 * se * reach
    );
    println!(
        "  reached by {:.0}% of hands; pot {:.1} bb; {:.0} iterations on {:.0} decision nodes",
        100.0 * reach,
        mean(&|s| s.pot),
        mean(&|s| s.iterations as f64),
        mean(&|s| s.decisions as f64)
    );
    if street > 1 {
        println!("  following the solution's own plan to the end: {:+.0} mbb per spot", 1e3 * mean(&|s| s.gain_whole));
        println!(
            "  exploitability in the spot: search {:.1} mbb, blueprint {:.0} mbb",
            1e3 * mean(&|s| s.exploit_search),
            1e3 * mean(&|s| s.exploit_blueprint)
        );
    }
}
