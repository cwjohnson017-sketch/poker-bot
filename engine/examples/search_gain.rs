//! What searching one street gains over the blueprint, in mbb.
//!
//! ```text
//! cargo run --release --example search_gain -- <strategy.bin> <street 1-3> <spots> <seconds> [key=value ...]
//! ```
//!
//! Options: `threads` and `warm` (warm start iterations). Each spot comes from
//! blueprint self-play. River spots run one per thread; earlier streets use all
//! threads for each spot.

use std::collections::HashMap;
use std::sync::Mutex;

use poker_engine::boards::parallel_for;
use poker_engine::mccfr::BlueprintStrategy;
use poker_engine::range_cfr::Contender;
use poker_engine::subgame::{search_gain, Blueprint, GainSample, SearchOptions, OPPONENTS};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (street, spots, seconds): (usize, usize, f64) =
        (args[1].parse().expect("street"), args[2].parse().expect("spots"), args[3].parse().expect("seconds"));
    let keys: HashMap<&str, f64> =
        args[4..].iter().filter_map(|a| a.split_once('=')).map(|(k, v)| (k, v.parse().expect("number"))).collect();
    let threads = keys.get("threads").map_or(4, |&x| x as usize);
    let strategy = BlueprintStrategy::load(&args[0]).expect("strategy file");
    let bp = Blueprint::new(strategy.config.clone(), Contender::new(&strategy, threads).expect("strategy"));
    let each = if street == 3 { 1 } else { threads };
    let mut options = SearchOptions { seconds: [seconds; 4], threads: each, ..Default::default() };
    if let Some(&w) = keys.get("warm") {
        options.warm_start = [w as f32; 4];
    }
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
    let mean = |f: &dyn Fn(&GainSample) -> f64| samples.iter().map(f).sum::<f64>() / n;
    println!(
        "street {street}, {n} spots, {seconds}s {keys:?}: reached by {:.0}% of hands; pot {:.1} bb; {:.0} iterations on {:.0} nodes",
        100.0 / mean(&|s| s.dealt as f64), mean(&|s| s.pot), mean(&|s| s.iterations as f64), mean(&|s| s.decisions as f64)
    );
    let gains: Vec<String> = OPPONENTS
        .iter()
        .enumerate()
        .map(|(k, name)| {
            let m = mean(&|s| s.gain[k]);
            let se = (mean(&|s| (s.gain[k] - m).powi(2)) / (n - 1.0).max(1.0)).sqrt();
            format!("{name} {:+.0} +- {:.0}", 1e3 * m, 1960.0 * se)
        })
        .collect();
    println!("  gain in mbb per spot against: {}", gains.join(", "));
    if street > 1 {
        println!(
            "  a best response wins {:.0} mbb from the search, {:.0} mbb from the blueprint",
            1e3 * mean(&|s| s.exploit_search),
            1e3 * mean(&|s| s.exploit_blueprint)
        );
    }
}
