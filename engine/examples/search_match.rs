//! The search agent against the blueprint it is built on, over whole hands.
//!
//! ```text
//! cargo run --release --example search_match -- <strategy.bin> <minutes> <flop s> <turn s> <river s> [threads]
//! ```

use std::time::Instant;

use poker_engine::mccfr::BlueprintStrategy;
use poker_engine::range_cfr::Contender;
use poker_engine::subgame::{search_hand, Blueprint, SearchOptions, Searcher, OPPONENTS};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let num = |i: usize, default: f64| args.get(i).and_then(|s| s.parse::<f64>().ok()).unwrap_or(default);
    let threads = num(6, 4.0) as usize;
    let strategy = BlueprintStrategy::load(&args[1]).expect("strategy file");
    let bp = Blueprint::new(strategy.config.clone(), Contender::new(&strategy, threads).expect("strategy"));
    let seconds = [0.0, num(3, 0.2), num(4, 0.1), num(5, 0.1)];
    let mut searcher = Searcher::new(bp, SearchOptions { seconds, threads, ..Default::default() });
    let (start, limit) = (Instant::now(), 60.0 * num(2, 1.0));
    let mut boards: Vec<[[f64; 4]; OPPONENTS.len()]> = Vec::new();
    let mut next_report = limit / 4.0;
    while start.elapsed().as_secs_f64() < limit {
        let mut sum = [[0.0; 4]; OPPONENTS.len()];
        for seat in 0..2u8 {
            let gains = search_hand(&mut searcher, seat, 12, [1, 3, 4, 1], boards.len() as u64).expect("hand");
            for (total, gain) in sum.iter_mut().zip(gains) {
                for street in 1..4 {
                    total[street] += gain[street] / 2.0;
                    total[0] += gain[street] / 2.0;
                }
            }
        }
        boards.push(sum);
        if start.elapsed().as_secs_f64() >= next_report {
            next_report += limit / 4.0;
            let n = boards.len() as f64;
            println!("{n} boards, both seats: what search gains, in mbb/hand");
            for (k, name) in OPPONENTS.iter().enumerate() {
                let stat = |i: usize| {
                    let m = boards.iter().map(|b| b[k][i]).sum::<f64>() / n;
                    let var = boards.iter().map(|b| (b[k][i] - m).powi(2)).sum::<f64>() / (n - 1.0) / n;
                    format!("{:+.0} +- {:.0}", 1e3 * m, 1960.0 * var.sqrt())
                };
                println!("  against the {name}: {} (flop {}, turn {}, river {})", stat(0), stat(1), stat(2), stat(3));
            }
        }
    }
}
