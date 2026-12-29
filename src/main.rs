//! Run with cargo run --release -- <model> <dataset>.
mod dataset;
mod models;
mod train;

use dataset::Dataset;
use rand::{SeedableRng, rngs::StdRng};

const SEED: u64 = 42;
const USAGE: &str =
    "Usage: cargo run --release -- <mlp|attention|moe|sparse|multi_head|resnet|rnn|transformer> <names|shakespeare>
Default: mlp names";

fn main() -> std::io::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let (model, dataset) = match args.as_slice() {
        [] => ("mlp", "names"),
        [flag] if flag == "--help" || flag == "-h" => {
            println!("{USAGE}");
            return Ok(());
        }
        [m, d]
            if matches!(
                m.as_str(),
                "mlp"
                    | "attention"
                    | "moe"
                    | "sparse"
                    | "multi_head"
                    | "resnet"
                    | "rnn"
                    | "transformer"
            ) && matches!(d.as_str(), "names" | "shakespeare") =>
        {
            (m.as_str(), d.as_str())
        }
        _ => {
            eprintln!("{USAGE}");
            std::process::exit(2);
        }
    };

    let mut rng = StdRng::seed_from_u64(SEED);

    let data = Dataset::load(dataset, &mut rng)?;
    println!("Training {model} on {dataset}");
    train::run(model, &data, &mut rng);
    Ok(())
}
