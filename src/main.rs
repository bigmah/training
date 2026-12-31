//! Run with cargo run --release -- <model> <dataset>.
mod dataset;
mod models;
mod train;
mod utils {
    pub(crate) mod weights;
}

use dataset::Dataset;
use rand::{SeedableRng, rngs::StdRng};
use utils::weights;

const SEED: u64 = 42;
const USAGE: &str = "Usage: cargo run --release -- <command>
  <model> <dataset>                train, then save to weights/
  sample <model> <dataset>         evaluate and sample saved weights
  push <user@host:project> <port>  copy weights/ to a remote machine
  pull <user@host:project> <port>  copy weights/ from a remote machine
Models: mlp attention moe sparse multi_head resnet rnn transformer
Datasets: names shakespeare
Default: mlp names";

fn usage_error() -> ! {
    eprintln!("{USAGE}");
    std::process::exit(2);
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let args: Vec<_> = args.iter().map(String::as_str).collect();
    let (model, dataset, saved) = match args.as_slice() {
        [] => ("mlp", "names", false),
        ["--help" | "-h"] => {
            println!("{USAGE}");
            return Ok(());
        }
        [command @ ("push" | "pull"), remote, port] if remote.contains(':') => {
            let Ok(port) = port.parse() else {
                usage_error()
            };
            return match *command {
                "push" => weights::push(remote, port),
                _ => weights::pull(remote, port),
            };
        }
        ["sample", model, dataset] => (*model, *dataset, true),
        [model, dataset] => (*model, *dataset, false),
        _ => usage_error(),
    };
    if !train::MODELS.contains(&model) || !matches!(dataset, "names" | "shakespeare") {
        usage_error();
    }

    let mut rng = StdRng::seed_from_u64(SEED);

    let data = Dataset::load(dataset, &mut rng)?;
    let path = weights::path(model, dataset);
    if saved {
        println!("Loading {}", path.display());
        train::run_saved(model, &data, &path, &mut rng)
    } else {
        println!("Training {model} on {dataset}");
        train::run(model, &data, &path, &mut rng)
    }
}
