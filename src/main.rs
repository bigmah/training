//! Run with cargo run --release -- <model> <dataset>.
mod dataset;
mod models;
mod train;
mod utils {
    pub(crate) mod vast;
    pub(crate) mod weights;
}

use dataset::Dataset;
use rand::{SeedableRng, rngs::StdRng};
use utils::{vast, weights};

const SEED: u64 = 42;
const MAX_PRICE: f64 = 1.0; // dollars an hour for a rented GPU
const USAGE: &str = "Usage: cargo run --release -- <command>
  <model> <dataset>                train, then save to weights/
  sample <model> <dataset>         evaluate and sample saved weights
  push <user@host:project> <port>  copy weights/ to a remote machine
  pull <user@host:project> <port>  copy weights/ from a remote machine
  vast offers [max $/hr]           list RTX 5090s for rent on vast.ai (default max: 1)
  vast up [max $/hr]               rent the cheapest one and set it up
  vast list                        list rented machines
  vast train <id> <model> <dataset>  train on a rented machine, then pull weights/
  vast down <id>                   destroy a rented machine, ending its billing
Models: mlp attention moe sparse multi_head resnet rnn transformer
Datasets: names shakespeare
Default: mlp names";

fn usage_error() -> ! {
    eprintln!("{USAGE}");
    std::process::exit(2);
}

fn check_names(model: &str, dataset: &str) {
    if !train::MODELS.contains(&model) || !matches!(dataset, "names" | "shakespeare") {
        usage_error();
    }
}

fn run_vast(args: &[&str]) -> Result<(), Box<dyn std::error::Error>> {
    let price = |max: &str| max.parse().unwrap_or_else(|_| usage_error());
    let id = |id: &str| id.parse().unwrap_or_else(|_| usage_error());
    match args {
        ["offers"] => vast::offers(MAX_PRICE),
        ["offers", max] => vast::offers(price(max)),
        ["up"] => vast::up(MAX_PRICE),
        ["up", max] => vast::up(price(max)),
        ["list"] => vast::list(),
        ["train", machine, model, dataset] => {
            check_names(model, dataset);
            vast::train(id(machine), model, dataset)
        }
        ["down", machine] => vast::down(id(machine)),
        _ => usage_error(),
    }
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
        ["vast", command @ ..] => return run_vast(command),
        ["sample", model, dataset] => (*model, *dataset, true),
        [model, dataset] => (*model, *dataset, false),
        _ => usage_error(),
    };
    check_names(model, dataset);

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
