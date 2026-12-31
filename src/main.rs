//! Run with cargo run --release -- <model> <dataset>.
mod dataset;
mod models;
mod tokenizer;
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
  <model> <dataset> [tokenizer]    train, then save to weights/
  sample <model> <dataset> [tokenizer]  evaluate and sample saved weights
  tokenizer <dataset> <tokenizer>  train a tokenizer, or load it, and show how it cuts text
  push <user@host:project> <port>  copy weights/ to a remote machine
  pull <user@host:project> <port>  copy weights/ from a remote machine
  vast offers [max $/hr]           list RTX 5090s for rent on vast.ai (default max: 1)
  vast up [max $/hr]               rent the cheapest one and set it up
  vast list                        list rented machines
  vast train <id> <model> <dataset> [tokenizer]  train on a rented machine, then pull weights/
  vast down <id>                   destroy a rented machine, ending its billing
Models: mlp attention moe sparse multi_head resnet rnn transformer
Datasets: names shakespeare
Tokenizers: chars (one token per character), bpe<vocab size> like bpe1000
  A BPE tokenizer is trained on the dataset the first time, then kept in weights/
Default: mlp names chars";

fn usage_error() -> ! {
    eprintln!("{USAGE}");
    std::process::exit(2);
}

fn check_names(model: &str, dataset: &str, tokenizer: &str) {
    if !train::MODELS.contains(&model)
        || !matches!(dataset, "names" | "shakespeare")
        || !tokenizer::is_valid(tokenizer)
    {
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
        ["train", machine, model, dataset, rest @ ..] if rest.len() <= 1 => {
            let tokenizer = rest.first().copied().unwrap_or("chars");
            check_names(model, dataset, tokenizer);
            vast::train(id(machine), model, dataset, tokenizer)
        }
        ["down", machine] => vast::down(id(machine)),
        _ => usage_error(),
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let args: Vec<_> = args.iter().map(String::as_str).collect();
    let (model, dataset, tokenizer, saved) = match args.as_slice() {
        [] => ("mlp", "names", "chars", false),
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
        ["tokenizer", dataset, tokenizer] => {
            check_names("mlp", dataset, tokenizer);
            let data = Dataset::load(dataset, tokenizer, &mut StdRng::seed_from_u64(SEED))?;
            data.describe();
            return Ok(());
        }
        ["sample", model, dataset] => (*model, *dataset, "chars", true),
        ["sample", model, dataset, tokenizer] => (*model, *dataset, *tokenizer, true),
        [model, dataset] => (*model, *dataset, "chars", false),
        [model, dataset, tokenizer] => (*model, *dataset, *tokenizer, false),
        _ => usage_error(),
    };
    check_names(model, dataset, tokenizer);

    let mut rng = StdRng::seed_from_u64(SEED);

    let data = Dataset::load(dataset, tokenizer, &mut rng)?;
    let path = weights::path(model, dataset, tokenizer);
    if saved {
        println!("Loading {}", path.display());
        train::run_saved(model, &data, &path, &mut rng)
    } else {
        println!("Training {model} on {dataset} with {tokenizer} tokens");
        train::run(model, &data, &path, &mut rng)
    }
}
