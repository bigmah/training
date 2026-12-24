//! The MLP from src/main.rs, trained on Tiny Shakespeare instead of names.
//! It reads the last CONTEXT characters of the text and predicts the next one.

use burn::{
    backend::{Autodiff, Metal},
    module::AutodiffModule,
    nn::{Embedding, EmbeddingConfig, Linear, LinearConfig, loss::CrossEntropyLossConfig},
    optim::{AdamWConfig, GradientsParams, Optimizer},
    prelude::*,
    tensor::{activation, backend::AutodiffBackend},
};
use rand::{Rng, SeedableRng, rngs::StdRng};
use std::time::Instant;

type Gpu = Metal; // wgpu, compiling its shaders to Metal's language
type TrainGpu = Autodiff<Gpu>; // the same backend, also recording gradients

const CONTEXT: usize = 8; // how many characters the model sees
const EMBED: usize = 10; // numbers used to describe one character
const HIDDEN: usize = 200;
const LAYERS: usize = 2; // how many hidden layers
const BATCH: usize = 512;
const EVAL_CHUNK: usize = 16_384;
const STEPS: usize = 10_000;
const MAX_LR: f64 = 5e-3;
const MIN_LR: f64 = 1e-4;
const SEED: u64 = 42;

/// Gives every distinct character in the text an id: its position in `chars`.
struct Vocab {
    chars: Vec<char>,
}

impl Vocab {
    fn new(text: &str) -> Self {
        let mut chars: Vec<char> = text.chars().collect();
        chars.sort();
        chars.dedup();
        Self { chars }
    }

    fn encode(&self, text: &str) -> Vec<i32> {
        text.chars()
            .map(|c| self.chars.binary_search(&c).unwrap() as i32)
            .collect()
    }
}

/// Every (context, next character) pair in a stretch of text, held on the GPU.
struct Dataset<B: Backend> {
    x: Tensor<B, 2, Int>, // [examples, CONTEXT]
    y: Tensor<B, 1, Int>, // [examples]
    len: usize,
}

impl<B: Backend> Dataset<B> {
    /// Slides a window along the text: with a CONTEXT of 5, "First" -> ' ', "irst " -> C, "rst C" -> i
    fn new(ids: &[i32], device: &B::Device) -> Self {
        let (mut x, mut y) = (Vec::<i32>::new(), Vec::<i32>::new());
        for window in ids.windows(CONTEXT + 1) {
            x.extend_from_slice(&window[..CONTEXT]);
            y.push(window[CONTEXT]);
        }
        let len = y.len();
        Self {
            x: Tensor::<B, 1, Int>::from_ints(x.as_slice(), device).reshape([len, CONTEXT]),
            y: Tensor::from_ints(y.as_slice(), device),
            len,
        }
    }

    fn random_batch(&self, rng: &mut StdRng) -> (Tensor<B, 2, Int>, Tensor<B, 1, Int>) {
        let picks: Vec<i32> = (0..BATCH)
            .map(|_| rng.random_range(0..self.len as i32))
            .collect();
        let picks = Tensor::<B, 1, Int>::from_ints(picks.as_slice(), &self.x.device());
        (
            self.x.clone().select(0, picks.clone()),
            self.y.clone().select(0, picks),
        )
    }
}

#[derive(Module, Debug)]
struct Mlp<B: Backend> {
    embedding: Embedding<B>,
    hidden: Vec<Linear<B>>,
    output: Linear<B>,
}

impl<B: Backend> Mlp<B> {
    fn new(vocab: usize, device: &B::Device) -> Self {
        let mut hidden = vec![LinearConfig::new(CONTEXT * EMBED, HIDDEN).init(device)];
        for _ in 1..LAYERS {
            hidden.push(LinearConfig::new(HIDDEN, HIDDEN).init(device));
        }
        Self {
            embedding: EmbeddingConfig::new(vocab, EMBED).init(device),
            hidden,
            output: LinearConfig::new(HIDDEN, vocab).init(device),
        }
    }

    /// Returns one unnormalised score (logit) per possible next character.
    fn forward(&self, x: Tensor<B, 2, Int>) -> Tensor<B, 2> {
        let x = self.embedding.forward(x); // [batch, CONTEXT, EMBED]
        let mut x = x.flatten::<2>(1, 2); // [batch, CONTEXT * EMBED]
        for layer in &self.hidden {
            x = layer.forward(x).tanh(); // [batch, HIDDEN]
        }
        self.output.forward(x) // [batch, vocab]
    }

    fn loss(&self, x: Tensor<B, 2, Int>, y: Tensor<B, 1, Int>) -> Tensor<B, 1> {
        let logits = self.forward(x);
        CrossEntropyLossConfig::new()
            .init(&logits.device())
            .forward(logits, y)
    }

    /// The average loss over a whole dataset, in chunks to keep GPU memory low.
    fn dataset_loss(&self, data: &Dataset<B>) -> f32 {
        let mut total = 0.0;
        for start in (0..data.len).step_by(EVAL_CHUNK) {
            let end = (start + EVAL_CHUNK).min(data.len);
            let (x, y) = (data.x.clone(), data.y.clone());
            let loss = self.loss(x.slice(start..end), y.slice(start..end));
            total += loss.into_scalar().elem::<f32>() * (end - start) as f32;
        }
        total / data.len as f32
    }
}

/// Follows a cosine from MAX_LR down to MIN_LR.
fn learning_rate(step: usize) -> f64 {
    let progress = step as f64 / STEPS as f64;
    MIN_LR + 0.5 * (MAX_LR - MIN_LR) * (1.0 + (std::f64::consts::PI * progress).cos())
}

fn train<B: AutodiffBackend>(
    mut model: Mlp<B>,
    train: &Dataset<B>,
    val: &Dataset<B::InnerBackend>,
    rng: &mut StdRng,
) -> Mlp<B> {
    let mut optimizer = AdamWConfig::new().init();
    let start = Instant::now();
    for step in 0..=STEPS {
        if step % 1000 == 0 {
            // `valid()` is the model without gradient tracking.
            let val_loss = model.valid().dataset_loss(val);
            println!(
                "step {step:>5}  val loss {val_loss:.4}  {:.1}s",
                start.elapsed().as_secs_f32()
            );
        }
        if step == STEPS {
            break;
        }
        let (x, y) = train.random_batch(rng);
        let loss = model.loss(x, y); // forward
        let grads = GradientsParams::from_grads(loss.backward(), &model); // backward
        model = optimizer.step(learning_rate(step), model, grads); // update
    }
    model
}

/// Writes `length` characters, feeding each choice back in.
fn sample<B: Backend>(
    model: &Mlp<B>,
    vocab: &Vocab,
    length: usize,
    device: &B::Device,
    rng: &mut StdRng,
) -> String {
    // Start as if the text so far were only blank lines.
    let mut context: Vec<i32> = vocab.encode(&"\n".repeat(CONTEXT));
    let mut text = String::new();
    for _ in 0..length {
        let x = Tensor::<B, 1, Int>::from_ints(context.as_slice(), device).reshape([1, CONTEXT]);
        let probs = activation::softmax(model.forward(x), 1);
        let probs: Vec<f32> = probs.into_data().iter::<f32>().collect();

        // Pick a character with chance equal to its probability.
        let mut r = rng.random::<f32>();
        let next = probs
            .iter()
            .position(|p| {
                r -= p;
                r < 0.0
            })
            .unwrap_or(0);
        text.push(vocab.chars[next]);
        context.rotate_left(1);
        context[CONTEXT - 1] = next as i32;
    }
    text
}

fn main() {
    let device = Default::default();
    TrainGpu::seed(&device, SEED); // weights
    let mut rng = StdRng::seed_from_u64(SEED); // batches and sampling

    let text =
        std::fs::read_to_string("input.txt").expect("run this from the folder with input.txt");
    let vocab = Vocab::new(&text);
    let ids = vocab.encode(&text);

    // The first 80% to learn from, then 10% to watch progress, 10% to look at only once.
    // Not shuffled: neighbouring windows overlap, so that would leak training text.
    let (train_end, val_end) = (ids.len() * 8 / 10, ids.len() * 9 / 10);
    let train_set = Dataset::<TrainGpu>::new(&ids[..train_end], &device);
    let val_set = Dataset::<Gpu>::new(&ids[train_end..val_end], &device);
    let test_set = Dataset::<Gpu>::new(&ids[val_end..], &device);

    let model = Mlp::<TrainGpu>::new(vocab.chars.len(), &device);
    println!(
        "{} distinct characters, {} training examples, {} parameters",
        vocab.chars.len(),
        train_set.len,
        model.num_params()
    );

    let model = train(model, &train_set, &val_set, &mut rng);

    let train_set = Dataset {
        x: train_set.x.inner(),
        y: train_set.y.inner(),
        len: train_set.len,
    };
    let model = model.valid();
    println!("\ntrain loss {:.4}", model.dataset_loss(&train_set));
    println!("test loss  {:.4}\n", model.dataset_loss(&test_set));

    println!("{}", sample(&model, &vocab, 500, &device, &mut rng));
}
