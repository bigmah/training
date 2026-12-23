//! A character-level MLP language model (Bengio et al. 2003, makemore part 2).
//! It reads the last CONTEXT characters of a name and predicts the next one.

use burn::{
    backend::{Autodiff, Metal},
    module::AutodiffModule,
    nn::{Embedding, EmbeddingConfig, Linear, LinearConfig, loss::CrossEntropyLossConfig},
    optim::{AdamWConfig, GradientsParams, Optimizer},
    prelude::*,
    tensor::{activation, backend::AutodiffBackend},
};
use rand::{Rng, SeedableRng, rngs::StdRng, seq::SliceRandom};
use std::time::Instant;

type Gpu = Metal; // wgpu, compiling its shaders to Metal's language
type TrainGpu = Autodiff<Gpu>; // the same backend, also recording gradients

const VOCAB: usize = 27; // '.' (start/end of a name) is 0, 'a'..='z' are 1..=26
const CONTEXT: usize = 3; // how many characters the model sees
const EMBED: usize = 10; // numbers used to describe one character
const HIDDEN: usize = 200;
const LAYERS: usize = 2; // how many hidden layers
const BATCH: usize = 512;
const STEPS: usize = 10_000;
const MAX_LR: f64 = 5e-3;
const MIN_LR: f64 = 1e-4;
const SEED: u64 = 42;

fn encode(c: char) -> i32 {
    if c == '.' {
        0
    } else {
        c as i32 - 'a' as i32 + 1
    }
}

fn decode(id: usize) -> char {
    if id == 0 {
        '.'
    } else {
        (b'a' + id as u8 - 1) as char
    }
}

/// Every (context, next character) pair in a set of names, held on the GPU.
struct Dataset<B: Backend> {
    x: Tensor<B, 2, Int>, // [examples, CONTEXT]
    y: Tensor<B, 1, Int>, // [examples]
    len: usize,
}

impl<B: Backend> Dataset<B> {
    /// "emma" becomes ... -> e, ..e -> m, .em -> m, emm -> a, mma -> .
    fn new(names: &[&str], device: &B::Device) -> Self {
        let (mut x, mut y) = (Vec::new(), Vec::new());
        for name in names {
            let mut context = [0; CONTEXT];
            for c in name.chars().chain(['.']) {
                let next = encode(c);
                x.extend(context);
                y.push(next);
                context.rotate_left(1);
                context[CONTEXT - 1] = next;
            }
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
    fn new(device: &B::Device) -> Self {
        let mut hidden = vec![LinearConfig::new(CONTEXT * EMBED, HIDDEN).init(device)];
        for _ in 1..LAYERS {
            hidden.push(LinearConfig::new(HIDDEN, HIDDEN).init(device));
        }
        Self {
            embedding: EmbeddingConfig::new(VOCAB, EMBED).init(device),
            hidden,
            output: LinearConfig::new(HIDDEN, VOCAB).init(device),
        }
    }

    /// Returns one unnormalised score (logit) per possible next character.
    fn forward(&self, x: Tensor<B, 2, Int>) -> Tensor<B, 2> {
        let x = self.embedding.forward(x); // [batch, CONTEXT, EMBED]
        let mut x = x.flatten::<2>(1, 2); // [batch, CONTEXT * EMBED]
        for layer in &self.hidden {
            x = layer.forward(x).tanh(); // [batch, HIDDEN]
        }
        self.output.forward(x) // [batch, VOCAB]
    }

    fn loss(&self, x: Tensor<B, 2, Int>, y: Tensor<B, 1, Int>) -> Tensor<B, 1> {
        let logits = self.forward(x);
        CrossEntropyLossConfig::new()
            .init(&logits.device())
            .forward(logits, y)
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
            let val_loss = model
                .valid()
                .loss(val.x.clone(), val.y.clone())
                .into_scalar()
                .elem::<f32>();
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

/// Writes a name one character at a time, feeding each choice back in.
fn sample<B: Backend>(model: &Mlp<B>, device: &B::Device, rng: &mut StdRng) -> String {
    let mut context = [0i32; CONTEXT];
    let mut name = String::new();
    loop {
        let x = Tensor::<B, 1, Int>::from_ints(context, device).reshape([1, CONTEXT]);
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
        if next == 0 {
            return name;
        }
        name.push(decode(next));
        context.rotate_left(1);
        context[CONTEXT - 1] = next as i32;
    }
}

fn main() {
    let device = Default::default();
    TrainGpu::seed(&device, SEED); // weights
    let mut rng = StdRng::seed_from_u64(SEED); // shuffling, batches and sampling

    let text =
        std::fs::read_to_string("names.txt").expect("run this from the folder with names.txt");
    let mut names: Vec<&str> = text.lines().collect();
    names.shuffle(&mut rng);

    // 80% to learn from, 10% to watch progress, 10% to look at only once.
    let (train_end, val_end) = (names.len() * 8 / 10, names.len() * 9 / 10);
    let train_set = Dataset::<TrainGpu>::new(&names[..train_end], &device);
    let val_set = Dataset::<Gpu>::new(&names[train_end..val_end], &device);
    let test_set = Dataset::<Gpu>::new(&names[val_end..], &device);

    let model = Mlp::<TrainGpu>::new(&device);
    println!(
        "{} names, {} training examples, {} parameters",
        names.len(),
        train_set.len,
        model.num_params()
    );

    let model = train(model, &train_set, &val_set, &mut rng).valid();

    let train_loss = model
        .loss(train_set.x.inner(), train_set.y.inner())
        .into_scalar()
        .elem::<f32>();
    let test_loss = model
        .loss(test_set.x, test_set.y)
        .into_scalar()
        .elem::<f32>();
    println!("\ntrain loss {train_loss:.4}\ntest loss  {test_loss:.4}\n");

    for _ in 0..20 {
        println!("{}", sample(&model, &device, &mut rng));
    }
}
