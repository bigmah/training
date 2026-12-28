//! A causal character-level ResNet on Tiny Shakespeare.

use burn::{
    backend::{Autodiff, Metal},
    module::AutodiffModule,
    nn::{
        Embedding, EmbeddingConfig, LayerNorm, LayerNormConfig, Linear, LinearConfig,
        loss::CrossEntropyLossConfig,
    },
    optim::{AdamWConfig, GradientsParams, Optimizer},
    prelude::*,
    tensor::{activation, backend::AutodiffBackend},
};
use rand::{Rng, SeedableRng, rngs::StdRng};
use std::time::Instant;

type Gpu = Metal; // wgpu, compiling its shaders to Metal's language
type TrainGpu = Autodiff<Gpu>; // the same backend, also recording gradients

const SEQ: usize = 128; // characters per training sequence; every one is predicted
const HIDDEN: usize = 96; // width of the character vectors
const LAYERS: usize = 6;
const BATCH: usize = 32;
const EVAL_BATCH: usize = 64;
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

/// Sequences starting at each of `starts`, and the same sequences one character later.
fn sequences<B: Backend>(
    ids: &[i32],
    starts: &[usize],
    device: &B::Device,
) -> (Tensor<B, 2, Int>, Tensor<B, 2, Int>) {
    let gather = |offset: usize| {
        let picked: Vec<i32> = starts
            .iter()
            .flat_map(|s| &ids[s + offset..s + offset + SEQ])
            .copied()
            .collect();
        Tensor::<B, 1, Int>::from_ints(picked.as_slice(), device).reshape([starts.len(), SEQ])
    };
    (gather(0), gather(1))
}

#[derive(Module, Debug)]
struct Block<B: Backend> {
    norm: LayerNorm<B>,
    mix: Linear<B>,
    output: Linear<B>,
}

impl<B: Backend> Block<B> {
    fn forward(&self, x: Tensor<B, 3>, delay: usize) -> Tensor<B, 3> {
        let [batch, seq, width] = x.dims();
        let h = self.norm.forward(x.clone());
        // A two-tap causal convolution: mix each position with an earlier one.
        let padding = Tensor::zeros([batch, delay.min(seq), width], &h.device());
        let past = if delay >= seq {
            padding
        } else {
            Tensor::cat(vec![padding, h.clone().narrow(1, 0, seq - delay)], 1)
        };
        let hidden = self.mix.forward(Tensor::cat(vec![past, h], 2));
        x + self.output.forward(activation::relu(hidden))
    }
}

#[derive(Module, Debug)]
struct Model<B: Backend> {
    embedding: Embedding<B>,
    blocks: Vec<Block<B>>,
    norm: LayerNorm<B>,
    output: Linear<B>,
}

impl<B: Backend> Model<B> {
    fn new(vocab: usize, device: &B::Device) -> Self {
        let linear = |to| LinearConfig::new(HIDDEN, to).init(device);
        let norm = || LayerNormConfig::new(HIDDEN).init(device);
        let blocks = (0..LAYERS)
            .map(|_| Block {
                norm: norm(),
                mix: LinearConfig::new(2 * HIDDEN, HIDDEN).init(device),
                output: linear(HIDDEN),
            })
            .collect();
        Self {
            embedding: EmbeddingConfig::new(vocab, HIDDEN).init(device),
            blocks,
            norm: norm(),
            output: linear(vocab),
        }
    }

    fn forward(&self, x: Tensor<B, 2, Int>) -> Tensor<B, 3> {
        let mut x = self.embedding.forward(x);
        // Doubling the delay gives six blocks a 64-character context.
        for (i, block) in self.blocks.iter().enumerate() {
            x = block.forward(x, 1 << i);
        }
        self.output.forward(self.norm.forward(x))
    }

    fn loss(&self, x: Tensor<B, 2, Int>, y: Tensor<B, 2, Int>) -> Tensor<B, 1> {
        let logits = self.forward(x);
        CrossEntropyLossConfig::new()
            .init(&logits.device())
            .forward(logits.flatten::<2>(0, 1), y.flatten::<1>(0, 1))
    }

    /// Score the second half of overlapping windows after warming up the context.
    fn text_loss(&self, ids: &[i32], device: &B::Device) -> f32 {
        let stride = SEQ / 2;
        let starts: Vec<_> = (0..ids.len() - SEQ).step_by(stride).collect();
        let loss = CrossEntropyLossConfig::new().init(device);
        let mut total = 0.0;
        for batch in starts.chunks(EVAL_BATCH) {
            let (x, y) = sequences(ids, batch, device);
            let logits = self.forward(x).narrow(1, stride, stride);
            let targets = y.narrow(1, stride, stride);
            let mean = loss.forward(logits.flatten::<2>(0, 1), targets.flatten::<1>(0, 1));
            total += mean.into_scalar().elem::<f32>() * batch.len() as f32;
        }
        total / starts.len() as f32
    }
}

/// Follows a cosine from MAX_LR down to MIN_LR.
fn learning_rate(step: usize) -> f64 {
    let progress = step as f64 / STEPS as f64;
    MIN_LR + 0.5 * (MAX_LR - MIN_LR) * (1.0 + (std::f64::consts::PI * progress).cos())
}

fn train<B: AutodiffBackend>(
    mut model: Model<B>,
    train: &[i32],
    val: &[i32],
    device: &B::Device,
    rng: &mut StdRng,
) -> Model<B> {
    let mut optimizer = AdamWConfig::new().init();
    let start = Instant::now();
    for step in 0..=STEPS {
        if step % 1000 == 0 {
            // `valid()` is the model without gradient tracking.
            let val_loss = model.valid().text_loss(val, device);
            println!(
                "step {step:>5}  val loss {val_loss:.4}  {:.1}s",
                start.elapsed().as_secs_f32()
            );
        }
        if step == STEPS {
            break;
        }
        let starts: Vec<usize> = (0..BATCH)
            .map(|_| rng.random_range(0..train.len() - SEQ))
            .collect();
        let (x, y) = sequences(train, &starts, device);
        let loss = model.loss(x, y); // forward
        let grads = GradientsParams::from_grads(loss.backward(), &model); // backward
        model = optimizer.step(learning_rate(step), model, grads); // update
    }
    model
}

/// Feed the most recent context back into the model.
fn sample<B: Backend>(
    model: &Model<B>,
    vocab: &Vocab,
    length: usize,
    device: &B::Device,
    rng: &mut StdRng,
) -> String {
    let mut ids = vocab.encode("\n");
    let mut text = String::new();
    for _ in 0..length {
        let context = &ids[ids.len().saturating_sub(1 << LAYERS)..];
        let x = Tensor::<B, 1, Int>::from_ints(context, device).reshape([1, context.len()]);
        let logits = model
            .forward(x)
            .narrow(1, context.len() - 1, 1)
            .flatten::<1>(0, 2);
        let probs: Vec<f32> = activation::softmax(logits, 0)
            .into_data()
            .iter::<f32>()
            .collect();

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
        ids.push(next as i32);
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

    // The same split as shakespeare.rs: 80% train, 10% validation, 10% test.
    let (train_end, val_end) = (ids.len() * 8 / 10, ids.len() * 9 / 10);
    let (train_ids, val_ids, test_ids) =
        (&ids[..train_end], &ids[train_end..val_end], &ids[val_end..]);

    let model = Model::<TrainGpu>::new(vocab.chars.len(), &device);
    println!("{} parameters", model.num_params());

    let model = train(model, train_ids, val_ids, &device, &mut rng).valid();
    println!("\ntrain loss {:.4}", model.text_loss(train_ids, &device));
    println!("test loss  {:.4}\n", model.text_loss(test_ids, &device));

    println!("{}", sample(&model, &vocab, 500, &device, &mut rng));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn future_characters_do_not_change_prefix_scores() {
        let device = Default::default();
        let model = Model::<Gpu>::new(4, &device);
        let scores = |ids: &[i32]| {
            model.forward(Tensor::<Gpu, 1, Int>::from_ints(ids, &device).reshape([1, ids.len()]))
        };
        let prefix = scores(&[0, 1, 2]);
        let full = scores(&[0, 1, 2, 3, 0]);
        assert_eq!(full.dims(), [1, 5, 4]);
        let error = (prefix - full.narrow(1, 0, 3)).abs().max().into_scalar();
        assert!(error < 1e-4, "prefix changed by {error}");
    }
}
