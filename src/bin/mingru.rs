//! A small recurrent network (minGRU, Feng et al. 2024) on Tiny Shakespeare.
//! Instead of a fixed window it carries a memory along the text, one per layer.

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
const HIDDEN: usize = 96; // width of the character vectors and of each memory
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

/// A memory that is updated once per character:
///
///   gate   = sigmoid(linear(x))      how much to overwrite, 0 to 1
///   memory = (1 - gate) * memory + gate * candidate(x)
#[derive(Module, Debug)]
struct MinGru<B: Backend> {
    gate: Linear<B>,
    candidate: Linear<B>,
}

impl<B: Backend> MinGru<B> {
    /// Takes [batch, seq, HIDDEN] and the memory so far, [batch, HIDDEN].
    /// Returns the memory after every character, [batch, seq, HIDDEN].
    fn forward(&self, x: Tensor<B, 3>, memory: Tensor<B, 2>) -> Tensor<B, 3> {
        let gate = activation::sigmoid(self.gate.forward(x.clone()));
        let write = gate.clone() * self.candidate.forward(x);
        let keep = -gate + 1.0;

        // Treat the starting memory as something written just before the first character.
        let memory = memory.unsqueeze_dim::<3>(1);
        let write = Tensor::cat(vec![memory.clone(), write], 1);
        let keep = Tensor::cat(vec![memory.zeros_like(), keep], 1);
        let seq = write.dims()[1];
        scan(keep, write).narrow(1, 1, seq - 1)
    }
}

/// Computes memory[t] = keep[t] * memory[t - 1] + write[t] for every t at once.
///
/// Two updates in a row are themselves one update, so each pass merges every update
/// with the one `shift` places before it. The span covered doubles: 1, 2, 4, 8...
fn scan<B: Backend>(mut keep: Tensor<B, 3>, mut write: Tensor<B, 3>) -> Tensor<B, 3> {
    let [_, seq, _] = keep.dims();
    let mut shift = 1;
    while shift < seq {
        // Nothing comes before the start: keep everything, write nothing.
        let start = keep.clone().narrow(1, 0, shift);
        let earlier_keep = Tensor::cat(
            vec![start.ones_like(), keep.clone().narrow(1, 0, seq - shift)],
            1,
        );
        let earlier_write = Tensor::cat(
            vec![start.zeros_like(), write.clone().narrow(1, 0, seq - shift)],
            1,
        );
        write = keep.clone() * earlier_write + write;
        keep = keep * earlier_keep;
        shift *= 2;
    }
    write
}

#[derive(Module, Debug)]
struct Block<B: Backend> {
    norm: LayerNorm<B>,
    gru: MinGru<B>,
    output: Linear<B>,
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
                gru: MinGru {
                    gate: linear(HIDDEN),
                    candidate: linear(HIDDEN),
                },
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

    fn empty_memories(batch: usize, device: &B::Device) -> Vec<Tensor<B, 2>> {
        vec![Tensor::zeros([batch, HIDDEN], device); LAYERS]
    }

    /// Returns scores for the character after each position, and updates the memories.
    fn forward(&self, x: Tensor<B, 2, Int>, memories: &mut [Tensor<B, 2>]) -> Tensor<B, 3> {
        let [_, seq] = x.dims();
        let mut x = self.embedding.forward(x); // [batch, seq, HIDDEN]
        for (block, memory) in self.blocks.iter().zip(memories) {
            let states = block
                .gru
                .forward(block.norm.forward(x.clone()), memory.clone());
            *memory = states.clone().narrow(1, seq - 1, 1).squeeze_dim(1);
            x = x + block.output.forward(states); // residual: add to x, don't replace it
        }
        self.output.forward(self.norm.forward(x)) // [batch, seq, vocab]
    }

    fn loss(
        &self,
        x: Tensor<B, 2, Int>,
        y: Tensor<B, 2, Int>,
        memories: &mut [Tensor<B, 2>],
    ) -> Tensor<B, 1> {
        let logits = self.forward(x, memories);
        CrossEntropyLossConfig::new()
            .init(&logits.device())
            .forward(logits.flatten::<2>(0, 1), y.flatten::<1>(0, 1))
    }

    /// The average loss over a whole text. The text is cut into EVAL_BATCH long pieces that
    /// are read side by side, each carrying its memories from one sequence to the next.
    fn text_loss(&self, ids: &[i32], device: &B::Device) -> f32 {
        let piece = (ids.len() - 1) / EVAL_BATCH;
        let mut memories = Self::empty_memories(EVAL_BATCH, device);
        let (mut total, mut count) = (0.0, 0);
        for offset in (0..=piece - SEQ).step_by(SEQ) {
            let starts: Vec<usize> = (0..EVAL_BATCH).map(|i| i * piece + offset).collect();
            let (x, y) = sequences(ids, &starts, device);
            total += self.loss(x, y, &mut memories).into_scalar().elem::<f32>();
            count += 1;
        }
        total / count as f32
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
        let mut memories = Model::empty_memories(BATCH, device);
        let loss = model.loss(x, y, &mut memories); // forward
        let grads = GradientsParams::from_grads(loss.backward(), &model); // backward
        model = optimizer.step(learning_rate(step), model, grads); // update
    }
    model
}

/// Writes `length` characters, feeding each choice back in. Only the newest character
/// goes in each time: everything before it is in the memories.
fn sample<B: Backend>(
    model: &Model<B>,
    vocab: &Vocab,
    length: usize,
    device: &B::Device,
    rng: &mut StdRng,
) -> String {
    let mut memories = Model::<B>::empty_memories(1, device);
    let mut last = vocab.encode("\n")[0];
    let mut text = String::new();
    for _ in 0..length {
        let x = Tensor::<B, 2, Int>::from_ints([[last]], device);
        let logits = model.forward(x, &mut memories).flatten::<1>(0, 2);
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
        last = next as i32;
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
    use burn::tensor::Distribution;

    /// The all-at-once scan must match updating the memory one character at a time.
    #[test]
    fn scan_matches_the_loop() {
        let device = Default::default();
        let gru = MinGru::<Gpu> {
            gate: LinearConfig::new(HIDDEN, HIDDEN).init(&device),
            candidate: LinearConfig::new(HIDDEN, HIDDEN).init(&device),
        };
        for seq in [1, 2, 7, 128] {
            let x = Tensor::<Gpu, 3>::random([2, seq, HIDDEN], Distribution::Default, &device);
            let start = Tensor::<Gpu, 2>::random([2, HIDDEN], Distribution::Default, &device);

            let mut memory = start.clone().unsqueeze_dim::<3>(1);
            let mut steps = Vec::new();
            for t in 0..seq {
                let x = x.clone().narrow(1, t, 1);
                let gate = activation::sigmoid(gru.gate.forward(x.clone()));
                memory = (-gate.clone() + 1.0) * memory + gate * gru.candidate.forward(x);
                steps.push(memory.clone());
            }

            let expected = Tensor::cat(steps, 1);
            let error = (gru.forward(x, start) - expected).abs().max().into_scalar();
            assert!(error < 1e-4, "seq {seq}: off by {error}");
        }
    }
}
