use crate::{
    dataset::Dataset,
    models::{
        attention::Attention, mlp::Mlp, moe::Moe, multi_head::MultiHead, resnet::ResNet, rnn::Rnn,
        sparse::SparseAttention, transformer::Transformer,
    },
    tokenizer::Tokenizer,
    utils::weights,
};
use burn::{
    backend::Autodiff,
    module::AutodiffModule,
    nn::loss::CrossEntropyLossConfig,
    optim::{AdamWConfig, GradientsParams, Optimizer},
    prelude::*,
    tensor::{activation, backend::AutodiffBackend},
};
use rand::{Rng, rngs::StdRng};
use std::{error::Error, path::Path, time::Instant};

#[cfg(target_os = "macos")]
type Gpu = burn::backend::Metal; // wgpu, compiling its shaders to Metal's language
#[cfg(target_os = "linux")]
type Gpu = burn::backend::Cuda; // NVIDIA GPUs
type TrainGpu = Autodiff<Gpu>; // the same backend, also recording gradients

#[cfg(not(test))]
const STEPS: usize = 10_000;
#[cfg(test)]
const STEPS: usize = 1;
const MAX_LR: f64 = 5e-3;
const MIN_LR: f64 = 1e-4;

const CONTEXT: usize = 8;
const BATCH: usize = 512;
const EVAL_BATCH: usize = 16_384;

/// The names `Model::new` accepts.
pub const MODELS: [&str; 8] = [
    "mlp",
    "attention",
    "moe",
    "sparse",
    "multi_head",
    "resnet",
    "rnn",
    "transformer",
];

#[derive(Module, Debug)]
enum Model<B: Backend> {
    Attention(Attention<B>),
    MultiHead(MultiHead<B>),
    SparseAttention(SparseAttention<B>),
    Moe(Moe<B>),
    Mlp(Mlp<B>),
    ResNet(ResNet<B>),
    Rnn(Rnn<B>),
    Transformer(Transformer<B>),
}

impl<B: Backend> Model<B> {
    fn new(name: &str, vocab: usize, device: &B::Device) -> Self {
        match name {
            "attention" => Self::Attention(Attention::new(vocab, CONTEXT, device)),
            "multi_head" => Self::MultiHead(MultiHead::new(vocab, CONTEXT, device)),
            "sparse" => Self::SparseAttention(SparseAttention::new(vocab, CONTEXT, device)),
            "moe" => Self::Moe(Moe::new(vocab, CONTEXT, device)),
            "mlp" => Self::Mlp(Mlp::new(vocab, CONTEXT, device)),
            "resnet" => Self::ResNet(ResNet::new(vocab, CONTEXT, device)),
            "rnn" => Self::Rnn(Rnn::new(vocab, device)),
            "transformer" => Self::Transformer(Transformer::new(vocab, CONTEXT, device)),
            _ => unreachable!(),
        }
    }

    fn forward(&self, x: Tensor<B, 2, Int>) -> Tensor<B, 2> {
        match self {
            Self::Attention(model) => model.forward(x),
            Self::MultiHead(model) => model.forward(x),
            Self::SparseAttention(model) => model.forward(x),
            Self::Moe(model) => model.forward(x),
            Self::Mlp(model) => model.forward(x),
            Self::ResNet(model) => model.forward(x),
            Self::Transformer(model) => model.forward(x),
            Self::Rnn(model) => model.forward(x),
        }
    }

    fn loss(&self, ids: &[i32], starts: &[usize], device: &B::Device) -> Tensor<B, 1> {
        // Each window predicts the single character immediately after it.
        let mut inputs = Vec::with_capacity(starts.len() * CONTEXT);
        let mut targets = Vec::with_capacity(starts.len());
        for &start in starts {
            inputs.extend_from_slice(&ids[start..start + CONTEXT]);
            targets.push(ids[start + CONTEXT]);
        }
        let x = Tensor::<B, 1, Int>::from_ints(inputs.as_slice(), device)
            .reshape([starts.len(), CONTEXT]);
        let y = Tensor::from_ints(targets.as_slice(), device);
        CrossEntropyLossConfig::new()
            .init(device)
            .forward(self.forward(x), y)
    }

    fn text_loss(&self, ids: &[i32], device: &B::Device) -> f32 {
        let starts: Vec<_> = (0..ids.len() - CONTEXT).collect();
        let mut total = 0.0;
        for batch in starts.chunks(EVAL_BATCH) {
            total += self.loss(ids, batch, device).into_scalar().elem::<f32>() * batch.len() as f32;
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
            .map(|_| rng.random_range(0..train.len() - CONTEXT))
            .collect();

        let loss = model.loss(train, &starts, device); // forward
        let grads = GradientsParams::from_grads(loss.backward(), &model); // backward
        model = optimizer.step(learning_rate(step), model, grads); // update
    }
    model
}

/// Feed the most recent context back into the model.
fn sample<B: Backend>(
    model: &Model<B>,
    tokenizer: &Tokenizer,
    length: usize,
    device: &B::Device,
    rng: &mut StdRng,
) -> String {
    let mut context = vec![tokenizer.encode("\n")[0]; CONTEXT];
    let mut ids = Vec::with_capacity(length);
    for _ in 0..length {
        let x = Tensor::<B, 1, Int>::from_ints(context.as_slice(), device).reshape([1, CONTEXT]);
        let logits = model.forward(x).flatten::<1>(0, 1);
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
        ids.push(next as i32);
        context.rotate_left(1);
        context[CONTEXT - 1] = next as i32;
    }
    tokenizer.decode(&ids)
}

/// Trains a new model and saves its weights to `path`.
pub fn run(
    name: &str,
    data: &Dataset,
    path: &Path,
    rng: &mut StdRng,
) -> Result<(), Box<dyn Error>> {
    let [train_ids, val_ids, _] = &data.sets;
    let device = Default::default();
    TrainGpu::seed(&device, crate::SEED);
    let model = Model::<TrainGpu>::new(name, data.tokenizer.len(), &device);
    println!("{} parameters", model.num_params());

    let model = train(model, train_ids, val_ids, &device, rng).valid();
    weights::save(&model, path)?;
    println!("\nsaved {}", path.display());
    report(&model, data, &device, rng);
    Ok(())
}

/// Evaluates and samples the weights saved at `path`, without training.
pub fn run_saved(
    name: &str,
    data: &Dataset,
    path: &Path,
    rng: &mut StdRng,
) -> Result<(), Box<dyn Error>> {
    let device = Default::default();
    let mut model = Model::<Gpu>::new(name, data.tokenizer.len(), &device);
    weights::load(&mut model, path)?;
    report(&model, data, &device, rng);
    Ok(())
}

fn report<B: Backend>(model: &Model<B>, data: &Dataset, device: &B::Device, rng: &mut StdRng) {
    let [train_ids, _, test_ids] = &data.sets;
    println!("\ntrain loss {:.4}", model.text_loss(train_ids, device));
    let test_loss = model.text_loss(test_ids, device);
    // Tokens of different sizes give different losses; per character they compare.
    let per_char = test_loss * test_ids.len() as f32 / data.chars[2] as f32;
    println!("test loss  {test_loss:.4}  ({per_char:.4} per character)\n");

    println!("{}", sample(model, &data.tokenizer, 500, device, rng));
}

#[test]
fn all_models_train_save_load_and_sample() {
    use rand::SeedableRng;
    let mut rng = StdRng::seed_from_u64(crate::SEED);
    let tokenizer = Tokenizer::chars("ab\n");
    let ids = tokenizer.encode(&"ab\n".repeat(100));
    let device = Default::default();
    let dir = std::env::temp_dir().join(format!("makemore-weights-{}", std::process::id()));
    for name in MODELS {
        let model = Model::<TrainGpu>::new(name, 3, &device);
        let model = train(model, &ids, &ids, &device, &mut rng).valid();
        let loss = model.text_loss(&ids, &device);
        assert!(loss.is_finite());
        assert_eq!(sample(&model, &tokenizer, 4, &device, &mut rng).len(), 4);

        let path = dir.join(format!("{name}.safetensors"));
        weights::save(&model, &path).unwrap();
        let mut loaded = Model::<Gpu>::new(name, 3, &device);
        assert_ne!(loaded.text_loss(&ids, &device), loss);
        weights::load(&mut loaded, &path).unwrap();
        assert!((loaded.text_loss(&ids, &device) - loss).abs() < 1e-5);

        // Weights for another vocabulary don't fit, and say so.
        let mut other = Model::<Gpu>::new(name, 4, &device);
        assert!(weights::load(&mut other, &path).is_err());
    }
    std::fs::remove_dir_all(dir).unwrap();
}
