use crate::{
    dataset::{Dataset, Vocab},
    mlp::Mlp,
    resnet::{self, ResNet},
};
use burn::{
    backend::{Autodiff, Metal},
    module::AutodiffModule,
    nn::loss::CrossEntropyLossConfig,
    optim::{AdamWConfig, GradientsParams, Optimizer},
    prelude::*,
    tensor::{activation, backend::AutodiffBackend},
};
use rand::{Rng, rngs::StdRng};
use std::time::Instant;

type Gpu = Metal; // wgpu, compiling its shaders to Metal's language
type TrainGpu = Autodiff<Gpu>; // the same backend, also recording gradients

#[cfg(not(test))]
const STEPS: usize = 10_000;
#[cfg(test)]
const STEPS: usize = 1;
const MAX_LR: f64 = 5e-3;
const MIN_LR: f64 = 1e-4;

const MLP_CONTEXT: usize = 8;

#[derive(Module, Debug)]
enum Model<B: Backend> {
    Mlp(Mlp<B>),
    ResNet(ResNet<B>),
}

impl<B: Backend> Model<B> {
    // Input length, training batch size, evaluation batch size.
    fn batches(&self) -> (usize, usize, usize) {
        match self {
            Self::Mlp(_) => (MLP_CONTEXT, 512, 16384),
            Self::ResNet(_) => (128, 32, 64),
        }
    }

    // Logits for a suffix of the input: one position for MLP, all for ResNet.
    fn forward(&self, x: Tensor<B, 2, Int>) -> Tensor<B, 3> {
        match self {
            Self::Mlp(m) => m.forward(x).unsqueeze_dim(1),
            Self::ResNet(m) => m.forward(x),
        }
    }

    fn loss(
        &self,
        ids: &[i32],
        starts: &[usize],
        positions: usize,
        device: &B::Device,
    ) -> Tensor<B, 1> {
        let (seq, _, _) = self.batches();
        let gather = |offset: usize, width: usize| {
            let values: Vec<i32> = starts
                .iter()
                .flat_map(|s| &ids[s + offset..s + offset + width])
                .copied()
                .collect();
            Tensor::<B, 1, Int>::from_ints(values.as_slice(), device)
        };
        let x = gather(0, seq).reshape([starts.len(), seq]);
        let logits = self.forward(x);
        let n = logits.dims()[1];
        let logits = logits.narrow(1, n - positions, positions);
        let targets = gather(seq + 1 - positions, positions);
        CrossEntropyLossConfig::new()
            .init(device)
            .forward(logits.flatten::<2>(0, 1), targets)
    }

    fn text_loss(&self, ids: &[i32], device: &B::Device) -> f32 {
        let (seq, _, batch_size) = self.batches();
        // Score only the second half of ResNet windows after warming up.
        let stride = match self {
            Self::Mlp(_) => 1,
            Self::ResNet(_) => seq / 2,
        };
        let starts: Vec<_> = (0..ids.len() - seq).step_by(stride).collect();
        let mut total = 0.0;
        for batch in starts.chunks(batch_size) {
            total += self
                .loss(ids, batch, stride, device)
                .into_scalar()
                .elem::<f32>()
                * batch.len() as f32;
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
        let (seq, batch, _) = model.batches();
        let positions = match &model {
            Model::Mlp(_) => 1,
            Model::ResNet(_) => seq,
        };
        let starts: Vec<usize> = (0..batch)
            .map(|_| rng.random_range(0..train.len() - seq))
            .collect();

        let loss = model.loss(train, &starts, positions, device); // forward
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
    let (initial, limit) = match model {
        Model::Mlp(_) => (MLP_CONTEXT, MLP_CONTEXT),
        Model::ResNet(_) => (1, resnet::CONTEXT),
    };
    let mut ids = vocab.encode(&"\n".repeat(initial));
    let mut text = String::new();
    for _ in 0..length {
        let context = &ids[ids.len().saturating_sub(limit)..];
        let x = Tensor::<B, 1, Int>::from_ints(context, device).reshape([1, context.len()]);
        let scores = model.forward(x);
        let last = scores.dims()[1] - 1;
        let logits = scores.narrow(1, last, 1).flatten::<1>(0, 2);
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

pub fn run(name: &str, data: &Dataset, rng: &mut StdRng) {
    let vocab = &data.vocab;
    let [train_ids, val_ids, test_ids] = &data.sets;
    let device = Default::default();
    TrainGpu::seed(&device, crate::SEED);
    let size = vocab.chars.len();
    let model: Model<TrainGpu> = match name {
        "mlp" => Model::Mlp(Mlp::new(size, MLP_CONTEXT, &device)),
        "resnet" => Model::ResNet(ResNet::new(size, &device)),
        _ => unreachable!(),
    };
    println!("{} parameters", model.num_params());

    let model = train(model, train_ids, val_ids, &device, rng).valid();
    println!("\ntrain loss {:.4}", model.text_loss(train_ids, &device));
    println!("test loss  {:.4}\n", model.text_loss(test_ids, &device));

    println!("{}", sample(&model, vocab, 500, &device, rng));
}

#[test]
fn both_models_train_evaluate_and_sample() {
    use rand::SeedableRng;
    let mut rng = StdRng::seed_from_u64(crate::SEED);
    let vocab = Vocab::new("ab\n");
    let ids = vocab.encode(&"ab\n".repeat(100));
    let device = Default::default();
    let models: [Model<TrainGpu>; 2] = [
        Model::Mlp(Mlp::new(3, MLP_CONTEXT, &device)),
        Model::ResNet(ResNet::new(3, &device)),
    ];
    for model in models {
        let model = train(model, &ids, &ids, &device, &mut rng).valid();
        assert!(model.text_loss(&ids, &device).is_finite());
        assert_eq!(sample(&model, &vocab, 4, &device, &mut rng).len(), 4);
    }
}
