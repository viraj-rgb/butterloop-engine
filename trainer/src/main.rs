//! Trains Butterloop's (768x10 king buckets, mirrored -> hidden)x2 -> 1x8 network.
//! Usage: butterloop-trainer <net id> <superbatches> <binpack>...
//! BUTTERLOOP_MINI=1 trains the compact form: one mirrored bucket and 8-bit input weights.
//! BUTTERLOOP_PAIRWISE=1 multiplies the two halves of the hidden layer instead of squaring it.
//! Environment: BUTTERLOOP_HIDDEN (default 512), BUTTERLOOP_WDL, the weight of game results (default 0.3).

use bullet_lib::{
    game::{
        inputs::{ChessBucketsMirrored, get_num_buckets},
        outputs::MaterialCount,
    },
    nn::{
        InitSettings, Shape,
        optimiser::{AdamW, AdamWParams},
    },
    trainer::{
        save::SavedFormat,
        schedule::{TrainingSchedule, TrainingSteps, lr, wdl},
        settings::LocalSettings,
    },
    value::{ValueTrainerBuilder, loader::SfBinpackLoader},
};
use sfbinpack::{
    TrainingDataEntry,
    chess::{piecetype::PieceType, r#move::MoveType},
};

/// King buckets for files a-d, own back rank first. Must match `KING_BUCKETS` in the engine.
#[rustfmt::skip]
const KING_BUCKETS: [usize; 32] = [
    0, 1, 2, 3,
    4, 4, 5, 5,
    6, 6, 6, 6,
    7, 7, 7, 7,
    8, 8, 8, 8,
    8, 8, 8, 8,
    9, 9, 9, 9,
    9, 9, 9, 9,
];
const MINI_BUCKETS: [usize; 32] = [0; 32];
/// Largest input weight that fits in 8 bits at a scale of 255.
const MINI_CLIP: f32 = 127.0 / 255.0;
const BUCKETS: usize = 8;
const SHUFFLE_BUFFER_MB: usize = 512;
const LOADER_THREADS: usize = 8;

/// Keeps quiet positions, where a static evaluation is meaningful.
fn quiet(entry: &TrainingDataEntry) -> bool {
    entry.ply >= 16
        && !entry.pos.is_checked(entry.pos.side_to_move())
        && entry.score.unsigned_abs() <= 10000
        && entry.mv.mtype() == MoveType::Normal
        && entry.pos.piece_at(entry.mv.to()).piece_type() == PieceType::None
}

fn setting<T: std::str::FromStr>(name: &str, default: T) -> T {
    match std::env::var(name) {
        Ok(text) => text.parse().unwrap_or_else(|_| panic!("{name} has a bad value: {text}")),
        Err(_) => default,
    }
}

fn main() {
    let hidden: usize = setting("BUTTERLOOP_HIDDEN", 512);
    let wdl_weight: f32 = setting("BUTTERLOOP_WDL", 0.3);
    let mini = setting("BUTTERLOOP_MINI", 0) == 1;
    let pairwise = setting("BUTTERLOOP_PAIRWISE", 0) == 1;
    let king_buckets = if mini { MINI_BUCKETS } else { KING_BUCKETS };
    let input_buckets = get_num_buckets(&king_buckets);
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [net_id, superbatches, data @ ..] = args.as_slice() else {
        eprintln!("usage: butterloop-trainer <net id> <superbatches> <binpack>...");
        std::process::exit(2);
    };
    let superbatches: usize = superbatches.parse().expect("superbatches must be a number");
    let files: Vec<&str> = data.iter().map(String::as_str).collect();

    let input_weights = SavedFormat::id("l0w")
                .transform(move |store, weights| {
                    let shared = store.get("l0f").values.f32().repeat(input_buckets);
                    weights.into_iter().zip(shared).map(|(a, b)| a + b).collect()
                })
                .round();
    let input_weights =
        if mini { input_weights.quantise::<i8>(255) } else { input_weights.quantise::<i16>(255) };

    let mut trainer = ValueTrainerBuilder::default()
        .dual_perspective()
        .optimiser(AdamW)
        .inputs(ChessBucketsMirrored::new(king_buckets))
        .output_buckets(MaterialCount::<BUCKETS>)
        .save_format(&[
            input_weights,
            SavedFormat::id("l0b").round().quantise::<i16>(255),
            SavedFormat::id("l1w").round().quantise::<i16>(64).transpose(),
            SavedFormat::id("l1b").round().quantise::<i16>(255 * 64),
        ])
        .loss_fn(|output, target| output.sigmoid().squared_error(target))
        .build(|builder, stm, ntm, buckets| {
            // Weights shared by all king buckets, so rare king squares still learn quickly.
            let shared = builder.new_weights("l0f", Shape::new(hidden, 768), InitSettings::Zeroed);
            let mut l0 = builder.new_affine("l0", 768 * input_buckets, hidden);
            l0.weights = l0.weights + shared.repeat(input_buckets);
            if pairwise {
                let l1 = builder.new_affine("l1", hidden, BUCKETS);
                let (own, other) = (l0.forward(stm).crelu(), l0.forward(ntm).crelu());
                let half = hidden / 2;
                let own = own.slice_rows(0, half) * own.slice_rows(half, hidden);
                let other = other.slice_rows(0, half) * other.slice_rows(half, hidden);
                l1.forward(own.concat(other)).select(buckets)
            } else {
                let l1 = builder.new_affine("l1", 2 * hidden, BUCKETS);
                let activated = l0.forward(stm).screlu().concat(l0.forward(ntm).screlu());
                l1.forward(activated).select(buckets)
            }
        });

    // The two weight sets are summed, so each gets half the usual range.
    let limit = if mini { MINI_CLIP / 2.0 } else { 0.99 };
    let clipping = AdamWParams { max_weight: limit, min_weight: -limit, ..Default::default() };
    trainer.optimiser.set_params_for_weight("l0w", clipping);
    trainer.optimiser.set_params_for_weight("l0f", clipping);

    let schedule = TrainingSchedule {
        net_id: net_id.clone(),
        eval_scale: 400.0,
        steps: TrainingSteps {
            batch_size: 16_384,
            batches_per_superbatch: 6104,
            start_superbatch: 1,
            end_superbatch: superbatches,
        },
        wdl_scheduler: wdl::ConstantWDL { value: wdl_weight },
        lr_scheduler: lr::CosineDecayLR {
            initial_lr: 0.001,
            final_lr: 0.001 * 0.3f32.powi(5),
            final_superbatch: superbatches,
        },
        save_rate: 5,
    };
    let settings = LocalSettings {
        threads: 4,
        test_set: None,
        output_directory: "checkpoints",
        batch_queue_size: 64,
    };
    let loader = SfBinpackLoader::new_concat_multiple(&files, SHUFFLE_BUFFER_MB, LOADER_THREADS, quiet);
    trainer.run(&schedule, &settings, &loader);
}
