use serde::{Deserialize, Serialize};

pub const VERSION: u32 = 1;
pub const SEED: u64 = 0xc47e_aa50_1234_2026;
pub const PAD: usize = 7;
pub const SENTINEL: u64 = 0x215a_bd93_64cf_78e2;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Layout {
    pub name: String,
    pub entry: String,
    pub rows: usize,
    pub launch_count: usize,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub input_offset: usize,
    pub output_offset: usize,
}

impl Layout {
    pub fn input_words(&self) -> usize {
        self.rows * self.inputs.len()
    }
    pub fn output_words(&self) -> usize {
        self.rows * self.outputs.len() + PAD
    }
}

pub struct Corpus {
    pub cases: Vec<Layout>,
    pub input: Vec<u64>,
    pub output_words: usize,
}

impl Corpus {
    fn add(
        &mut self,
        name: &str,
        entry: &str,
        launch_count: Option<usize>,
        inputs: &[&str],
        outputs: &[&str],
        data: Vec<u64>,
    ) {
        assert!(!data.is_empty() && data.len().is_multiple_of(inputs.len()));
        let rows = data.len() / inputs.len();
        let layout = Layout {
            name: name.into(),
            entry: format!("conformance.{entry}"),
            rows,
            launch_count: launch_count.unwrap_or(rows),
            inputs: inputs.iter().map(|name| (*name).into()).collect(),
            outputs: outputs.iter().map(|name| (*name).into()).collect(),
            input_offset: self.input.len(),
            output_offset: self.output_words,
        };
        self.output_words += layout.output_words();
        self.input.extend(data);
        self.cases.push(layout);
    }
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn f32_word(&mut self, exponent: u32) -> u32 {
        (self.next() as u32 & 0x807f_ffff) | (exponent << 23)
    }
}

fn fp(words: impl IntoIterator<Item = u32>) -> impl Iterator<Item = u64> {
    words.into_iter().map(u64::from)
}

fn pack(values: [u16; 4]) -> u64 {
    values
        .into_iter()
        .enumerate()
        .fold(0, |word, (i, bits)| word | (u64::from(bits) << (16 * i)))
}

const EDGE_F32: &[u32] = &[
    0, 0x80000000, 1, 0x80000001, 0x00007fff, 0x00008000, 0x00008001, 0x007fffff, 0x00800000,
    0x00800001, 0x3f000000, 0x3f800000, 0xbf800000, 0x3f807fff, 0x3f808000, 0x3f808001, 0x3f817fff,
    0x3f818000, 0x3f818001, 0x7f7f0000, 0x7f7f8000, 0x7f7fffff, 0x7f800000, 0xff800000, 0x7f800001,
    0xff810000, 0x7fc12345, 0xffc54321,
];

pub fn generate() -> Corpus {
    let mut corpus = Corpus {
        cases: Vec::new(),
        input: Vec::new(),
        output_words: 0,
    };
    let mut rng = SplitMix64(SEED);
    let mut scalar = Vec::new();
    let rounds = [
        0, 0x3effffff, 0x3f000000, 0x3f000001, 0x3fc00000, 0x40200000, 0x4f7fffff,
    ];
    for (i, &a) in EDGE_F32.iter().enumerate() {
        for (j, &b) in EDGE_F32.iter().enumerate() {
            scalar.extend(fp([a, b, a ^ 0x80000000, rounds[(i + j) % rounds.len()]]));
        }
    }
    // (1 + 2^-23) * (1 - 2^-23) - 1 distinguishes separate F32 operations from FMA.
    scalar.extend(fp([0x3f800001, 0x3f7ffffe, 0xbf800000, 0x3fc00000]));
    for i in 0..4096 {
        scalar.extend(fp([
            rng.f32_word(i % 256),
            rng.f32_word((i * 13 + 19) % 256),
            rng.f32_word((i * 5 + 91) % 256),
            rounds[i as usize % rounds.len()],
        ]));
    }
    corpus.add(
        "scalar",
        "scalar",
        None,
        &["a", "b", "c", "round_input"],
        &[
            "add",
            "sub",
            "mul",
            "div",
            "max",
            "neg",
            "mul_add",
            "select",
            "bf16_roundtrip",
            "lt",
            "le",
            "gt",
            "round_u32",
        ],
        scalar,
    );

    let mut integer = vec![
        0,
        1,
        0,
        1,
        u64::MAX,
        2,
        u32::MAX.into(),
        2,
        u64::MAX,
        u64::MAX,
        u32::MAX.into(),
        u32::MAX.into(),
    ];
    for small in [
        0x00ff_ffff,
        0x0100_0000,
        0x0100_0001,
        0x0100_0003,
        0xffff_ffff,
    ] {
        integer.extend([small, 3, small, 3]);
    }
    for _ in 0..4096 {
        integer.extend([
            rng.next(),
            rng.next().max(1),
            (rng.next() as u32).into(),
            (rng.next() as u32).max(1).into(),
        ]);
    }
    corpus.add(
        "integer",
        "integer",
        None,
        &["u64_a", "u64_b", "u32_a", "u32_b"],
        &[
            "u64_add",
            "u64_sub",
            "u64_mul",
            "u64_div",
            "u64_rem",
            "u32_add",
            "u32_sub",
            "u32_mul",
            "u32_div",
            "u32_rem",
            "ceil_div",
            "u32_as_f32",
            "shift_right",
            "u64_lt",
        ],
        integer,
    );

    let widening = (0..=u16::MAX)
        .step_by(4)
        .map(|a| pack([a, a + 1, a + 2, a + 3]))
        .collect();
    corpus.add(
        "bf16-widen",
        "bf16-widen",
        None,
        &["four_bf16_lanes"],
        &[
            "lane0_f32",
            "lane1_f32",
            "lane2_f32",
            "lane3_f32",
            "repacked_lane1_f32",
        ],
        widening,
    );
    let edge_bf16 = [
        0, 0x8000, 1, 0x8001, 0x007f, 0x0080, 0x3f00, 0x3f80, 0xbf80, 0x7f7f, 0xff7f, 0x7f80,
        0xff80, 0x7f81, 0x7fc1, 0xffc1,
    ];
    let mut bf16 = Vec::new();
    for &a in &edge_bf16 {
        for &b in &edge_bf16 {
            bf16.push(pack([a, a ^ 0x8000, b, b ^ 0x8000]));
        }
    }
    for _ in 0..4096 {
        bf16.push(rng.next());
    }
    corpus.add(
        "bf16",
        "bf16",
        None,
        &["four_bf16_lanes"],
        &["packed_add_sub_mul_div", "pair_dot_f32", "lt", "neg_f32"],
        bf16,
    );

    let angles = [
        0, 1, 0x3f490fdb, 0x3fc90fda, 0x3fc90fdb, 0x3fc90fdc, 0x40490fdb, 0x40c90fdb, 0x447a0000,
        0x47c35000,
    ];
    let positive = [
        0x00800000, 0x3f7fffff, 0x3f800000, 0x3f800001, 0x40000000, 0x7f7fffff,
    ];
    let roots = [
        0, 0x80000000, 1, 0x007fffff, 0x00800000, 0x3f800000, 0x40000000, 0x7f7fffff,
    ];
    let exponent_inputs = [
        0x42b17217, 0x42b17218, 0x42b17219, 0xc2cff1b4, 0xc2cff1b5, 0xc2cff1b6, 0xc2aeac50,
        0x38ffffff, 0x39000000, 0xb9000000,
    ];
    let mut math = Vec::new();
    for (i, &x) in EDGE_F32.iter().chain(&exponent_inputs).enumerate() {
        math.extend(fp([
            x,
            angles[i % angles.len()],
            positive[i % positive.len()],
            roots[i % roots.len()],
        ]));
    }
    for i in 0..4096 {
        let x = rng.f32_word(i as u32 % 256);
        let angle = rng.f32_word(127 + (i as u32 % 16)) & 0x7fff_ffff;
        let normal = rng.f32_word(1 + i as u32 % 254) & 0x7fff_ffff;
        let root = rng.f32_word(i as u32 % 255) & 0x7fff_ffff;
        math.extend(fp([x, angle, normal, root]));
    }
    corpus.add(
        "math",
        "math",
        None,
        &["x", "angle", "positive_normal", "nonnegative"],
        &[
            "exp",
            "sigmoid",
            "silu",
            "softplus",
            "log_positive",
            "sqrt",
            "rope_sin",
            "rope_cos",
        ],
        math,
    );

    let trace: Vec<String> = ["add", "max"]
        .into_iter()
        .flat_map(|op| (0..=8).map(move |stage| format!("{op}_stage_{stage}")))
        .collect();
    for width in [32, 64, 256] {
        let mut data = vec![u64::from(1f32.to_bits()); width];
        for i in 0..width {
            data.push([0x4b800000, 0x3f800000, 0xcb800000, 0x80000000][i % 4]);
        }
        for i in 0..width {
            data.push(if i % 4 == 0 {
                0x80000000
            } else {
                u64::from(rng.f32_word(100 + (i as u32 % 40)))
            });
        }
        corpus.add(
            &format!("reduce-{width}"),
            "reduce",
            Some(width),
            &["value"],
            &trace.iter().map(String::as_str).collect::<Vec<_>>(),
            data,
        );
    }
    let mut selections = vec![
        0x80000000, 0, 0, 0x80000000, 0x40000000, 0x40000000, 0, 0x40000000,
    ];
    for _ in 0..257 {
        selections.extend((0..4).map(|_| u64::from(rng.f32_word(127))));
    }
    corpus.add(
        "select",
        "select",
        None,
        &["score0", "score1", "score2", "score3"],
        &["argmax", "second", "max_score", "second_score"],
        selections,
    );

    corpus.add(
        "memory",
        "memory",
        None,
        &["word"],
        &["copied_word"],
        (0..259)
            .map(|i| (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
            .collect(),
    );

    let mut step = Vec::new();
    for _ in 0..67 * 4 {
        let angle = 0x3e00 | (rng.next() as u16 & 0xff);
        let lane = |rng: &mut SplitMix64| 0x3e00 | (rng.next() as u16 & 0x81ff);
        step.push(pack([
            angle,
            lane(&mut rng),
            lane(&mut rng),
            lane(&mut rng),
        ]));
    }
    let step_inputs: Vec<String> = (0..4).map(|i| format!("token{i}_packed_pairs")).collect();
    let step_outputs: Vec<String> = (0..4)
        .flat_map(|i| {
            [
                "dot",
                "variance",
                "norm",
                "sin",
                "score",
                "softmax_max",
                "softmax_denominator",
                "softmax_value_sum",
                "attention",
                "state",
                "state_bf16_f32",
            ]
            .map(move |name| format!("token{i}_{name}"))
        })
        .collect();
    corpus.add(
        "model-step",
        "model-step",
        None,
        &step_inputs.iter().map(String::as_str).collect::<Vec<_>>(),
        &step_outputs.iter().map(String::as_str).collect::<Vec<_>>(),
        step,
    );
    corpus
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn corpus_is_stable_and_covers_all_bf16_encodings() {
        let a = generate();
        let b = generate();
        assert_eq!(a.input, b.input);
        assert_eq!(a.cases, b.cases);
        let wide = a.cases.iter().find(|c| c.name == "bf16-widen").unwrap();
        assert_eq!(wide.rows * 4, 65536);
        let words = &a.input[wide.input_offset..wide.input_offset + wide.input_words()];
        for (i, bytes) in words
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect::<Vec<_>>()
            .chunks_exact(2)
            .enumerate()
        {
            assert_eq!(u16::from_le_bytes(bytes.try_into().unwrap()), i as u16);
        }
    }
}
