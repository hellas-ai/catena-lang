use std::{fs, path::Path};

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::corpus::{Corpus, Layout, SEED, VERSION};

pub fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

pub fn encode(words: &[u64]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn words(bytes: &[u8], len: usize) -> Result<Vec<u64>> {
    ensure!(
        bytes.len() == len * 8,
        "expected {} bytes, found {}",
        len * 8,
        bytes.len()
    );
    Ok(bytes
        .chunks_exact(8)
        .map(|w| u64::from_le_bytes(w.try_into().unwrap()))
        .collect())
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Provenance {
    pub backend: String,
    pub compiler: String,
    pub compiler_version: String,
    pub build_flags: Vec<String>,
    pub device_report: String,
    pub catena_revision: Option<String>,
    pub module_sha256: String,
}

#[derive(Serialize, Deserialize)]
pub struct Manifest {
    pub format: u32,
    pub seed: u64,
    pub source_sha256: String,
    pub inputs_sha256: String,
    pub outputs_sha256: String,
    pub cases: Vec<Layout>,
    pub reference: Provenance,
}

#[derive(Debug)]
pub struct Reference {
    pub input: Vec<u64>,
    pub output: Vec<u64>,
}

pub fn write(
    path: &Path,
    corpus: &Corpus,
    output: &[u64],
    source: String,
    reference: Provenance,
) -> Result<()> {
    ensure!(
        !path.try_exists()?,
        "reference already exists at {}",
        path.display()
    );
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let stage = tempfile::Builder::new()
        .prefix(".conformance-")
        .tempdir_in(parent)?;
    let input = encode(&corpus.input);
    let output = encode(output);
    let manifest = Manifest {
        format: VERSION,
        seed: SEED,
        source_sha256: source,
        inputs_sha256: digest(&input),
        outputs_sha256: digest(&output),
        cases: corpus.cases.clone(),
        reference,
    };
    fs::write(stage.path().join("inputs.bin"), input)?;
    fs::write(stage.path().join("outputs.bin"), output)?;
    let mut json = serde_json::to_string_pretty(&manifest)?;
    json.push('\n');
    fs::write(stage.path().join("manifest.json"), json)?;
    ensure!(
        !path.try_exists()?,
        "reference already exists at {}",
        path.display()
    );
    fs::rename(stage.path(), path).with_context(|| format!("publishing {}", path.display()))?;
    Ok(())
}

pub fn read(path: &Path, corpus: &Corpus, source: &str) -> Result<Reference> {
    let get = |name| {
        fs::read(path.join(name)).with_context(|| format!("reading {}", path.join(name).display()))
    };
    let manifest: Manifest = serde_json::from_slice(&get("manifest.json")?)?;
    ensure!(
        manifest.format == VERSION && manifest.seed == SEED,
        "reference corpus version or seed changed"
    );
    ensure!(
        manifest.reference.backend == "hip",
        "expected a HIP reference"
    );
    ensure!(
        manifest.source_sha256 == source,
        "reference fixture or standard library changed"
    );
    ensure!(
        manifest.cases == corpus.cases,
        "reference case layout changed"
    );
    let bytes = get("inputs.bin")?;
    ensure!(
        digest(&bytes) == manifest.inputs_sha256,
        "reference input checksum mismatch"
    );
    let input = words(&bytes, corpus.input.len())?;
    ensure!(
        input == corpus.input,
        "reference inputs differ from the versioned corpus"
    );
    let bytes = get("outputs.bin")?;
    ensure!(
        digest(&bytes) == manifest.outputs_sha256,
        "reference output checksum mismatch"
    );
    let output = words(&bytes, corpus.output_words)?;
    Ok(Reference { input, output })
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Difference {
    pub row: usize,
    pub column: String,
    pub operands: Vec<String>,
    pub expected: String,
    pub actual: String,
}

pub fn first_difference(
    case: &Layout,
    actual: &[u64],
    expected: &[u64],
    input: &[u64],
) -> Option<Difference> {
    assert_eq!(actual.len(), expected.len());
    actual
        .iter()
        .zip(expected)
        .enumerate()
        .find(|(_, (a, b))| a != b)
        .map(|(i, (a, b))| {
            let row = i / case.outputs.len();
            let column = if row >= case.rows {
                format!("padding[{}]", i - case.rows * case.outputs.len())
            } else {
                case.outputs[i % case.outputs.len()].clone()
            };
            let operands = if row >= case.rows {
                Vec::new()
            } else {
                let at = row * case.inputs.len();
                input[at..at + case.inputs.len()]
                    .iter()
                    .zip(&case.inputs)
                    .map(|(value, name)| format!("{name}=0x{value:016x}"))
                    .collect()
            };
            Difference {
                row,
                column,
                operands,
                expected: format!("0x{b:016x}"),
                actual: format!("0x{a:016x}"),
            }
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::corpus;

    fn provenance() -> Provenance {
        Provenance {
            backend: "hip".into(),
            compiler: "test".into(),
            compiler_version: String::new(),
            build_flags: vec![],
            device_report: String::new(),
            catena_revision: None,
            module_sha256: "test".into(),
        }
    }

    #[test]
    fn package_roundtrip_rejects_stale_and_corrupted_data() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let path = tmp.path().join("reference");
        let mut corpus = corpus::generate();
        let output = vec![0; corpus.output_words];
        write(&path, &corpus, &output, "test-source".into(), provenance())?;
        let result = read(&path, &corpus, "test-source")?;
        assert_eq!(result.input, corpus.input);
        assert_eq!(result.output, output);
        assert!(
            read(&path, &corpus, "changed-source")
                .unwrap_err()
                .to_string()
                .contains("library changed")
        );
        corpus.cases[0].outputs.swap(0, 1);
        assert!(
            read(&path, &corpus, "test-source")
                .unwrap_err()
                .to_string()
                .contains("layout changed")
        );
        corpus.cases[0].outputs.swap(0, 1);
        let mut corrupt = fs::read(path.join("outputs.bin"))?;
        corrupt[0] ^= 1;
        fs::write(path.join("outputs.bin"), corrupt)?;
        assert!(
            read(&path, &corpus, "test-source")
                .unwrap_err()
                .to_string()
                .contains("checksum mismatch")
        );
        assert!(write(&path, &corpus, &output, "test-source".into(), provenance()).is_err());
        Ok(())
    }

    #[test]
    fn comparisons_distinguish_zero_sign_and_nan_payload() {
        let corpus = corpus::generate();
        let case = &corpus.cases[0];
        let input = &corpus.input[..case.input_words()];
        for (got, expected) in [(0, 0x80000000), (0x7fc00000, 0x7fc00001)] {
            let diff = first_difference(case, &[got], &[expected], input).unwrap();
            assert_eq!(diff.column, "add");
            assert_eq!(diff.row, 0);
        }
    }
}
