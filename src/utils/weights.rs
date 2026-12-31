//! Saves and loads trained weights, and copies them to and from a remote machine.

use burn::{
    prelude::*,
    store::{ModuleSnapshot, SafetensorsStore},
};
use std::{
    error::Error,
    path::{Path, PathBuf},
    process::Command,
};

const DIR: &str = "weights";

/// Where the weights of a model trained on a dataset are kept.
pub(crate) fn path(model: &str, dataset: &str, tokenizer: &str) -> PathBuf {
    let name = match tokenizer {
        "chars" => format!("{model}-{dataset}"),
        _ => format!("{model}-{dataset}-{tokenizer}"),
    };
    Path::new(DIR).join(format!("{name}.safetensors"))
}

/// Where a tokenizer trained on a dataset is kept, beside the weights that need it.
pub(crate) fn tokenizer_path(dataset: &str, tokenizer: &str) -> PathBuf {
    Path::new(DIR).join(format!("{dataset}-{tokenizer}.json"))
}

/// Writes the weights, replacing any already at `path`.
pub(crate) fn save<B: Backend>(
    model: &impl ModuleSnapshot<B>,
    path: &Path,
) -> Result<(), Box<dyn Error>> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    model.save_into(&mut SafetensorsStore::from_file(path).overwrite(true))?;
    Ok(())
}

/// Fills a freshly built model of the same shape with saved weights.
pub(crate) fn load<B: Backend>(
    model: &mut impl ModuleSnapshot<B>,
    path: &Path,
) -> Result<(), Box<dyn Error>> {
    model
        .load_from(&mut SafetensorsStore::from_file(path))
        .map_err(|e| format!("could not load {}: {e}", path.display()))?;
    Ok(())
}

/// Copies all local weights to `remote`, a project directory like root@1.2.3.4:/workspace/training.
pub(crate) fn push(remote: &str, port: u16) -> Result<(), Box<dyn Error>> {
    rsync(&format!("{DIR}/"), &remote_dir(remote), port)
}

/// Copies all of the remote project's weights here.
pub(crate) fn pull(remote: &str, port: u16) -> Result<(), Box<dyn Error>> {
    std::fs::create_dir_all(DIR)?;
    rsync(&remote_dir(remote), &format!("{DIR}/"), port)
}

fn remote_dir(remote: &str) -> String {
    format!("{}/{DIR}/", remote.trim_end_matches('/'))
}

fn rsync(from: &str, to: &str, port: u16) -> Result<(), Box<dyn Error>> {
    let status = Command::new("rsync")
        .args(["-avz", "-e", &format!("ssh -p {port}"), "--", from, to])
        .status()
        .map_err(|e| format!("could not run rsync: {e}"))?;
    if !status.success() {
        return Err(format!("rsync failed: {status}").into());
    }
    Ok(())
}
