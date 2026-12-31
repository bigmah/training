//! Rents a GPU on vast.ai and trains on it. Needs VAST_API_KEY; rented machines cost money until `down`.

use super::weights;
use serde_json::{Value, json};
use std::{
    error::Error,
    process::Command,
    thread::sleep,
    time::{Duration, Instant},
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

const API: &str = "https://console.vast.ai/api";
const GPU: &str = "RTX 5090";
const DISK_GB: u32 = 40;
const LABEL: &str = "makemore";
/// The full CUDA toolkit: Burn needs `nvcc` to build and the headers to compile kernels.
const IMAGE: &str = "nvidia/cuda:12.8.1-devel-ubuntu24.04";
const CUDA: f64 = 12.8;
const PROJECT: &str = "/root/training";
const BOOT_TIMEOUT: Duration = Duration::from_secs(15 * 60);
/// The public half of a key that plain `ssh` offers, relative to the home directory.
const SSH_KEY: &str = ".ssh/id_rsa.pub";

const SETUP: &str = "set -e
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq rsync curl build-essential pkg-config >/dev/null
curl -sSf https://sh.rustup.rs | sh -s -- -y -q --profile minimal
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader";

/// Sends a request to the API and returns its JSON reply.
fn call(method: &str, path: &str, body: Option<Value>) -> Result<Value> {
    let key = std::env::var("VAST_API_KEY").map_err(|_| "VAST_API_KEY is not set")?;
    let request = ureq::request(method, &format!("{API}/{path}"))
        .timeout(Duration::from_secs(60))
        .set("Authorization", &format!("Bearer {key}"));
    let response = match body {
        Some(body) => request.send_json(body),
        None => request.call(),
    };
    let reply: Value = match response {
        Ok(response) => response.into_json()?,
        Err(ureq::Error::Status(code, response)) => {
            let reason = response.into_string().unwrap_or_default();
            return Err(format!("vast.ai {method} {path}: {code} {reason}").into());
        }
        Err(e) => return Err(format!("vast.ai {method} {path}: {e}").into()),
    };
    if reply["success"] == false {
        return Err(format!("vast.ai {method} {path}: {reply}").into());
    }
    Ok(reply)
}

/// Finds single-GPU machines at or below `max_price` dollars an hour, cheapest first.
fn search(max_price: f64) -> Result<Vec<Value>> {
    let query = json!({
        "type": "ondemand",
        "gpu_name": {"eq": GPU},
        "num_gpus": {"eq": 1},
        "rentable": {"eq": true},
        "verified": {"eq": true},
        "dph_total": {"lte": max_price},
        "cuda_max_good": {"gte": CUDA},
        "reliability2": {"gte": 0.98},
        "direct_port_count": {"gte": 1},
        "cpu_cores_effective": {"gte": 8}, // the crate is built on the machine
        "inet_down": {"gte": 500}, // the image is about 5 GB
        "disk_space": {"gte": DISK_GB},
        "allocated_storage": DISK_GB, // counts the disk in dph_total
        "order": [["dph_total", "asc"]],
        "limit": 10,
    });
    let mut reply = call("POST", "v0/bundles/", Some(query))?;
    match reply["offers"].take() {
        Value::Array(offers) => Ok(offers),
        _ => Err(format!("vast.ai sent no offers: {reply}").into()),
    }
}

fn describe(machine: &Value) -> String {
    format!(
        "{:>9}  ${:.3}/hr  {}  {:.0} cores  {:.0} Mbps  {}",
        machine["id"],
        machine["dph_total"].as_f64().unwrap_or(f64::NAN),
        machine["gpu_name"].as_str().unwrap_or("?"),
        machine["cpu_cores_effective"].as_f64().unwrap_or(0.0),
        machine["inet_down"].as_f64().unwrap_or(0.0),
        machine["geolocation"].as_str().unwrap_or("?"),
    )
}

pub(crate) fn offers(max_price: f64) -> Result<()> {
    for offer in search(max_price)? {
        println!("{}", describe(&offer));
    }
    Ok(())
}

/// Lists every machine being rented on the account.
pub(crate) fn list() -> Result<()> {
    let reply = call("GET", "v1/instances/", None)?;
    let machines = reply["instances"].as_array().ok_or("no instance list")?;
    for machine in machines {
        let status = machine["actual_status"].as_str().unwrap_or("starting");
        println!("{}  {status}", describe(machine));
    }
    println!("{} rented", machines.len());
    Ok(())
}

/// Rents the cheapest matching machine and gets it ready to train, or gives it back.
pub(crate) fn up(max_price: f64) -> Result<()> {
    let key = std::env::home_dir()
        .ok_or("no home directory")?
        .join(SSH_KEY);
    let key = std::fs::read_to_string(&key)
        .map_err(|e| format!("could not read {}: {e}", key.display()))?;
    let offers = search(max_price)?;
    let offer = offers
        .first()
        .ok_or_else(|| format!("no {GPU} at ${max_price}/hr or less"))?;
    println!("Renting {}", describe(offer));

    let order = json!({
        "image": IMAGE,
        "disk": DISK_GB,
        "runtype": "ssh_direct",
        "label": LABEL,
        "target_state": "running",
        "cancel_unavail": true,
    });
    let reply = call("PUT", &format!("v0/asks/{}/", offer["id"]), Some(order))?;
    let id = reply["new_contract"]
        .as_u64()
        .ok_or_else(|| format!("no instance id, check `vast list`: {reply}"))?;
    println!("Instance {id} is billing until `vast down {id}`");

    if let Err(e) = prepare(id, key.trim()) {
        eprintln!("Instance {id} failed to start, giving it back");
        down(id).map_err(|down| format!("{e}; and {id} IS STILL BILLING: {down}"))?;
        return Err(e);
    }
    println!("Ready: vast train {id} <model> <dataset> [tokenizer]");
    Ok(())
}

fn prepare(id: u64, key: &str) -> Result<()> {
    call(
        "POST",
        &format!("v0/instances/{id}/ssh/"),
        Some(json!({ "ssh_key": key })),
    )?;
    let start = Instant::now();
    let mut last = String::new();
    loop {
        let machine = instance(id)?;
        let status = machine["actual_status"].as_str().unwrap_or("starting");
        if status != last {
            println!("{:>4}s  {status}", start.elapsed().as_secs());
            last = status.to_string();
        }
        if matches!(status, "exited" | "unknown" | "offline") {
            return Err(format!("instance is {status}: {}", machine["status_msg"]).into());
        }
        if status == "running"
            && let Some((host, port)) = endpoint(&machine)
            && ssh(&host, port, "true").is_ok()
        {
            println!(
                "{:>4}s  ssh is up, installing Rust",
                start.elapsed().as_secs()
            );
            return ssh(&host, port, SETUP);
        }
        if start.elapsed() > BOOT_TIMEOUT {
            return Err("timed out waiting for ssh".into());
        }
        sleep(Duration::from_secs(10));
    }
}

/// Copies this project to the machine, trains there, and pulls the weights back.
pub(crate) fn train(id: u64, model: &str, dataset: &str, tokenizer: &str) -> Result<()> {
    let (host, port) = endpoint(&instance(id)?).ok_or("the instance has no ssh port yet")?;
    let remote = format!("root@{host}:{PROJECT}");
    run(Command::new("rsync").args([
        "-az",
        "--exclude=/target",
        "--exclude=/weights",
        "--exclude=.git",
        "--exclude=.DS_Store",
        "-e",
        &format!("ssh -p {port}"),
        "./",
        &format!("{remote}/"),
    ]))?;
    // Commands over ssh don't get the image's PATH.
    ssh(
        &host,
        port,
        &format!(
            "export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
            cd {PROJECT} && cargo run --release -- {model} {dataset} {tokenizer}"
        ),
    )?;
    weights::pull(&remote, port)?;
    println!("Instance {id} is still billing: vast down {id}");
    Ok(())
}

/// Destroys the machine and everything on it, which ends the billing.
pub(crate) fn down(id: u64) -> Result<()> {
    call("DELETE", &format!("v0/instances/{id}/"), Some(json!({})))?;
    println!("Instance {id} destroyed");
    Ok(())
}

fn instance(id: u64) -> Result<Value> {
    Ok(call("GET", &format!("v0/instances/{id}/"), None)?["instances"].take())
}

/// The public address of the machine's ssh server, once it has one.
fn endpoint(machine: &Value) -> Option<(String, u16)> {
    let host = machine["public_ipaddr"].as_str()?.trim();
    let port = machine["ports"]["22/tcp"][0]["HostPort"].as_str()?;
    Some((host.to_string(), port.parse().ok()?))
}

fn ssh(host: &str, port: u16, script: &str) -> Result<()> {
    run(Command::new("ssh")
        .args(["-p", &port.to_string()])
        .args(["-o", "StrictHostKeyChecking=accept-new"]) // each machine is new
        .args(["-o", "BatchMode=yes"])
        .args(["-o", "ConnectTimeout=10"])
        .args(["-o", "ServerAliveInterval=30"])
        .args([&format!("root@{host}"), script]))
}

fn run(command: &mut Command) -> Result<()> {
    let program = command.get_program().to_string_lossy().into_owned();
    let status = command
        .status()
        .map_err(|e| format!("could not run {program}: {e}"))?;
    if !status.success() {
        return Err(format!("{program} failed: {status}").into());
    }
    Ok(())
}

#[test]
fn endpoint_needs_a_mapped_ssh_port() {
    let mut machine = json!({"public_ipaddr": "1.2.3.4 ", "ports": {}});
    assert_eq!(endpoint(&machine), None);
    machine["ports"] = json!({"22/tcp": [{"HostIp": "0.0.0.0", "HostPort": "40022"}]});
    assert_eq!(endpoint(&machine), Some(("1.2.3.4".to_string(), 40022)));
}
