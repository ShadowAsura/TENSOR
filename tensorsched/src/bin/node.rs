//! `tensor-node`: run one TENSOR node as an HTTP service.
//!
//!     tensor-node --cluster deploy/cluster.json --design centralized --node coordinator --port 8100
//!
//! The config's `"addresses"` maps node ids to base URLs. With static
//! membership it must list every member a node counts (with cells, its own
//! cell) and its links. With dynamic membership a node needs only its own
//! address (which membership advertises) and those of its introducers,
//! entry points and initial links; it learns the rest from membership.
//! `--design` overrides the config's `"design"`, so one file can hold every
//! design's section.
//!
//! A node leaves gracefully on `POST /leave`, or when the process is asked
//! to stop (SIGTERM, as from `docker compose stop`): it handles `Leave`,
//! keeps running for `--leave-grace` seconds so others hear about it and its
//! jobs are handed off, then exits.

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;

use clap::Parser;
use serde_json::Value;

use tensor::clusters::config::{load_node, with_membership};
use tensor::runtime::http::{router, Options, Runtime};

#[derive(Parser, Debug)]
#[command(name = "tensor-node", about = "Run one TENSOR node over HTTP.")]
struct Args {
    /// cluster config JSON file
    #[arg(long, required_unless_present = "healthcheck")]
    cluster: Option<PathBuf>,
    /// this process's node id
    #[arg(long, required_unless_present = "healthcheck")]
    node: Option<String>,
    /// override the config's design
    #[arg(long)]
    design: Option<String>,
    /// override the design's membership (swim and registry are dynamic)
    #[arg(long, value_parser = ["static", "swim", "registry"])]
    membership: Option<String>,
    #[arg(long, default_value = "0.0.0.0")]
    host: String,
    #[arg(long, default_value_t = 8000)]
    port: u16,
    /// multiply job runtimes by this (for example 0.1 for faster demos)
    #[arg(long, default_value_t = 1.0)]
    execution_scale: f64,
    /// seconds a leaving node keeps running so its departure spreads
    #[arg(long, default_value_t = 2.0)]
    leave_grace: f64,
    /// accept PUT /faults, which makes this node drop messages (chaos testing)
    #[arg(long)]
    allow_fault_injection: bool,
    /// shared bearer token for the HTTP API (prefer TENSOR_AUTH_TOKEN instead)
    #[arg(long)]
    auth_token: Option<String>,
    /// explicitly run without API authentication (local testing only)
    #[arg(long)]
    allow_insecure_no_auth: bool,
    /// GET /health on 127.0.0.1:PORT and exit 0 if the node is up (for container health checks)
    #[arg(long)]
    healthcheck: bool,
}

async fn healthcheck(port: u16) -> bool {
    let Ok(client) = reqwest::Client::builder().timeout(Duration::from_secs(3)).build() else { return false };
    match client.get(format!("http://127.0.0.1:{port}/health")).send().await {
        Ok(response) => response.status().is_success(),
        Err(_) => false,
    }
}

async fn stop_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
        let (Ok(mut term), Ok(mut int)) = (signal(SignalKind::terminate()), signal(SignalKind::interrupt())) else {
            return std::future::pending().await;
        };
        tokio::select! { _ = term.recv() => {}, _ = int.recv() => {} }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}

async fn run(args: Args) -> Result<(), String> {
    let (Some(cluster), Some(node)) = (args.cluster, args.node) else { return Err("--cluster and --node are required".into()) };
    let text = std::fs::read_to_string(&cluster).map_err(|e| format!("{}: {e}", cluster.display()))?;
    let mut config: Value = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", cluster.display()))?;
    if let Some(design) = &args.design {
        config["design"] = Value::String(design.clone());
    }
    if let Some(kind) = &args.membership {
        config = with_membership(&config, kind)?;
    }
    let auth_token = args
        .auth_token
        .or_else(|| std::env::var("TENSOR_AUTH_TOKEN").ok())
        .filter(|token| !token.is_empty());
    if auth_token.is_none() && !args.allow_insecure_no_auth {
        return Err("set TENSOR_AUTH_TOKEN (recommended) or pass --auth-token; use --allow-insecure-no-auth only for local testing".into());
    }
    if auth_token.is_some() && args.allow_insecure_no_auth {
        return Err("--allow-insecure-no-auth conflicts with an auth token".into());
    }
    // Environment only, so that it never shows up in process arguments.
    let admin_token = std::env::var("TENSOR_ADMIN_TOKEN").ok().filter(|token| !token.is_empty());
    if admin_token.is_some() && args.allow_insecure_no_auth {
        return Err("--allow-insecure-no-auth conflicts with an admin token".into());
    }
    let options = Options {
        admin_token,
        execution_scale: args.execution_scale,
        fault_injection: args.allow_fault_injection,
        leave_grace: args.leave_grace,
        auth_token: if args.allow_insecure_no_auth { None } else { auth_token },
        ..Options::default()
    };
    let name = node.clone();
    let runtime = Runtime::start(move || load_node(&config, &node).map(|l| (l.node, l.addresses)), options).await?;
    let listener = tokio::net::TcpListener::bind((args.host.as_str(), args.port))
        .await
        .map_err(|e| format!("cannot listen on {}:{}: {e}", args.host, args.port))?;
    eprintln!("tensor-node {name} listening on {}:{}", args.host, args.port);
    let served = axum::serve(listener, router(runtime.clone())).with_graceful_shutdown(stop_signal()).await;
    // Asked to stop: leave gracefully first. Incoming messages are no longer
    // accepted by then, but outgoing ones still go out.
    runtime.leave().await;
    runtime.close();
    served.map_err(|e| e.to_string())
}

#[tokio::main]
async fn main() -> ExitCode {
    let args = Args::parse();
    if args.healthcheck {
        return if healthcheck(args.port).await { ExitCode::SUCCESS } else { ExitCode::FAILURE };
    }
    match run(args).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("tensor-node: {e}");
            ExitCode::from(2)
        }
    }
}
