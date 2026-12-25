//! `noetl instance`: give this NoETL an identity, register it with a control plane,
//! discover peers, hand work to them, and take work from them (noetl/ai-meta#544 item 9).
//!
//! Everything here is **outbound**. Registration is a signed call on a timer; taking work is
//! a long-poll this process opens; results go back on another outbound call. So an instance
//! behind NAT or a firewall that only allows egress (a laptop, an edge box) takes part fully.
//!
//! The server side is noetl/server `src/instances/` (`NOETL_INSTANCE_REGISTRY=true`).
//!
//! # A task runs once
//!
//! A claim leases a task to this instance for a time the control plane sets. `serve` keeps
//! every claim it holds ([`Claims`]): the task that runs, the ones waiting behind it, and a
//! finished one whose result the control plane has not taken yet. It renews their leases
//! ([`renew_forever`]), so a run longer than the lease is not handed out again; it posts a
//! result until the control plane takes it ([`deliver`]), so a result is not lost while the
//! control plane is down; and a task handed over again under a new claim is never run a
//! second time in this process: the held task answers to the new claim, or the kept outcome
//! of the finished one is sent again ([`take_in`]).
//!
//! A task the control plane has ended while it waited behind another one (expired at its
//! deadline, failed when the instance was revoked) is not run at all: before a task's first
//! step `serve` renews its lease once more, and a task whose claim is not renewed is not
//! started ([`may_start`]). A run that has started is not stopped.

// The mirror keeps the server's verify path so its tests can check what this side signs.
#[allow(dead_code)]
pub mod identity;

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use anyhow::{anyhow, bail, Context, Result};
use base64::Engine;
use clap::{Args, Subcommand};
use rand::RngCore;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use identity::InstanceKey;

/// Tool kinds the local runtime executes, advertised by default. Guarded by a test that
/// parses each one through the executor's `Tool` enum, so this list cannot claim a kind
/// the runtime would reject.
pub const LOCAL_TOOL_KINDS: [&str; 15] = [
    "shell",
    "http",
    "playbook",
    "duckdb",
    "postgres",
    "auth",
    "sink",
    "rhai",
    "provider",
    "agent",
    "mcp",
    "noop",
    "subscription",
    "wasm",
    "python",
];

#[derive(Subcommand, Debug)]
pub enum InstanceCommand {
    /// Create this instance's ML-DSA-87 key (once) and print its id
    Init {
        #[command(flatten)]
        key: KeyArg,
        /// Replace an existing key. The instance gets a NEW id.
        #[arg(long)]
        force: bool,
    },
    /// Print this instance's id
    Id {
        #[command(flatten)]
        key: KeyArg,
    },
    /// Register with a control plane and keep the registration alive
    Register {
        #[command(flatten)]
        conn: Conn,
        #[command(flatten)]
        caps: CapsArgs,
        /// Register once and exit instead of heartbeating
        #[arg(long)]
        once: bool,
    },
    /// List registered instances that match the filters
    Discover {
        #[command(flatten)]
        conn: Conn,
        #[command(flatten)]
        filter: FilterArgs,
    },
    /// Ask a peer to run a playbook; print the task, or its result with --wait
    Handoff {
        #[command(flatten)]
        conn: Conn,
        /// Target instance id. Without it, the freshest live match for the filters is used.
        #[arg(long)]
        to: Option<String>,
        #[command(flatten)]
        filter: FilterArgs,
        /// Playbook path the target runs (its own copy)
        #[arg(long)]
        playbook: String,
        /// Pin the content: the target refuses unless its copy has this SHA-256. Give a
        /// local file to hash, or the hex digest.
        #[arg(long, value_name = "FILE|HEX")]
        pin: Option<String>,
        /// Payload, a JSON object; becomes the target run's variables
        #[arg(long, default_value = "{}")]
        payload: String,
        /// Wait up to this many seconds for the result (polling, outbound)
        #[arg(long, default_value_t = 0)]
        wait: u64,
        /// Ask the server to POST the result here when done (origin must be allowed there)
        #[arg(long)]
        callback_url: Option<String>,
        /// Seconds the target has to finish, from the submit (the server's default is 15
        /// minutes and its limit 24 hours). A longer run needs it.
        #[arg(long, value_name = "SECS")]
        deadline_secs: Option<u64>,
    },
    /// Register, heartbeat, and run tasks other instances hand to this one
    Serve {
        #[command(flatten)]
        conn: Conn,
        #[command(flatten)]
        caps: CapsArgs,
        /// Directory the playbook paths resolve under (`<dir>/<path>.yaml`)
        #[arg(long, value_name = "DIR")]
        playbook_dir: PathBuf,
        /// Exit after handling this many tasks (0 = run until stopped)
        #[arg(long, default_value_t = 0)]
        max_tasks: u64,
        /// Also accept tasks pushed by the control plane: listen here (e.g. 0.0.0.0:7410).
        /// Needs --push-endpoint. The inbox is still polled, so nothing depends on the push.
        #[arg(long, value_name = "ADDR", requires = "push_endpoint")]
        push_listen: Option<String>,
        /// The URL the control plane should push to (what reaches --push-listen). Its origin
        /// must be in the control plane's NOETL_INSTANCE_PUSH_ORIGINS.
        #[arg(long, value_name = "URL", requires = "push_listen")]
        push_endpoint: Option<String>,
    },
    /// Become trusted by a control plane in enrollment mode, with a token an operator minted
    Enroll {
        #[command(flatten)]
        conn: Conn,
        /// The enrollment token (`nie-…`). Prefer --token-file to keep it out of shell history.
        #[arg(long, conflicts_with = "token_file")]
        token: Option<String>,
        /// A file holding the enrollment token
        #[arg(long, value_name = "FILE")]
        token_file: Option<PathBuf>,
    },
}

#[derive(Args, Debug, Clone)]
pub struct KeyArg {
    /// Key file (default: ~/.noetl/instance/key.json)
    #[arg(long = "key", value_name = "FILE")]
    pub path: Option<PathBuf>,
}

#[derive(Args, Debug, Clone)]
pub struct Conn {
    /// Control plane URL (a noetl-server with NOETL_INSTANCE_REGISTRY=true)
    #[arg(long)]
    pub server: String,
    /// Audience the control plane expects (its NOETL_INSTANCE_AUDIENCE)
    #[arg(long, default_value = "noetl")]
    pub audience: String,
    #[command(flatten)]
    pub key: KeyArg,
}

#[derive(Args, Debug, Clone)]
pub struct CapsArgs {
    /// How this instance runs NoETL: cli | daemon | distributed
    #[arg(long = "runtime-kind", default_value = "cli")]
    pub runtime_kind: String,
    #[arg(long)]
    pub name: Option<String>,
    #[arg(long)]
    pub site: Option<String>,
    /// key=value, repeatable
    #[arg(long = "label", value_name = "K=V")]
    pub labels: Vec<String>,
    /// Tool kinds to advertise (default: the local runtime's kinds)
    #[arg(long = "tool-kind", value_name = "KIND")]
    pub tool_kinds: Vec<String>,
    /// Worker pool, repeatable (a distributed instance)
    #[arg(long = "pool")]
    pub pools: Vec<String>,
    /// Playbook path or `*`-glob this instance runs for others, repeatable
    #[arg(long = "offer", value_name = "PATH|GLOB")]
    pub offer: Vec<String>,
    /// Take tasks from other instances (implied by `serve`)
    #[arg(long)]
    pub accept_tasks: bool,
    /// A peer instance id this one knows, repeatable
    #[arg(long = "peer", value_name = "ID")]
    pub peers: Vec<String>,
    /// How work reaches this instance: inbox (pull, the default) | push (also POSTed to
    /// --endpoint when the control plane allows it). `serve --push-endpoint` sets both.
    #[arg(long, value_name = "inbox|push")]
    pub reach: Option<String>,
    /// The URL a push goes to (a receiver this instance, or a sidecar, serves)
    #[arg(long, value_name = "URL")]
    pub endpoint: Option<String>,
}

#[derive(Args, Debug, Clone, Default)]
pub struct FilterArgs {
    #[arg(long = "with-tool-kind", value_name = "KIND")]
    pub tool_kind: Vec<String>,
    #[arg(long = "in-pool")]
    pub pool: Option<String>,
    #[arg(long = "at-site")]
    pub site: Option<String>,
    #[arg(long = "with-label", value_name = "K=V")]
    pub label: Vec<String>,
    /// Instances willing to run this playbook path
    #[arg(long = "runs")]
    pub runs: Option<String>,
    #[arg(long = "of-kind")]
    pub runtime_kind: Option<String>,
    #[arg(long)]
    pub include_stale: bool,
}

impl FilterArgs {
    fn query(&self) -> Value {
        let mut q = json!({});
        if !self.tool_kind.is_empty() {
            q["tool_kind"] = json!(self.tool_kind);
        }
        if !self.label.is_empty() {
            q["label"] = json!(self.label);
        }
        for (k, v) in [
            ("pool", &self.pool),
            ("site", &self.site),
            ("playbook", &self.runs),
            ("runtime_kind", &self.runtime_kind),
        ] {
            if let Some(v) = v {
                q[k] = json!(v);
            }
        }
        if self.include_stale {
            q["include_stale"] = json!(true);
        }
        q
    }
}

impl CapsArgs {
    pub fn body(&self) -> Result<Value> {
        if !matches!(self.runtime_kind.as_str(), "cli" | "daemon" | "distributed") {
            bail!("--runtime-kind must be cli, daemon or distributed");
        }
        let mut labels = BTreeMap::new();
        for kv in &self.labels {
            let (k, v) = kv.split_once('=').ok_or_else(|| anyhow!("--label `{kv}` is not K=V"))?;
            labels.insert(k.to_string(), v.to_string());
        }
        let tool_kinds: Vec<String> = if self.tool_kinds.is_empty() {
            LOCAL_TOOL_KINDS.iter().map(|s| s.to_string()).collect()
        } else {
            self.tool_kinds.clone()
        };
        let mut b = json!({
            "runtime_kind": self.runtime_kind,
            "version": format!("noetl-cli/{}", env!("CARGO_PKG_VERSION")),
            "labels": labels,
            "tool_kinds": tool_kinds,
            "pools": self.pools,
            "playbooks": self.offer,
            "accepts_tasks": self.accept_tasks,
            "known_peers": self.peers,
        });
        if let Some(r) = &self.reach {
            if !matches!(r.as_str(), "inbox" | "push") {
                bail!("--reach must be inbox or push");
            }
        }
        for (k, v) in [
            ("name", &self.name),
            ("site", &self.site),
            ("reach", &self.reach),
            ("endpoint", &self.endpoint),
        ] {
            if let Some(v) = v {
                b[k] = json!(v);
            }
        }
        Ok(b)
    }
}

pub fn default_key_path() -> Result<PathBuf> {
    let home = dirs::home_dir().ok_or_else(|| anyhow!("no home directory; pass --key"))?;
    Ok(home.join(".noetl").join("instance").join("key.json"))
}

fn key_path(k: &KeyArg) -> Result<PathBuf> {
    k.path.clone().map(Ok).unwrap_or_else(default_key_path)
}

const B64: base64::engine::GeneralPurpose = base64::engine::general_purpose::STANDARD;

/// Write a new key. The file holds the seed, so it is created 0600 in a 0700 directory and
/// never overwritten unless `force`.
pub fn init_key(path: &Path, force: bool) -> Result<InstanceKey> {
    if path.exists() && !force {
        bail!(
            "{} already exists; it IS this instance's identity. Use --force to replace it (new id).",
            path.display()
        );
    }
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700))?;
        }
    }
    let key = InstanceKey::generate();
    let doc = json!({"alg": identity::ALG, "instance_id": key.id(), "seed": B64.encode(key.seed())});
    let tmp = path.with_extension("tmp");
    {
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut f = opts.open(&tmp).with_context(|| format!("creating {}", tmp.display()))?;
        std::io::Write::write_all(&mut f, serde_json::to_string_pretty(&doc)?.as_bytes())?;
    }
    std::fs::rename(&tmp, path)?;
    Ok(key)
}

pub fn load_key(path: &Path) -> Result<InstanceKey> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("reading {} (run `noetl instance init` first)", path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(path)?.permissions().mode() & 0o777;
        if mode & 0o077 != 0 {
            bail!("{} is readable by others (mode {mode:o}); chmod 600 it", path.display());
        }
    }
    let doc: Value = serde_json::from_str(&text).context("key file is not JSON")?;
    if doc["alg"] != identity::ALG {
        bail!("key file alg is {}, expected {}", doc["alg"], identity::ALG);
    }
    let seed = B64
        .decode(doc["seed"].as_str().unwrap_or_default())
        .context("key file seed")?;
    let seed: [u8; 32] = seed.try_into().map_err(|_| anyhow!("key file seed is not 32 bytes"))?;
    let key = InstanceKey::from_seed(seed);
    if doc["instance_id"].as_str().is_some_and(|id| id != key.id()) {
        bail!("key file instance_id does not match its seed; the file was edited");
    }
    Ok(key)
}

fn nonce() -> String {
    let mut b = [0u8; 16];
    rand::rngs::OsRng.fill_bytes(&mut b);
    identity::to_hex(&b)
}

fn now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

/// The text an instance signs. Mirrors noetl/server `instances::gate::payload`.
pub fn payload(purpose: &str, instance_id: &str, audience: &str, ts_ms: i64, nonce: &str, body: Value) -> String {
    json!({
        "v": 1,
        "purpose": purpose,
        "instance_id": instance_id,
        "audience": audience,
        "ts_ms": ts_ms,
        "nonce": nonce,
        "body": body,
    })
    .to_string()
}

/// A signed-request client for one control plane.
pub struct Client {
    http: reqwest::Client,
    base: String,
    audience: String,
    key: InstanceKey,
}

impl Client {
    pub fn new(conn: &Conn) -> Result<Self> {
        let key = load_key(&key_path(&conn.key)?)?;
        Ok(Client::with_key(&conn.server, &conn.audience, key))
    }

    pub fn with_key(server: &str, audience: &str, key: InstanceKey) -> Self {
        Client {
            http: reqwest::Client::builder()
                .timeout(Duration::from_secs(60))
                .build()
                .expect("http client"),
            base: server.trim_end_matches('/').to_string(),
            audience: audience.to_string(),
            key,
        }
    }

    pub fn id(&self) -> &str {
        self.key.id()
    }

    /// POST a signed request; `Ok((status, body))` for any HTTP answer.
    pub async fn call(&self, route: &str, purpose: &str, body: Value) -> Result<(u16, Value)> {
        let env = self.key.sign(payload(
            purpose,
            self.key.id(),
            &self.audience,
            now_ms(),
            &nonce(),
            body,
        ));
        let r = self
            .http
            .post(format!("{}{route}", self.base))
            .json(&env)
            .send()
            .await
            .with_context(|| format!("POST {}{route}", self.base))?;
        let status = r.status().as_u16();
        Ok((status, r.json().await.unwrap_or(Value::Null)))
    }

    /// Like [`Client::call`], but a non-2xx answer is an error carrying the server's reason.
    pub async fn ok(&self, route: &str, purpose: &str, body: Value) -> Result<Value> {
        let (status, v) = self.call(route, purpose, body).await?;
        if !(200..300).contains(&status) {
            bail!(
                "{route}: HTTP {status}: {}",
                v["error"].as_str().unwrap_or(&v.to_string())
            );
        }
        Ok(v)
    }

    pub async fn register(&self, caps: &Value) -> Result<Value> {
        self.ok("/api/instances/register", "register", caps.clone()).await
    }
}

/// Resolve a task's playbook path to a file under `dir`, refusing anything that escapes it.
pub fn resolve_playbook(dir: &Path, path: &str) -> Result<PathBuf> {
    if path.is_empty() || path.contains("..") || path.starts_with('/') || path.contains('\\') {
        bail!("playbook path `{path}` is not a relative path under the playbook dir");
    }
    let root = dir
        .canonicalize()
        .with_context(|| format!("playbook dir {}", dir.display()))?;
    let candidates = if path.ends_with(".yaml") || path.ends_with(".yml") {
        vec![root.join(path)]
    } else {
        vec![root.join(format!("{path}.yaml")), root.join(format!("{path}.yml"))]
    };
    for c in candidates {
        if let Ok(real) = c.canonicalize() {
            if !real.starts_with(&root) {
                bail!("playbook `{path}` resolves outside the playbook dir");
            }
            return Ok(real);
        }
    }
    bail!("no playbook `{path}` under {}", root.display())
}

fn glob_match(pattern: &str, path: &str) -> bool {
    let parts: Vec<&str> = pattern.split('*').collect();
    if parts.len() == 1 {
        return pattern == path;
    }
    let (first, last) = (parts[0], parts[parts.len() - 1]);
    if !path.starts_with(first) || path.len() < first.len() + last.len() || !path.ends_with(last) {
        return false;
    }
    let mut rest = &path[first.len()..path.len() - last.len()];
    for mid in &parts[1..parts.len() - 1] {
        match rest.find(mid) {
            Some(i) => rest = &rest[i + mid.len()..],
            None => return false,
        }
    }
    true
}

/// Run one claimed task locally. `Ok(result)` → completed; `Err(reason)` → failed.
pub fn run_task(task: &Value, playbook_dir: &Path, offer: &[String]) -> std::result::Result<Value, String> {
    let path = task["playbook"]["path"].as_str().unwrap_or_default();
    // The server checked this against what we advertised; check again, because the scope is
    // ours to enforce.
    if !offer.iter().any(|g| glob_match(g, path)) {
        return Err(format!("this instance does not offer `{path}`"));
    }
    let file = resolve_playbook(playbook_dir, path).map_err(|e| e.to_string())?;
    if let Some(want) = task["playbook"]["sha256"].as_str() {
        let text = std::fs::read(&file).map_err(|e| e.to_string())?;
        let have = identity::to_hex(&Sha256::digest(&text));
        if !have.eq_ignore_ascii_case(want) {
            return Err(format!(
                "playbook `{path}` here is sha256 {have}, the submitter pinned {want}"
            ));
        }
    }
    let payload = &task["payload"];
    if !(payload.is_object() || payload.is_null()) {
        return Err("payload must be a JSON object".into());
    }
    let payload_text = if payload.is_null() {
        "{}".to_string()
    } else {
        payload.to_string()
    };
    let vars = crate::build_variables(Some(&payload_text), &[]).map_err(|e| e.to_string())?;
    let runner = crate::PlaybookRunner::new(file).with_variables(vars).with_quiet(true);
    let outcome = runner.run().map_err(|e| format!("{e:#}"))?;
    let final_result = outcome
        .final_result
        .as_deref()
        .map(|s| serde_json::from_str::<Value>(s).unwrap_or_else(|_| json!(s)));
    let view = json!({
        "status": outcome.status,
        "final_result": final_result,
        "executed_steps": outcome.executed_steps,
        "duration_seconds": outcome.duration_seconds,
    });
    if outcome.status == "ok" {
        Ok(view)
    } else {
        Err(outcome
            .error
            .unwrap_or_else(|| format!("playbook ended with status {}", outcome.status)))
    }
}

/// Constant-time equality for the push bearer.
fn same(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

/// The push receiver: checks the bearer the control plane issued at registration and
/// forwards each pushed task to the run loop. Answers 202 at once; results go back signed.
async fn push_receiver(listener: tokio::net::TcpListener, token: String, tx: tokio::sync::mpsc::Sender<Value>) {
    use axum::http::{HeaderMap, StatusCode};
    let expected = format!("Bearer {token}");
    let app = axum::Router::new().fallback(axum::routing::post(
        move |headers: HeaderMap, body: axum::body::Bytes| {
            let (expected, tx) = (expected.clone(), tx.clone());
            async move {
                let auth = headers
                    .get("authorization")
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or_default();
                if !same(auth.as_bytes(), expected.as_bytes()) {
                    return StatusCode::UNAUTHORIZED;
                }
                let Ok(v) = serde_json::from_slice::<Value>(&body) else {
                    return StatusCode::BAD_REQUEST;
                };
                for t in v["tasks"].as_array().cloned().unwrap_or_default() {
                    if tx.send(t).await.is_err() {
                        return StatusCode::SERVICE_UNAVAILABLE;
                    }
                }
                StatusCode::ACCEPTED
            }
        },
    ));
    if let Err(e) = axum::serve(listener, app).await {
        eprintln!("push receiver stopped: {e}");
    }
}

/// How often a claim's lease is renewed when the control plane named no lease.
const RENEW_DEFAULT: Duration = Duration::from_secs(60);
/// A lease is never renewed more often than this; a failed renewal is tried again after it.
const RENEW_FLOOR: Duration = Duration::from_secs(2);
/// How often the renewals that are due are looked for.
const RENEW_TICK: Duration = Duration::from_millis(500);
/// The outcomes of this many finished tasks are kept, to answer a redelivery without a run.
const KEEP_FINISHED: usize = 256;
/// Seconds between tries to deliver a result the control plane has not taken; the last repeats.
const DELIVERY_WAITS: [u64; 4] = [2, 5, 10, 15];
/// How long the run loop waits for the control plane's answer about a claim before it starts
/// the task.
const START_LOOK: Duration = Duration::from_secs(10);

/// How often to renew a lease of `lease_ms`: a third of it, so two renewals may fail before
/// it lapses.
fn renew_every(lease_ms: Option<u64>) -> Duration {
    match lease_ms {
        Some(ms) => Duration::from_millis(ms / 3).max(RENEW_FLOOR),
        None => RENEW_DEFAULT,
    }
}

/// A claim this instance holds: its task runs, waits behind another one, or has finished and
/// its result is on the way.
struct Held {
    claim_id: String,
    deadline_ms: i64,
    every: Duration,
    /// When the next renewal is due. `None`: no longer renewed (the control plane said the
    /// claim is gone).
    renew_at: Option<tokio::time::Instant>,
    /// Renewals that failed in a row.
    failed: u32,
    /// The run of the task has started here, or is over. A task that has not started is not
    /// run once the control plane refuses to renew its claim ([`may_start`]); one that has
    /// started runs on, because a run cannot be stopped.
    started: bool,
    /// The control plane's answer to a renewal of this claim that it refused.
    gone: Option<String>,
}

/// What the control plane said when it was asked to renew a claim before the task's start.
#[derive(Debug, PartialEq, Eq)]
enum Answer {
    /// The claim is current, and its lease has time left.
    Renewed,
    /// It refused the claim ([`refuses_the_claim`]), or the task's deadline has passed there:
    /// why.
    Refused(String),
    /// Nothing that says either: no connection, no answer in time, or an answer that is not
    /// about the claim (a 5xx, another refusal of the gate, an older control plane without the
    /// route).
    Unknown,
}

/// Does this answer to a renewal say that the claim will not be renewed again: the claim is
/// stale or the task has ended (202 with `renewed: false`), the instance is no longer trusted
/// (403 with the control plane's error), or the task is unknown (404 with its error)? Any
/// other answer says nothing about the claim, and no task is held back for it: a 400, 401,
/// 409 or 429 and a 5xx (the renewer tries again), and the bare 404 of an older control
/// plane without the route (the renewer then ends all renewals).
fn refuses_the_claim(status: u16, body: &Value) -> bool {
    match status {
        202 => body["renewed"] == false,
        403 | 404 => !body["error"].is_null(),
        _ => false,
    }
}

/// What a task the control plane handed over is to this process.
#[derive(Debug, PartialEq, Eq)]
enum Intake {
    /// New: run it.
    Run,
    /// Held already (it runs, waits, or its result is on the way). This is a redelivery under
    /// a new claim, which the held task answers to from now on. Not run again.
    Reclaimed,
    /// Finished already. Its kept outcome goes out again under the new claim. Not run again.
    Finished,
}

/// The claims this instance holds, and the outcomes of the tasks it finished last. In memory:
/// a restarted instance has forgotten both.
#[derive(Default)]
struct Claims {
    held: HashMap<String, Held>,
    /// By task id: the result body without its ids (`state`, and `result` or `error`).
    finished: HashMap<String, Value>,
    finished_order: VecDeque<String>,
}

impl Claims {
    fn take_in(&mut self, task: &Value, now: tokio::time::Instant) -> Intake {
        let task_id = task["task_id"].as_str().unwrap_or_default();
        let every = renew_every(task["lease_ms"].as_u64());
        // Handed over again, a task keeps whether its run has started; what the control plane
        // said about its old claim does not hold for the new one.
        let started = self.held.get(task_id).is_some_and(|h| h.started) || self.finished.contains_key(task_id);
        let held = Held {
            claim_id: task["claim_id"].as_str().unwrap_or_default().to_string(),
            deadline_ms: task["deadline_ms"].as_i64().unwrap_or(i64::MAX),
            every,
            renew_at: Some(now + every),
            failed: 0,
            started,
            gone: None,
        };
        if self.held.insert(task_id.to_string(), held).is_some() {
            Intake::Reclaimed
        } else if self.finished.contains_key(task_id) {
            Intake::Finished
        } else {
            Intake::Run
        }
    }

    /// The `(task_id, claim_id)` of every claim whose renewal is due, each put one interval on.
    fn due(&mut self, now: tokio::time::Instant) -> Vec<(String, String)> {
        let mut out = Vec::new();
        for (task_id, h) in self.held.iter_mut() {
            if h.renew_at.is_some_and(|at| at <= now) {
                h.renew_at = Some(now + h.every);
                out.push((task_id.clone(), h.claim_id.clone()));
            }
        }
        out
    }

    /// The held claim `claim_id` of `task_id`; `None` when the task is no longer held or
    /// answers to a newer claim.
    fn current(&mut self, task_id: &str, claim_id: &str) -> Option<&mut Held> {
        self.held.get_mut(task_id).filter(|h| h.claim_id == claim_id)
    }

    /// A renewal landed. Returns how many had failed in a row before it.
    fn renewed(&mut self, task_id: &str, claim_id: &str) -> u32 {
        self.current(task_id, claim_id)
            .map(|h| std::mem::take(&mut h.failed))
            .unwrap_or(0)
    }

    /// A renewal did not reach the control plane: try again soon. Returns how many have
    /// failed in a row (0: the claim is not held any more).
    fn renewal_failed(&mut self, task_id: &str, claim_id: &str, now: tokio::time::Instant) -> u32 {
        self.current(task_id, claim_id).map_or(0, |h| {
            h.renew_at = Some(now + RENEW_FLOOR);
            h.failed += 1;
            h.failed
        })
    }

    /// The control plane refused to renew the claim, with the answer `why`: stop renewing it
    /// and keep the answer. `Some(started)`: whether the task's run has started here (if not,
    /// it will not be run under this claim: [`Claims::claim_to_ask`], [`Claims::asked`]). `None`
    /// when the task is no longer held or answers to a newer claim (then there is nothing to
    /// stop).
    fn stop_renewing(&mut self, task_id: &str, claim_id: &str, why: String) -> Option<bool> {
        self.current(task_id, claim_id).map(|h| {
            h.renew_at = None;
            h.gone = Some(why);
            h.started
        })
    }

    /// A task's turn has come: the claim to ask the control plane about before its first
    /// step. `Err(why)`: do not run it, and its claim is let go, because the control plane
    /// already refused to renew this claim while the task waited in the line.
    fn claim_to_ask(&mut self, task_id: &str) -> std::result::Result<String, String> {
        match self.held.get(task_id) {
            None => Err("it is not held here".into()),
            Some(Held { gone: Some(why), .. }) => {
                let why = format!("its claim was not renewed while it waited: {why}");
                self.held.remove(task_id);
                Err(why)
            }
            Some(h) => Ok(h.claim_id.clone()),
        }
    }

    /// The control plane's `answer` about `claim_id`, the claim [`Claims::claim_to_ask`] named.
    /// `Ok`: run the task; its claim is marked started. `Err(why)`: do not run it; its claim
    /// is let go. The control plane set the deadline, so its clock says whether it has
    /// passed; this host's clock (`now_ms`) is used only when it could not be asked.
    fn asked(
        &mut self,
        task_id: &str,
        claim_id: &str,
        answer: Answer,
        now: tokio::time::Instant,
        now_ms: i64,
    ) -> std::result::Result<(), String> {
        let Some(h) = self.held.get_mut(task_id) else {
            return Err("it is not held here".into());
        };
        let refused = if let Some(why) = h.gone.take() {
            // The renewer was refused while the control plane was asked. What is kept here is
            // always about the claim the task answers to now, and a refused claim does not
            // come back: that answer stands whatever this one says.
            Some(format!("its claim was not renewed while it waited: {why}"))
        } else if h.claim_id != claim_id {
            // Handed over again while the control plane was asked: the answer is about an
            // older claim, and the task is live under its new one.
            None
        } else {
            match answer {
                Answer::Refused(why) => Some(why),
                Answer::Renewed => {
                    h.renew_at = Some(now + h.every);
                    h.failed = 0;
                    None
                }
                Answer::Unknown if now_ms >= h.deadline_ms => {
                    Some("the control plane could not be asked, and its deadline has passed".to_string())
                }
                // As it was before there was a look: the task runs.
                Answer::Unknown => None,
            }
        };
        match refused {
            Some(why) => {
                self.held.remove(task_id);
                Err(why)
            }
            None => {
                h.started = true;
                Ok(())
            }
        }
    }

    /// A run ended: keep its outcome, and forget the oldest past [`KEEP_FINISHED`].
    fn finish(&mut self, task_id: &str, outcome: Value) {
        if self.finished.insert(task_id.to_string(), outcome).is_none() {
            self.finished_order.push_back(task_id.to_string());
        }
        while self.finished_order.len() > KEEP_FINISHED {
            if let Some(old) = self.finished_order.pop_front() {
                self.finished.remove(&old);
            }
        }
    }

    /// What to post for a finished task that is still held: `(claim_id, deadline_ms, outcome)`.
    fn to_deliver(&self, task_id: &str) -> Option<(String, i64, Value)> {
        let h = self.held.get(task_id)?;
        Some((h.claim_id.clone(), h.deadline_ms, self.finished.get(task_id)?.clone()))
    }

    /// The control plane answered a result posted under `claim_id` for good: let the claim
    /// go. False (and the task stays held) when it was handed over again meanwhile, so the
    /// result is still owed under the newer claim.
    fn release(&mut self, task_id: &str, claim_id: &str) -> bool {
        if self.held.get(task_id).is_some_and(|h| h.claim_id != claim_id) {
            return false;
        }
        self.held.remove(task_id);
        true
    }
}

fn locked(claims: &Mutex<Claims>) -> MutexGuard<'_, Claims> {
    claims.lock().unwrap_or_else(|p| p.into_inner())
}

/// Take in a task the control plane handed over, pulled or pushed. True: it is new to this
/// process and goes to the run loop. False: this process holds it already or has finished it
/// (a redelivery under a new claim, after a lease lapsed or the control plane lost a result);
/// it is never run a second time here.
fn take_in(client: &Arc<Client>, claims: &Arc<Mutex<Claims>>, task: &Value) -> bool {
    let task_id = task["task_id"].as_str().unwrap_or_default();
    let intake = locked(claims).take_in(task, tokio::time::Instant::now());
    match intake {
        Intake::Run => true,
        Intake::Reclaimed => {
            eprintln!("task {task_id:?} redelivered while it is held here: not run again, its result will quote the new claim");
            false
        }
        Intake::Finished => {
            eprintln!("task {task_id:?} redelivered: result sent again, not run again");
            let (client, claims, task_id) = (client.clone(), claims.clone(), task_id.to_string());
            tokio::spawn(async move { deliver(&client, &claims, &task_id).await });
            false
        }
    }
}

/// Renew the lease of every claim this instance holds, each at a third of the lease the
/// control plane named. A run cannot be stopped from here (`run_task` is synchronous), so a
/// claim the control plane refuses ([`refuses_the_claim`]) is logged and no longer renewed; its
/// answer is kept, and a task that has not started is then not run ([`may_start`]). Any other
/// failure is tried again. Returns when the control plane has no renewal route (an older
/// server): leases then lapse as they did.
async fn renew_forever(client: Arc<Client>, claims: Arc<Mutex<Claims>>) {
    loop {
        tokio::time::sleep(RENEW_TICK).await;
        let due = locked(&claims).due(tokio::time::Instant::now());
        for (task_id, claim_id) in due {
            let body = json!({"task_id": task_id, "claim_id": claim_id});
            match client.call("/api/instances/tasks/renew", "task.renew", body).await {
                Ok((s, v)) if (200..300).contains(&s) && v["renewed"] == true => {
                    let failed = locked(&claims).renewed(&task_id, &claim_id);
                    if failed > 0 {
                        eprintln!("task {task_id:?} lease renewed again ({failed} renewals in a row had failed)");
                    }
                }
                Ok((404, v)) if v["error"].is_null() => {
                    eprintln!("the control plane has no lease renewal (an older server): leases are not renewed");
                    return;
                }
                Ok((s, v)) if refuses_the_claim(s, &v) => {
                    let why = format!("HTTP {s} {v}");
                    let stopped = locked(&claims).stop_renewing(&task_id, &claim_id, why.clone());
                    match stopped {
                        Some(true) => eprintln!("task {task_id:?} lease not renewed: {why}; this claim is gone and is no longer renewed (a run in progress cannot be stopped)"),
                        Some(false) => eprintln!("task {task_id:?} lease not renewed: {why}; this claim is gone and is no longer renewed (the task has not started here and will not be run under this claim)"),
                        None => {}
                    }
                }
                failed => {
                    let why = match failed {
                        Ok((s, v)) => format!("HTTP {s} {v}"),
                        Err(e) => format!("{e:#}"),
                    };
                    let now = tokio::time::Instant::now();
                    if locked(&claims).renewal_failed(&task_id, &claim_id, now) == 1 {
                        eprintln!("task {task_id:?} lease renewal failed: {why}; retrying");
                    }
                }
            }
        }
    }
}

/// Ask the control plane about a task's claim when its turn has come, before its first step,
/// by renewing its lease once. `Ok`: run it. `Err(why)`: do not run it; its claim is let go
/// and nothing is posted for it (an ended task takes no result, and a task whose claim was
/// only stale is handed over again when the control plane sees its lease lapse).
///
/// A task can wait in the line behind another one for longer than its deadline, and the
/// control plane can end it meanwhile (expired at its deadline, or failed when the instance
/// is revoked): its submitter has then been told that it is over, so it must not run. When
/// the control plane cannot be asked (no connection, no answer within [`START_LOOK`]) or its
/// answer is not about the claim (a 5xx, another refusal of the gate, an older server without
/// the route), the task runs as it did before there was a look, unless its deadline has
/// passed by this host's clock.
async fn may_start(client: &Client, claims: &Mutex<Claims>, task_id: &str) -> std::result::Result<(), String> {
    let claim_id = locked(claims).claim_to_ask(task_id)?;
    let body = json!({"task_id": task_id, "claim_id": claim_id});
    let call = client.call("/api/instances/tasks/renew", "task.renew", body);
    let answer = match tokio::time::timeout(START_LOOK, call).await {
        Ok(Ok((s, v))) if (200..300).contains(&s) && v["renewed"] == true => {
            // A lease is never renewed past the deadline: no time left says it has passed there.
            if v["lease_ms"].as_u64() == Some(0) {
                Answer::Refused(format!("its deadline has passed at the control plane: HTTP {s} {v}"))
            } else {
                Answer::Renewed
            }
        }
        Ok(Ok((s, v))) if refuses_the_claim(s, &v) => {
            Answer::Refused(format!("the control plane did not renew its claim: HTTP {s} {v}"))
        }
        _ => Answer::Unknown,
    };
    locked(claims).asked(task_id, &claim_id, answer, tokio::time::Instant::now(), now_ms())
}

/// Post a finished task's kept outcome until the control plane takes it (2xx), refuses it for
/// good (4xx) or the task's deadline has passed: no connection, a timeout and a 5xx are tried
/// again after [`DELIVERY_WAITS`]. The claim stays held, and so renewed, until then. Every
/// try quotes the task's current claim, so a redelivery that arrives meanwhile is answered
/// with this outcome instead of a second run.
async fn deliver(client: &Client, claims: &Mutex<Claims>, task_id: &str) {
    let mut tries = 0;
    loop {
        let Some((claim_id, deadline_ms, mut body)) = locked(claims).to_deliver(task_id) else {
            return;
        };
        body["task_id"] = json!(task_id);
        body["claim_id"] = json!(claim_id);
        let why = match client.call("/api/instances/tasks/result", "task.result", body).await {
            Ok((s, v)) if s < 500 => {
                if (200..300).contains(&s) {
                    eprintln!("task {task_id:?} reported: {v}");
                } else {
                    eprintln!("task {task_id:?} result refused: HTTP {s} {v}");
                }
                if locked(claims).release(task_id, &claim_id) {
                    return;
                }
                // Handed over again while this was on the way: the result is owed under
                // the newer claim.
                tries = 0;
                continue;
            }
            Ok((s, v)) => format!("HTTP {s} {v}"),
            Err(e) => format!("{e:#}"),
        };
        if now_ms() >= deadline_ms {
            eprintln!("task {task_id:?} result not delivered before the task's deadline: {why}; giving up");
            locked(claims).held.remove(task_id);
            return;
        }
        let wait = DELIVERY_WAITS[tries.min(DELIVERY_WAITS.len() - 1)];
        eprintln!("task {task_id:?} result not delivered: {why}; trying again in {wait} s");
        tries += 1;
        tokio::time::sleep(Duration::from_secs(wait)).await;
    }
}

async fn heartbeat_forever(client: std::sync::Arc<Client>, caps: Value, mut every: u64) {
    loop {
        tokio::time::sleep(Duration::from_secs(every.max(1))).await;
        match client.register(&caps).await {
            Ok(r) => every = r["heartbeat_secs"].as_u64().unwrap_or(every),
            // A missed beat is not fatal: the lease is three beats long.
            Err(e) => eprintln!("instance heartbeat failed: {e:#}"),
        }
    }
}

pub async fn run(cmd: InstanceCommand) -> Result<()> {
    match cmd {
        InstanceCommand::Init { key, force } => {
            let path = key_path(&key)?;
            let k = init_key(&path, force)?;
            println!("{}", k.id());
            eprintln!(
                "key written to {} (keep it private; it is this instance's identity)",
                path.display()
            );
        }
        InstanceCommand::Id { key } => println!("{}", load_key(&key_path(&key)?)?.id()),
        InstanceCommand::Register { conn, caps, once } => {
            let client = Client::new(&conn)?;
            let body = caps.body()?;
            let r = client.register(&body).await?;
            println!("{}", serde_json::to_string_pretty(&r)?);
            if !once {
                let every = r["heartbeat_secs"].as_u64().unwrap_or(60);
                heartbeat_forever(std::sync::Arc::new(client), body, every).await;
            }
        }
        InstanceCommand::Discover { conn, filter } => {
            let client = Client::new(&conn)?;
            let r = client.ok("/api/instances/discover", "discover", filter.query()).await?;
            println!("{}", serde_json::to_string_pretty(&r)?);
        }
        InstanceCommand::Handoff {
            conn,
            to,
            filter,
            playbook,
            pin,
            payload,
            wait,
            callback_url,
            deadline_secs,
        } => {
            let client = Client::new(&conn)?;
            let payload: Value = serde_json::from_str(&payload).context("--payload is not JSON")?;
            let target = match to {
                Some(id) => json!({"instance_id": id}),
                None => json!({"selector": filter.query()}),
            };
            let mut pb = json!({"path": playbook});
            if let Some(p) = pin {
                let hex = if p.len() == 64 && p.bytes().all(|b| b.is_ascii_hexdigit()) {
                    p
                } else {
                    identity::to_hex(&Sha256::digest(
                        std::fs::read(&p).with_context(|| format!("--pin {p}"))?,
                    ))
                };
                pb["sha256"] = json!(hex);
            }
            let mut body = json!({"target": target, "playbook": pb, "payload": payload});
            if let Some(u) = callback_url {
                body["callback_url"] = json!(u);
            }
            if let Some(secs) = deadline_secs {
                body["deadline_ms"] = json!(secs.saturating_mul(1000));
            }
            let sub = client.ok("/api/instances/tasks/submit", "task.submit", body).await?;
            if wait == 0 {
                println!("{}", serde_json::to_string_pretty(&sub)?);
                return Ok(());
            }
            let task_id = sub["task_id"].clone();
            let until = tokio::time::Instant::now() + Duration::from_secs(wait);
            loop {
                let v = client
                    .ok(
                        "/api/instances/tasks/status",
                        "task.status",
                        json!({"task_id": task_id}),
                    )
                    .await?;
                let state = v["state"].as_str().unwrap_or_default().to_string();
                if matches!(state.as_str(), "completed" | "failed" | "expired") || tokio::time::Instant::now() >= until
                {
                    println!("{}", serde_json::to_string_pretty(&v)?);
                    if state != "completed" {
                        bail!("task {task_id} ended {state}");
                    }
                    break;
                }
                tokio::time::sleep(Duration::from_millis(500)).await;
            }
        }
        InstanceCommand::Enroll {
            conn,
            token,
            token_file,
        } => {
            let token = match (token, token_file) {
                (Some(t), _) => t,
                (None, Some(f)) => {
                    std::fs::read_to_string(&f).with_context(|| format!("--token-file {}", f.display()))?
                }
                (None, None) => bail!("give --token or --token-file"),
            };
            let client = Client::new(&conn)?;
            let r = client
                .ok("/api/instances/enroll", "enroll", json!({"token": token.trim()}))
                .await?;
            println!("{}", serde_json::to_string_pretty(&r)?);
        }
        InstanceCommand::Serve {
            conn,
            mut caps,
            playbook_dir,
            max_tasks,
            push_listen,
            push_endpoint,
        } => {
            caps.accept_tasks = true;
            if caps.offer.is_empty() {
                bail!("serve needs at least one --offer PATH|GLOB: what this instance runs for others");
            }
            let client = std::sync::Arc::new(Client::new(&conn)?);
            let mut body = caps.body()?;
            // Bind before registering, so a push that follows the registration has a listener.
            let listener = match &push_listen {
                Some(addr) => Some(
                    tokio::net::TcpListener::bind(addr)
                        .await
                        .with_context(|| format!("--push-listen {addr}"))?,
                ),
                None => None,
            };
            if let Some(ep) = &push_endpoint {
                body["reach"] = json!("push");
                body["endpoint"] = json!(ep);
            }
            let r = client.register(&body).await?;
            eprintln!(
                "instance {} registered with {} as {}",
                client.id(),
                conn.server,
                r["control_plane"]
            );
            let (tx, mut rx) = tokio::sync::mpsc::channel::<Value>(64);
            let claims = Arc::new(Mutex::new(Claims::default()));
            let mut push = None;
            if let Some(l) = listener {
                match r["push_token"].as_str() {
                    Some(tok) => {
                        eprintln!(
                            "accepting pushes on {} for {}",
                            push_listen.as_deref().unwrap_or(""),
                            push_endpoint.as_deref().unwrap_or("")
                        );
                        // Pushed tasks are taken in like pulled ones before they join the line.
                        let (pushed_tx, mut pushed) = tokio::sync::mpsc::channel::<Value>(64);
                        push = Some(tokio::spawn(push_receiver(l, tok.to_string(), pushed_tx)));
                        let (client, claims, tx) = (client.clone(), claims.clone(), tx.clone());
                        tokio::spawn(async move {
                            while let Some(t) = pushed.recv().await {
                                if take_in(&client, &claims, &t) && tx.send(t).await.is_err() {
                                    return;
                                }
                            }
                        });
                    }
                    None => eprintln!("the control plane issued no push token (push is off there); pulling only"),
                }
            }
            let every = r["heartbeat_secs"].as_u64().unwrap_or(60);
            let hb = tokio::spawn(heartbeat_forever(client.clone(), body, every));
            let renewer = tokio::spawn(renew_forever(client.clone(), claims.clone()));
            // The inbox is always polled: push is an accelerator, never the only path.
            let poller = {
                let (client, claims, tx) = (client.clone(), claims.clone(), tx.clone());
                tokio::spawn(async move {
                    loop {
                        match client
                            .ok("/api/instances/inbox", "inbox.claim", json!({"wait_ms": 20_000}))
                            .await
                        {
                            Ok(v) => {
                                for t in v["tasks"].as_array().cloned().unwrap_or_default() {
                                    if take_in(&client, &claims, &t) && tx.send(t).await.is_err() {
                                        return;
                                    }
                                }
                            }
                            Err(e) => {
                                eprintln!("inbox poll failed: {e:#}; retrying");
                                tokio::time::sleep(Duration::from_secs(5)).await;
                            }
                        }
                    }
                })
            };
            drop(tx);
            let mut handled = 0u64;
            let result: Result<()> = loop {
                if max_tasks > 0 && handled >= max_tasks {
                    break Ok(());
                }
                let Some(task) = rx.recv().await else {
                    break Ok(());
                };
                {
                    let task_id = task["task_id"].clone();
                    // It may have waited behind another task, and the control plane may have
                    // ended it meanwhile: then it is not run, and not counted as handled.
                    if let Err(why) = may_start(&client, &claims, task_id.as_str().unwrap_or_default()).await {
                        eprintln!("task {task_id} not run: {why}");
                        continue;
                    }
                    eprintln!("task {task_id} from {}: {}", task["from"], task["playbook"]["path"]);
                    let (dir, offer, t) = (playbook_dir.clone(), caps.offer.clone(), task.clone());
                    let outcome = tokio::task::block_in_place(|| run_task(&t, &dir, &offer));
                    let body = match outcome {
                        Ok(v) => json!({"state": "completed", "result": v}),
                        Err(e) => json!({"state": "failed", "error": e}),
                    };
                    // Kept before the first try to deliver it, so a redelivery from here on
                    // is answered with this outcome.
                    let task_id = task_id.as_str().unwrap_or_default();
                    locked(&claims).finish(task_id, body);
                    deliver(&client, &claims, task_id).await;
                    handled += 1;
                }
            };
            poller.abort();
            if let Some(p) = push {
                p.abort();
            }
            hb.abort();
            renewer.abort();
            let _ = client.call("/api/instances/deregister", "deregister", json!({})).await;
            return result;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_advertised_kind_is_one_the_local_runtime_knows() {
        for kind in LOCAL_TOOL_KINDS {
            let parsed: std::result::Result<noetl_executor::playbook::Tool, _> =
                serde_yaml::from_str(&format!("kind: {kind}"));
            // A known kind with missing fields is a parse error; an unknown one is Unsupported.
            assert!(
                !matches!(parsed, Ok(noetl_executor::playbook::Tool::Unsupported)),
                "`{kind}` is advertised but the local runtime does not know it"
            );
        }
        // And it is exactly the runtime's capability list.
        let mut caps = noetl_executor::playbook::RuntimeCapabilities::local().tools;
        caps.sort();
        let mut advertised: Vec<String> = LOCAL_TOOL_KINDS.iter().map(|s| s.to_string()).collect();
        advertised.sort();
        assert_eq!(advertised, caps);
        let unknown: noetl_executor::playbook::Tool = serde_yaml::from_str("kind: container").unwrap();
        assert!(
            matches!(unknown, noetl_executor::playbook::Tool::Unsupported),
            "control: an unknown kind is Unsupported"
        );
    }

    #[tokio::test]
    async fn the_push_receiver_checks_the_bearer_and_forwards_tasks() {
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/push", l.local_addr().unwrap());
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        tokio::spawn(push_receiver(l, "npt-secret".into(), tx));
        let http = reqwest::Client::new();
        let body = json!({"tasks": [{"task_id": "rt-1", "claim_id": "claim-1"}]});
        let r = http
            .post(&url)
            .bearer_auth("npt-wrong")
            .json(&body)
            .send()
            .await
            .unwrap();
        assert_eq!(r.status().as_u16(), 401);
        let r = http.post(&url).json(&body).send().await.unwrap();
        assert_eq!(r.status().as_u16(), 401, "no bearer");
        let r = http
            .post(&url)
            .bearer_auth("npt-secret")
            .json(&body)
            .send()
            .await
            .unwrap();
        assert_eq!(r.status().as_u16(), 202);
        let t = rx.recv().await.unwrap();
        assert_eq!(t["task_id"], "rt-1");
        assert!(rx.try_recv().is_err(), "the refused pushes forwarded nothing");
    }

    #[test]
    fn bearer_comparison() {
        assert!(same(b"Bearer a", b"Bearer a"));
        assert!(!same(b"Bearer a", b"Bearer b"));
        assert!(!same(b"Bearer a", b"Bearer ab"));
    }

    #[test]
    fn the_key_file_is_private_and_round_trips() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("inst").join("key.json");
        let k = init_key(&path, false).unwrap();
        assert_eq!(load_key(&path).unwrap().id(), k.id());
        assert!(init_key(&path, false).is_err(), "never overwritten without --force");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o600);
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
            assert!(load_key(&path).is_err(), "a world-readable key is refused");
        }
    }

    #[test]
    fn task_paths_cannot_escape_the_playbook_dir() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("edge")).unwrap();
        std::fs::write(dir.path().join("edge/probe.yaml"), "x").unwrap();
        assert!(resolve_playbook(dir.path(), "edge/probe").is_ok());
        for bad in ["../x", "/etc/passwd", "edge/../../x", "edge\\probe", ""] {
            assert!(resolve_playbook(dir.path(), bad).is_err(), "{bad}");
        }
        #[cfg(unix)]
        {
            let outside = tempfile::tempdir().unwrap();
            std::fs::write(outside.path().join("evil.yaml"), "x").unwrap();
            std::os::unix::fs::symlink(outside.path().join("evil.yaml"), dir.path().join("link.yaml")).unwrap();
            assert!(
                resolve_playbook(dir.path(), "link").is_err(),
                "a symlink out is refused"
            );
        }
    }

    #[test]
    fn caps_default_to_the_local_kinds_and_reject_bad_labels() {
        let caps = CapsArgs {
            runtime_kind: "daemon".into(),
            name: None,
            site: Some("home".into()),
            labels: vec!["arch=arm64".into()],
            tool_kinds: vec![],
            pools: vec![],
            offer: vec!["edge/*".into()],
            accept_tasks: true,
            peers: vec![],
            reach: None,
            endpoint: None,
        };
        let b = caps.body().unwrap();
        assert!(b.get("reach").is_none(), "pull is the server default; not sent");
        let mut push = caps.clone();
        push.reach = Some("push".into());
        push.endpoint = Some("https://edge.example/push".into());
        let pb = push.body().unwrap();
        assert_eq!(
            (pb["reach"].as_str(), pb["endpoint"].as_str()),
            (Some("push"), Some("https://edge.example/push"))
        );
        push.reach = Some("carrier-pigeon".into());
        assert!(push.body().is_err());
        assert_eq!(b["tool_kinds"].as_array().unwrap().len(), LOCAL_TOOL_KINDS.len());
        assert_eq!(b["labels"]["arch"], "arm64");
        assert!(b["version"].as_str().unwrap().starts_with("noetl-cli/"));
        let mut bad = caps.clone();
        bad.labels = vec!["nope".into()];
        assert!(bad.body().is_err());
        let mut bad = caps;
        bad.runtime_kind = "server".into();
        assert!(bad.body().is_err());
    }

    fn claimed(task_id: &str, claim_id: &str, lease_ms: Option<u64>) -> Value {
        let mut t = json!({"task_id": task_id, "claim_id": claim_id, "deadline_ms": now_ms() + 60_000});
        if let Some(ms) = lease_ms {
            t["lease_ms"] = json!(ms);
        }
        t
    }

    #[test]
    fn a_lease_is_renewed_at_a_third_of_its_length_and_no_faster_than_the_floor() {
        assert_eq!(renew_every(Some(300_000)), Duration::from_secs(100));
        assert_eq!(renew_every(Some(20_000)), Duration::from_millis(6_666));
        assert_eq!(renew_every(Some(3_000)), RENEW_FLOOR);
        assert_eq!(
            renew_every(None),
            RENEW_DEFAULT,
            "an older control plane names no lease"
        );

        let secs = Duration::from_secs;
        let t0 = tokio::time::Instant::now();
        let first = vec![("rt-1".to_string(), "claim-1".to_string())];
        let mut c = Claims::default();
        assert_eq!(c.take_in(&claimed("rt-1", "claim-1", Some(30_000)), t0), Intake::Run);
        assert_eq!(c.take_in(&claimed("rt-2", "claim-2", None), t0), Intake::Run);
        assert!(c.due(t0 + secs(9)).is_empty());
        assert_eq!(c.due(t0 + secs(10)), first);
        assert!(c.due(t0 + secs(19)).is_empty(), "put one interval on");
        // A renewal that did not get through is tried again after the floor.
        assert_eq!(c.renewal_failed("rt-1", "claim-1", t0 + secs(20)), 1);
        assert_eq!(c.due(t0 + secs(22)), first);
        assert_eq!((c.renewed("rt-1", "claim-1"), c.renewed("rt-1", "claim-1")), (1, 0));
        // A claim the control plane calls gone is no longer renewed; its task stays held.
        assert_eq!(
            c.stop_renewing("rt-1", "claim-0", "stale".into()),
            None,
            "not the task's claim"
        );
        assert_eq!(
            c.stop_renewing("rt-1", "claim-1", "stale".into()),
            Some(false),
            "its run has not started"
        );
        assert_eq!(
            c.due(t0 + secs(3600)),
            vec![("rt-2".to_string(), "claim-2".to_string())]
        );
        assert!(c.held.contains_key("rt-1"));
    }

    #[test]
    fn a_task_handed_over_again_is_never_run_a_second_time() {
        let t0 = tokio::time::Instant::now();
        let outcome = json!({"state": "completed", "result": 1});
        let mut c = Claims::default();
        assert_eq!(c.take_in(&claimed("rt-1", "claim-1", Some(20_000)), t0), Intake::Run);
        // Redelivered while it runs or waits: the held task answers to the new claim.
        assert_eq!(
            c.take_in(&claimed("rt-1", "claim-2", Some(20_000)), t0),
            Intake::Reclaimed
        );
        assert!(c.to_deliver("rt-1").is_none(), "nothing to deliver before the run ends");
        c.finish("rt-1", outcome.clone());
        let (claim_id, _, body) = c.to_deliver("rt-1").unwrap();
        assert_eq!((claim_id.as_str(), &body), ("claim-2", &outcome));
        // Redelivered while the result is on the way: it is owed under the newest claim.
        assert_eq!(c.take_in(&claimed("rt-1", "claim-3", None), t0), Intake::Reclaimed);
        assert!(
            !c.release("rt-1", "claim-2"),
            "an answer to claim-2 does not settle claim-3"
        );
        assert_eq!(c.to_deliver("rt-1").unwrap().0, "claim-3");
        assert!(c.release("rt-1", "claim-3"));
        assert!(c.to_deliver("rt-1").is_none());
        // Redelivered after the result went out: the kept outcome goes out again.
        assert_eq!(c.take_in(&claimed("rt-1", "claim-4", None), t0), Intake::Finished);
        assert_eq!(
            c.to_deliver("rt-1").unwrap(),
            ("claim-4".to_string(), c.held["rt-1"].deadline_ms, outcome)
        );
        assert!(c.release("rt-1", "claim-4"));
        // Only the last KEEP_FINISHED outcomes are kept: an older task would run again.
        for i in 0..KEEP_FINISHED {
            c.finish(&format!("rt-later-{i}"), json!({"state": "completed"}));
        }
        assert_eq!(c.finished.len(), KEEP_FINISHED);
        assert_eq!(c.take_in(&claimed("rt-1", "claim-5", None), t0), Intake::Run);
    }

    type Seen = Arc<Mutex<Vec<(String, Value)>>>;

    /// A stand-in control plane: answers each POST with the next `(status, body)` of the
    /// script (the last one repeats) and keeps `(route, signed body)` of every request.
    async fn control_plane(script: Vec<(u16, Value)>) -> (Arc<Client>, Seen) {
        let seen = Seen::default();
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", l.local_addr().unwrap());
        let (kept, script) = (seen.clone(), Arc::new(script));
        let app = axum::Router::new().fallback(axum::routing::post(
            move |uri: axum::http::Uri, axum::Json(env): axum::Json<Value>| {
                let (kept, script) = (kept.clone(), script.clone());
                async move {
                    let signed: Value = serde_json::from_str(env["payload"].as_str().unwrap()).unwrap();
                    let mut kept = kept.lock().unwrap();
                    let (status, body) = script[kept.len().min(script.len() - 1)].clone();
                    kept.push((uri.path().to_string(), signed["body"].clone()));
                    (axum::http::StatusCode::from_u16(status).unwrap(), axum::Json(body))
                }
            },
        ));
        tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
        (Arc::new(Client::with_key(&url, "noetl", InstanceKey::generate())), seen)
    }

    fn hold_finished(claims: &Mutex<Claims>, task: &Value, outcome: Value) {
        let mut c = locked(claims);
        c.take_in(task, tokio::time::Instant::now());
        c.finish(task["task_id"].as_str().unwrap(), outcome);
    }

    #[tokio::test]
    async fn a_result_is_posted_until_the_control_plane_takes_it() {
        let (client, seen) = control_plane(vec![
            (503, json!({"error": "starting"})),
            (200, json!({"task_id": "rt-1", "recorded": true})),
        ])
        .await;
        let claims = Mutex::new(Claims::default());
        hold_finished(
            &claims,
            &claimed("rt-1", "claim-1", None),
            json!({"state": "completed", "result": {"n": 1}}),
        );
        deliver(&client, &claims, "rt-1").await;
        let want = (
            "/api/instances/tasks/result".to_string(),
            json!({"task_id": "rt-1", "claim_id": "claim-1", "state": "completed", "result": {"n": 1}}),
        );
        assert_eq!(
            *seen.lock().unwrap(),
            vec![want.clone(), want],
            "not taken (503), then taken"
        );
        assert!(locked(&claims).held.is_empty(), "delivered: the claim is let go");
    }

    #[tokio::test]
    async fn a_result_is_given_up_when_it_is_refused_for_good_or_the_deadline_has_passed() {
        let (client, seen) = control_plane(vec![(404, json!({"error": "unknown task"}))]).await;
        let claims = Mutex::new(Claims::default());
        hold_finished(
            &claims,
            &claimed("rt-1", "claim-1", None),
            json!({"state": "completed"}),
        );
        deliver(&client, &claims, "rt-1").await;
        assert_eq!(seen.lock().unwrap().len(), 1, "a 4xx is not tried again");
        assert!(locked(&claims).held.is_empty());

        let (client, seen) = control_plane(vec![(503, json!({"error": "down"}))]).await;
        let mut late = claimed("rt-2", "claim-2", None);
        late["deadline_ms"] = json!(now_ms() - 1);
        hold_finished(&claims, &late, json!({"state": "completed"}));
        deliver(&client, &claims, "rt-2").await;
        assert_eq!(seen.lock().unwrap().len(), 1, "past the deadline it is not tried again");
        assert!(locked(&claims).held.is_empty());
    }

    #[tokio::test]
    async fn a_finished_task_handed_over_again_gets_its_kept_outcome_under_the_new_claim() {
        let (client, seen) = control_plane(vec![
            (202, json!({"task_id": "rt-1", "recorded": false, "reason": "stale"})),
            (200, json!({"task_id": "rt-1", "recorded": true})),
        ])
        .await;
        let claims = Arc::new(Mutex::new(Claims::default()));
        assert!(
            take_in(&client, &claims, &claimed("rt-1", "claim-1", None)),
            "new: it runs"
        );
        locked(&claims).finish("rt-1", json!({"state": "failed", "error": "boom"}));
        // The lease lapsed during the run: the result is answered stale, and the task comes back.
        deliver(&client, &claims, "rt-1").await;
        assert!(
            !take_in(&client, &claims, &claimed("rt-1", "claim-2", None)),
            "not run again"
        );
        for _ in 0..200 {
            if seen.lock().unwrap().len() == 2 && locked(&claims).held.is_empty() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 2);
        assert_eq!(seen[0].1["claim_id"], "claim-1");
        assert_eq!(
            seen[1].1,
            json!({"task_id": "rt-1", "claim_id": "claim-2", "state": "failed", "error": "boom"})
        );
        assert!(locked(&claims).held.is_empty());
    }

    #[tokio::test]
    async fn held_claims_are_renewed_until_the_control_plane_calls_them_gone() {
        let (client, seen) = control_plane(vec![
            (200, json!({"task_id": "rt-1", "renewed": true, "lease_ms": 6_000})),
            (202, json!({"task_id": "rt-1", "renewed": false, "reason": "stale"})),
        ])
        .await;
        let claims = Arc::new(Mutex::new(Claims::default()));
        // A lease of 6 s is renewed every 2 s.
        assert!(take_in(&client, &claims, &claimed("rt-1", "claim-1", Some(6_000))));
        let renewer = tokio::spawn(renew_forever(client.clone(), claims.clone()));
        // The calls come about 2 s and 4 s in. However slow the host is, wait until the second
        // answer is taken in; a third call would come 2 s after it, so wait that out as well.
        for _ in 0..3_000 {
            if seen.lock().unwrap().len() >= 2 && locked(&claims).held["rt-1"].gone.is_some() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        tokio::time::sleep(Duration::from_millis(2_700)).await;
        renewer.abort();
        let want = (
            "/api/instances/tasks/renew".to_string(),
            json!({"task_id": "rt-1", "claim_id": "claim-1"}),
        );
        assert_eq!(
            *seen.lock().unwrap(),
            vec![want.clone(), want],
            "renewed, then called stale"
        );
        let c = locked(&claims);
        assert!(
            c.held["rt-1"].renew_at.is_none(),
            "no longer renewed; it stays held until its turn comes or its run ends"
        );
        assert!(
            c.held["rt-1"].gone.as_deref().is_some_and(|why| why.contains("stale")),
            "the answer is kept: the task has not started, so it will not be run"
        );
    }

    #[test]
    fn a_task_is_started_only_while_the_control_plane_renews_its_claim() {
        let secs = Duration::from_secs;
        let t0 = tokio::time::Instant::now();
        // `claimed` sets a deadline 60 s from now: `late` is past it.
        let (ms, late) = (now_ms(), now_ms() + 120_000);
        let mut c = Claims::default();
        // Renewed: it starts, and the next renewal is one interval on.
        c.take_in(&claimed("rt-1", "claim-1", Some(20_000)), t0);
        assert_eq!(c.claim_to_ask("rt-1"), Ok("claim-1".to_string()));
        assert!(!c.held["rt-1"].started, "not before the answer");
        assert_eq!(c.asked("rt-1", "claim-1", Answer::Renewed, t0 + secs(30), ms), Ok(()));
        assert!(c.held["rt-1"].started);
        assert_eq!(c.held["rt-1"].renew_at, Some(t0 + secs(30) + renew_every(Some(20_000))));
        // The control plane's clock decides: renewed, it starts even where this host's clock
        // is ahead of the deadline.
        c.take_in(&claimed("rt-2", "claim-2", None), t0);
        assert_eq!(c.asked("rt-2", "claim-2", Answer::Renewed, t0, late), Ok(()));
        // Refused: not run, and its claim is let go.
        c.take_in(&claimed("rt-3", "claim-3", None), t0);
        assert_eq!(
            c.asked("rt-3", "claim-3", Answer::Refused("ended".into()), t0, ms),
            Err("ended".to_string())
        );
        assert!(!c.held.contains_key("rt-3"));
        // The control plane could not be asked: the task runs, as before, unless its deadline
        // has passed by this host's clock.
        c.take_in(&claimed("rt-4", "claim-4", None), t0);
        assert_eq!(c.asked("rt-4", "claim-4", Answer::Unknown, t0, ms), Ok(()));
        assert!(c.held["rt-4"].started);
        c.take_in(&claimed("rt-5", "claim-5", None), t0);
        let why = c.asked("rt-5", "claim-5", Answer::Unknown, t0, late).unwrap_err();
        assert!(why.contains("deadline has passed"), "{why}");
        assert!(!c.held.contains_key("rt-5"));
        // The renewer was refused while the task waited: not asked about again, not run.
        c.take_in(&claimed("rt-6", "claim-6", None), t0);
        assert_eq!(c.stop_renewing("rt-6", "claim-6", "HTTP 202 ended".into()), Some(false));
        let why = c.claim_to_ask("rt-6").unwrap_err();
        assert!(why.contains("HTTP 202 ended"), "{why}");
        assert!(!c.held.contains_key("rt-6"));
        // Not held (let go already): not run.
        assert!(c.claim_to_ask("rt-6").is_err());
        assert!(c.asked("rt-6", "claim-6", Answer::Renewed, t0, ms).is_err());
        // The renewer is refused while the control plane is asked: a refused claim does not
        // come back, so that answer stands whatever the look's own says.
        c.take_in(&claimed("rt-7", "claim-7", None), t0);
        assert_eq!(c.claim_to_ask("rt-7"), Ok("claim-7".to_string()));
        assert_eq!(
            c.stop_renewing("rt-7", "claim-7", "HTTP 403 revoked".into()),
            Some(false)
        );
        let why = c.asked("rt-7", "claim-7", Answer::Renewed, t0, ms).unwrap_err();
        assert!(why.contains("HTTP 403 revoked"), "{why}");
        assert!(!c.held.contains_key("rt-7"));
    }

    #[test]
    fn only_an_answer_about_the_claim_refuses_it() {
        assert!(refuses_the_claim(202, &json!({"renewed": false, "reason": "stale"})));
        assert!(refuses_the_claim(202, &json!({"renewed": false, "reason": "ended"})));
        assert!(refuses_the_claim(404, &json!({"error": "unknown task"})));
        assert!(refuses_the_claim(
            403,
            &json!({"error": "instance is not trusted here"})
        ));
        // Not about the claim: the gate's other refusals, a 5xx, the bare 404 of an older
        // control plane, a 403 that is not the control plane's own, a 2xx that names no refusal.
        for (status, body) in [
            (400, json!({"error": "nonce must be 16..=128 characters"})),
            (401, json!({"error": "ts_ms is outside the allowed clock skew"})),
            (409, json!({"error": "nonce already used (replay)"})),
            (429, Value::Null),
            (503, json!({"error": "replay cache is full; retry shortly"})),
            (404, Value::Null),
            (403, Value::Null),
            (200, json!({})),
            (202, json!({"renewed": true})),
        ] {
            assert!(!refuses_the_claim(status, &body), "{status} {body}");
        }
    }

    #[test]
    fn a_task_handed_over_again_keeps_its_start_and_drops_the_old_claims_refusal() {
        let t0 = tokio::time::Instant::now();
        let ms = now_ms();
        let mut c = Claims::default();
        c.take_in(&claimed("rt-1", "claim-1", None), t0);
        // The renewer is refused (the lease lapsed), then the task is handed over again
        // while it still waits.
        assert_eq!(c.stop_renewing("rt-1", "claim-1", "stale".into()), Some(false));
        assert_eq!(c.take_in(&claimed("rt-1", "claim-2", None), t0), Intake::Reclaimed);
        // What was said about the old claim does not hold for the new one.
        assert_eq!(c.claim_to_ask("rt-1"), Ok("claim-2".to_string()));
        // Handed over once more while the control plane is asked about claim-2: the answer
        // is about an older claim, and the task, live under claim-3, starts without a second
        // question.
        c.take_in(&claimed("rt-1", "claim-3", None), t0);
        assert_eq!(
            c.asked("rt-1", "claim-2", Answer::Refused("stale".into()), t0, ms),
            Ok(())
        );
        assert!(c.held["rt-1"].started);
        assert_eq!(c.held["rt-1"].claim_id, "claim-3");
        // A redelivery after the start does not un-start it: a refused renewal then only
        // ends the renewals, because the run cannot be stopped.
        c.take_in(&claimed("rt-1", "claim-4", None), t0);
        assert_eq!(c.stop_renewing("rt-1", "claim-4", "ended".into()), Some(true));
        assert!(c.held.contains_key("rt-1"));
        // The other order: handed over again while the control plane is asked about its old
        // claim, then the renewer is refused for the NEW claim before the look's answer is
        // back. That refusal is about the claim the task answers to now: not run.
        c.take_in(&claimed("rt-2", "claim-1", None), t0);
        assert_eq!(c.claim_to_ask("rt-2"), Ok("claim-1".to_string()));
        c.take_in(&claimed("rt-2", "claim-2", None), t0);
        assert_eq!(c.stop_renewing("rt-2", "claim-2", "HTTP 202 ended".into()), Some(false));
        let why = c.asked("rt-2", "claim-1", Answer::Renewed, t0, ms).unwrap_err();
        assert!(why.contains("HTTP 202 ended"), "{why}");
        assert!(!c.held.contains_key("rt-2"));
        // A finished task that is handed over again is past its run as well.
        c.finish("rt-1", json!({"state": "completed"}));
        assert!(c.release("rt-1", "claim-4"));
        assert_eq!(c.take_in(&claimed("rt-1", "claim-5", None), t0), Intake::Finished);
        assert_eq!(c.stop_renewing("rt-1", "claim-5", "ended".into()), Some(true));
    }

    #[tokio::test]
    async fn the_control_plane_is_asked_about_a_claim_before_its_task_starts() {
        let (client, seen) = control_plane(vec![
            (200, json!({"task_id": "rt-1", "renewed": true, "lease_ms": 20_000})),
            (202, json!({"task_id": "rt-2", "renewed": false, "reason": "ended"})),
            (200, json!({"task_id": "rt-3", "renewed": true, "lease_ms": 0})),
            (403, json!({"error": "instance is not trusted (revoked)"})),
            (503, json!({"error": "starting"})),
            (404, Value::Null),
            (401, json!({"error": "ts_ms is outside the allowed clock skew"})),
            (404, json!({"error": "unknown task"})),
        ])
        .await;
        let claims = Mutex::new(Claims::default());
        for n in 1..=9 {
            let task = claimed(&format!("rt-{n}"), &format!("claim-{n}"), Some(20_000));
            locked(&claims).take_in(&task, tokio::time::Instant::now());
        }
        assert_eq!(may_start(&client, &claims, "rt-1").await, Ok(()));
        let why = may_start(&client, &claims, "rt-2").await.unwrap_err();
        assert!(why.contains("ended"), "{why}");
        let why = may_start(&client, &claims, "rt-3").await.unwrap_err();
        assert!(why.contains("deadline has passed at the control plane"), "{why}");
        let why = may_start(&client, &claims, "rt-4").await.unwrap_err();
        assert!(why.contains("revoked"), "{why}");
        assert_eq!(
            may_start(&client, &claims, "rt-5").await,
            Ok(()),
            "it could not be asked (503): it runs, as before"
        );
        assert_eq!(
            may_start(&client, &claims, "rt-6").await,
            Ok(()),
            "an older control plane without the route: it runs, as before"
        );
        assert_eq!(
            may_start(&client, &claims, "rt-7").await,
            Ok(()),
            "a refusal of the gate that is not about the claim (401): it runs, as before"
        );
        let why = may_start(&client, &claims, "rt-8").await.unwrap_err();
        assert!(why.contains("unknown task"), "{why}");
        // Nobody listens at the control plane's address (port 1, which no test binds): it
        // runs, as before.
        let nobody = Client::with_key("http://127.0.0.1:1", "noetl", InstanceKey::generate());
        assert_eq!(may_start(&nobody, &claims, "rt-9").await, Ok(()));
        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 8, "one question for each task that could be asked about");
        assert!(seen.iter().all(|(route, _)| route == "/api/instances/tasks/renew"));
        assert_eq!(seen[1].1, json!({"task_id": "rt-2", "claim_id": "claim-2"}));
        let c = locked(&claims);
        for task_id in ["rt-2", "rt-3", "rt-4", "rt-8"] {
            assert!(!c.held.contains_key(task_id), "{task_id} is not run and is let go");
        }
        for task_id in ["rt-1", "rt-5", "rt-6", "rt-7", "rt-9"] {
            assert!(c.held[task_id].started, "{task_id} runs");
        }
    }

    #[tokio::test]
    async fn an_answer_that_is_not_about_the_claim_does_not_end_the_renewals() {
        let (client, seen) = control_plane(vec![
            (401, json!({"error": "ts_ms is outside the allowed clock skew"})),
            (200, json!({"task_id": "rt-1", "renewed": true, "lease_ms": 6_000})),
        ])
        .await;
        let claims = Arc::new(Mutex::new(Claims::default()));
        // A lease of 6 s is renewed every 2 s; a failed renewal is tried again after the floor.
        assert!(take_in(&client, &claims, &claimed("rt-1", "claim-1", Some(6_000))));
        let renewer = tokio::spawn(renew_forever(client.clone(), claims.clone()));
        // The calls come about 2 s and 4 s in; a third would come about 6 s in. However slow
        // the host is, stop as soon as the second answer is taken in.
        for _ in 0..3_000 {
            if seen.lock().unwrap().len() >= 2 && locked(&claims).held["rt-1"].failed == 0 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        renewer.abort();
        assert_eq!(
            seen.lock().unwrap().len(),
            2,
            "refused by the gate, then tried again and renewed"
        );
        let c = locked(&claims);
        assert!(c.held["rt-1"].gone.is_none(), "the claim is not called gone");
        assert!(c.held["rt-1"].renew_at.is_some(), "and is renewed on");
        assert_eq!(c.held["rt-1"].failed, 0);
    }

    #[tokio::test]
    async fn an_older_control_plane_without_the_route_ends_the_renewals() {
        let (client, seen) = control_plane(vec![(404, Value::Null)]).await;
        let claims = Arc::new(Mutex::new(Claims::default()));
        assert!(take_in(&client, &claims, &claimed("rt-1", "claim-1", Some(6_000))));
        assert!(take_in(&client, &claims, &claimed("rt-2", "claim-2", Some(6_000))));
        tokio::time::timeout(Duration::from_secs(10), renew_forever(client.clone(), claims.clone()))
            .await
            .expect("it returns at the first 404 with no error body");
        assert_eq!(seen.lock().unwrap().len(), 1);
    }

    pub(crate) const HELLO: &str = r#"
apiVersion: noetl.io/v2
kind: Playbook
metadata: { name: hello }
workload: { who: nobody }
workflow:
  - step: start
    next: [ { step: greet } ]
  - step: greet
    tool: { kind: shell, cmds: [ 'echo "hello {{ workload.who }}"' ] }
"#;

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_task_runs_the_local_copy_with_its_payload_and_honours_the_pin() {
        // Runs a playbook: serialized with every test that registers values.
        let _scrub = crate::test_env::EnvScope::set(&[]);
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("edge")).unwrap();
        std::fs::write(dir.path().join("edge/hello.yaml"), HELLO).unwrap();
        let offer = vec!["edge/*".to_string()];
        let task = json!({"playbook": {"path": "edge/hello"}, "payload": {"who": "peer"}});
        let v = run_task(&task, dir.path(), &offer).unwrap();
        assert_eq!(v["status"], "ok");
        assert!(v["final_result"].to_string().contains("hello peer"), "{v}");

        let pinned = identity::to_hex(&Sha256::digest(HELLO.as_bytes()));
        let task = json!({"playbook": {"path": "edge/hello", "sha256": pinned}, "payload": {}});
        assert!(run_task(&task, dir.path(), &offer).is_ok());
        let task = json!({"playbook": {"path": "edge/hello", "sha256": "0".repeat(64)}, "payload": {}});
        assert!(run_task(&task, dir.path(), &offer).unwrap_err().contains("pinned"));
        let task = json!({"playbook": {"path": "core/hello"}, "payload": {}});
        assert!(run_task(&task, dir.path(), &offer)
            .unwrap_err()
            .contains("does not offer"));
    }
}
