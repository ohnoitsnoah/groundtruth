//! One JSON POST with the retry and timeout rules every provider shares.

use anyhow::{Context, Result, bail};
use serde_json::Value;
use std::time::Duration;

/// Overload errors (429/5xx) are usually brief, so back off and retry before giving up.
const RETRY_DELAYS_SECS: [u64; 3] = [1, 2, 4];
/// Without a timeout a dead connection leaves the lab partner spinning forever.
/// Cloud providers answer well inside this.
pub const CLOUD_TIMEOUT: Duration = Duration::from_secs(45);
/// Local models on a laptop CPU can take minutes: the first question also loads the model
/// into memory, and reading the system prompt and board alone can take a minute or more.
pub const LOCAL_TIMEOUT: Duration = Duration::from_secs(300);
/// Quick checks such as "is this key valid?" or "which models are there?".
const CHECK_TIMEOUT: Duration = Duration::from_secs(15);

/// The provider took longer than the timeout. A type of its own so callers can add advice.
#[derive(Debug)]
pub struct TimedOut {
    pub who: String,
    pub secs: u64,
}

impl std::fmt::Display for TimedOut {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} didn't answer within {} seconds", self.who, self.secs)
    }
}

impl std::error::Error for TimedOut {}

/// Turns ureq's own timeout error ("timeout: global") into a `TimedOut` that names the
/// provider, and adds `doing` as context to any other error.
fn named<T>(r: std::result::Result<T, ureq::Error>, who: &str, timeout: Duration, doing: &str) -> Result<T> {
    match r {
        Err(ureq::Error::Timeout(_)) => Err(TimedOut { who: who.to_string(), secs: timeout.as_secs() }.into()),
        r => r.with_context(|| format!("{doing} {who}")),
    }
}

/// POSTs `body` to `url` and returns the parsed JSON of a 2xx reply. `who` names the
/// provider in errors; `error_message` pulls the provider's error text out of a failed reply.
/// `timeout` covers the whole call, including the time the model takes to answer.
pub fn post_json(who: &str, url: &str, headers: &[(&str, &str)], body: &Value, timeout: Duration, error_message: fn(&Value) -> Option<&str>) -> Result<Value> {
    let mut attempt = 0;
    loop {
        let mut req = ureq::post(url);
        for (k, v) in headers {
            req = req.header(*k, *v);
        }
        let sent = req.config().http_status_as_error(false).timeout_global(Some(timeout)).build().send_json(body);
        let mut resp = named(sent, who, timeout, "calling")?;
        let status = resp.status();
        // Read as text first: 5xx errors are often HTML, and must still reach the retry below.
        let raw = named(resp.body_mut().read_to_string(), who, timeout, "reading the response from")?;
        let reply: Value = serde_json::from_str(&raw).unwrap_or(Value::Null);
        if status.is_success() {
            if reply.is_null() {
                bail!("{who} returned something that isn't JSON: {raw}");
            }
            return Ok(reply);
        }
        let transient = matches!(status.as_u16(), 429 | 500 | 503 | 504);
        if transient && attempt < RETRY_DELAYS_SECS.len() {
            std::thread::sleep(Duration::from_secs(RETRY_DELAYS_SECS[attempt]));
            attempt += 1;
            continue;
        }
        let msg = error_message(&reply).unwrap_or("unknown error");
        bail!("{who} returned {status} after {} attempt(s): {msg}", attempt + 1);
    }
}

/// GETs `url` once (no retries) and returns the parsed JSON of a 2xx reply. Used for
/// quick checks such as "is this key valid?", where a fast answer beats a retry.
pub fn get_json(who: &str, url: &str, headers: &[(&str, &str)], error_message: fn(&Value) -> Option<&str>) -> Result<Value> {
    let mut req = ureq::get(url);
    for (k, v) in headers {
        req = req.header(*k, *v);
    }
    let sent = req.config().http_status_as_error(false).timeout_global(Some(CHECK_TIMEOUT)).build().call();
    let mut resp = named(sent, who, CHECK_TIMEOUT, "calling")?;
    let status = resp.status();
    let raw = named(resp.body_mut().read_to_string(), who, CHECK_TIMEOUT, "reading the response from")?;
    let reply: Value = serde_json::from_str(&raw).unwrap_or(Value::Null);
    if !status.is_success() {
        let msg = error_message(&reply).unwrap_or("unknown error");
        bail!("{who} returned {status}: {msg}");
    }
    Ok(reply)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A server that accepts the request but never answers gives a `TimedOut` error, not a hang.
    #[test]
    fn slow_server_times_out() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/v1/chat/completions", listener.local_addr().unwrap());
        let _hold = std::thread::spawn(move || {
            let conn = listener.accept();
            std::thread::sleep(Duration::from_secs(5));
            drop(conn);
        });
        let err = post_json("The local model", &url, &[], &serde_json::json!({}), Duration::from_secs(1), |_| None).unwrap_err();
        let t = err.downcast_ref::<TimedOut>().expect("a TimedOut error");
        assert_eq!(t.secs, 1);
        assert_eq!(err.to_string(), "The local model didn't answer within 1 seconds");
    }

    /// The model list check times out the same way, without ureq's raw "timeout: global".
    #[test]
    fn slow_get_times_out_with_a_readable_error() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/v1/models", listener.local_addr().unwrap());
        let _hold = std::thread::spawn(move || {
            let conn = listener.accept();
            std::thread::sleep(Duration::from_secs(20));
            drop(conn);
        });
        let err = get_json("The local model server", &url, &[], |_| None).unwrap_err();
        assert!(err.downcast_ref::<TimedOut>().is_some(), "{err:#}");
        assert!(!format!("{err:#}").contains("timeout: global"));
    }
}
