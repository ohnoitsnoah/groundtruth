//! Local model provider: any OpenAI-compatible server on this computer or the lab network,
//! such as Ollama (`http://localhost:11434/v1`) or LM Studio (`http://localhost:1234/v1`).

use super::prompt::{REPLY_SCHEMA, SYSTEM, user_turn};
use super::{Provider, Reply, Turn, http, parse_reply};
use anyhow::{Result, anyhow, bail};
use serde_json::{Value, json};

pub const DEFAULT_URL: &str = "http://localhost:11434/v1";

pub struct Local {
    /// Base URL ending in `/v1`.
    pub url: String,
    /// Optional; Ollama needs none, LM Studio and others can require one.
    pub api_key: Option<String>,
    pub model: String,
}

fn error_message(r: &Value) -> Option<&str> {
    r["error"]["message"].as_str().or(r["error"].as_str())
}

/// The JSON part of a local model's reply. Thinking models (Qwen, DeepSeek-R1) may put their
/// reasoning in `<think>…</think>` before the answer on servers that don't split it out, and
/// some small models wrap the JSON in a code fence despite the schema.
fn clean_reply(text: &str) -> String {
    let mut text = text.trim();
    if let Some(end) = text.rfind("</think>") {
        text = &text[end + "</think>".len()..];
    } else if text.starts_with("<think>") {
        // Cut off mid-thought: there is no answer to read.
        return String::new();
    }
    text.trim().trim_start_matches("```json").trim_start_matches("```").trim_end_matches("```").trim().to_string()
}

impl Local {
    fn endpoint(&self, path: &str) -> String {
        format!("{}/{path}", self.url.trim().trim_end_matches('/'))
    }

    fn auth(&self) -> Option<String> {
        self.api_key.as_ref().map(|k| format!("Bearer {k}"))
    }

    /// The chat-completions body: system prompt, history, this turn, and the reply schema.
    pub fn body(&self, history: &[Turn], context: &str, question: &str) -> Result<Value> {
        let mut messages = vec![json!({ "role": "system", "content": SYSTEM })];
        for t in history {
            messages.push(json!({ "role": "user", "content": t.user }));
            messages.push(json!({ "role": "assistant", "content": t.model }));
        }
        messages.push(json!({ "role": "user", "content": user_turn(context, question) }));
        Ok(json!({
            "model": self.model,
            "messages": messages,
            "response_format": {
                "type": "json_schema",
                "json_schema": { "name": "lab_partner_reply", "schema": serde_json::from_str::<Value>(REPLY_SCHEMA)? }
            },
            "temperature": 0.4,
            "stream": false,
            // Thinking first (Qwen's default) can add minutes on a laptop CPU, and the reply
            // schema already asks for the answer directly. Ollama reads "none" as thinking off.
            "reasoning_effort": "none",
            // Ollama extension: keep the model in memory between questions (the default is
            // 5 minutes), so a later question doesn't wait for it to load again.
            "keep_alive": "30m",
        }))
    }

    pub fn parse(response: &Value) -> Result<Reply> {
        let text = response["choices"][0]["message"]["content"]
            .as_str()
            .ok_or_else(|| anyhow!("the local model's response had no text: {response}"))?;
        parse_reply("The local model", &clean_reply(text))
    }

    /// Model ids the server has downloaded and can run.
    pub fn models(&self) -> Result<Vec<String>> {
        let auth = self.auth();
        let headers: Vec<(&str, &str)> = auth.iter().map(|a| ("Authorization", a.as_str())).collect();
        let r = http::get_json("The local model server", &self.endpoint("models"), &headers, error_message).map_err(|e| {
            anyhow!("{e:#}. Is Ollama or LM Studio running at {}?", self.url.trim())
        })?;
        let mut ids: Vec<String> = r["data"].as_array().into_iter().flatten().filter_map(|m| m["id"].as_str().map(String::from)).collect();
        ids.sort();
        Ok(ids)
    }
}

impl Provider for Local {
    fn ask(&self, history: &[Turn], context: &str, question: &str) -> Result<Reply> {
        let body = self.body(history, context, question)?;
        let auth = self.auth();
        let headers: Vec<(&str, &str)> = auth.iter().map(|a| ("Authorization", a.as_str())).collect();
        let url = self.endpoint("chat/completions");
        let mut response = http::post_json("The local model", &url, &headers, &body, http::LOCAL_TIMEOUT, error_message);
        if response.as_ref().is_err_and(|e| format!("{e:#}").contains("reasoning_effort")) {
            // A server that doesn't know the field and refuses it: ask again without it.
            let mut body = body.clone();
            body.as_object_mut().map(|b| b.remove("reasoning_effort"));
            response = http::post_json("The local model", &url, &headers, &body, http::LOCAL_TIMEOUT, error_message);
        }
        let response = response
            .map_err(|e| match e.downcast_ref::<http::TimedOut>() {
                Some(t) => anyhow!("{t}. The first question also loads the model into memory, so try again, or pick a smaller model (for example qwen3:4b or qwen3:1.7b)."),
                None => e,
            })?;
        Self::parse(&response)
    }

    fn check(&self) -> Result<()> {
        let models = self.models()?;
        if !models.contains(&self.model) {
            bail!("The server is running but doesn't have {}. It has: {}.", self.model, if models.is_empty() { "no models".into() } else { models.join(", ") });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn local() -> Local {
        Local { url: "http://localhost:11434/v1/".into(), api_key: None, model: "llama3.2".into() }
    }

    #[test]
    fn body_is_openai_chat_with_schema() {
        let l = local();
        assert_eq!(l.endpoint("models"), "http://localhost:11434/v1/models");
        let body = l.body(&[Turn { user: "hi".into(), model: "hello".into() }], "CIRCUIT: x", "why?").unwrap();
        assert_eq!(body["messages"][0]["role"], "system");
        assert_eq!(body["messages"][2]["role"], "assistant");
        assert_eq!(body["messages"][3]["content"], "<board>\nCIRCUIT: x\n</board>\n\nwhy?");
        assert_eq!(body["response_format"]["json_schema"]["schema"]["required"][0], "message");
        assert_eq!(body["reasoning_effort"], "none");
    }

    #[test]
    fn parses_replies_with_and_without_code_fences() {
        let wrap = |t: &str| json!({ "choices": [{ "message": { "role": "assistant", "content": t } }] });
        let plain = r#"{"message": "Looks good.", "issues": [], "ideas": []}"#;
        assert_eq!(Local::parse(&wrap(plain)).unwrap().message, "Looks good.");
        assert_eq!(Local::parse(&wrap(&format!("```json\n{plain}\n```"))).unwrap().message, "Looks good.");
        assert!(Local::parse(&json!({ "choices": [] })).is_err());
    }

    #[test]
    fn strips_thinking_before_the_answer() {
        let wrap = |t: &str| json!({ "choices": [{ "message": { "role": "assistant", "content": t } }] });
        let plain = r#"{"message": "Looks good.", "issues": [], "ideas": []}"#;
        let thought = format!("<think>\nThe LED is in row 11, R1 ends in row 10... {{not json}}\n</think>\n\n{plain}");
        assert_eq!(Local::parse(&wrap(&thought)).unwrap().message, "Looks good.");
        assert_eq!(Local::parse(&wrap(&format!("<think></think>```json\n{plain}\n```"))).unwrap().message, "Looks good.");
        assert!(Local::parse(&wrap("<think>still thinking when it ran out of room")).is_err());
    }

    /// A tiny OpenAI-compatible server on a random port that answers `/models` and
    /// `/chat/completions` once each, recording the requests it got.
    fn fake_server() -> (String, std::thread::JoinHandle<Vec<String>>) {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/v1", listener.local_addr().unwrap());
        let handle = std::thread::spawn(move || {
            let mut seen = Vec::new();
            for stream in listener.incoming().take(2) {
                let mut stream = stream.unwrap();
                let mut buf = vec![0u8; 1 << 20];
                let mut req = String::new();
                // Read until the whole body (per Content-Length) has arrived.
                loop {
                    let n = stream.read(&mut buf).unwrap();
                    req.push_str(&String::from_utf8_lossy(&buf[..n]));
                    let Some(end) = req.find("\r\n\r\n") else { continue };
                    let len = req.lines().find_map(|l| l.to_ascii_lowercase().strip_prefix("content-length:").map(|v| v.trim().parse::<usize>().unwrap())).unwrap_or(0);
                    if req.len() >= end + 4 + len {
                        break;
                    }
                }
                let body = if req.starts_with("GET /v1/models") {
                    r#"{"object":"list","data":[{"id":"llama3.2","object":"model"},{"id":"qwen3:8b","object":"model"}]}"#.to_string()
                } else {
                    let content = r#"{\"message\": \"R1 and the LED are in different rows.\", \"issues\": [], \"ideas\": []}"#;
                    format!(r#"{{"choices":[{{"index":0,"message":{{"role":"assistant","content":"{content}"}}}}]}}"#)
                };
                write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
                seen.push(req);
            }
            seen
        });
        (url, handle)
    }

    /// The whole round trip over real HTTP: list models, then ask, with the key sent as a bearer token.
    #[test]
    fn round_trip_against_a_fake_server() {
        let (url, server) = fake_server();
        let l = Local { url, api_key: Some("lm-studio-token".into()), model: "llama3.2".into() };
        assert_eq!(l.models().unwrap(), ["llama3.2", "qwen3:8b"]);
        let reply = l.ask(&[], "CIRCUIT: x", "why?").unwrap();
        assert_eq!(reply.message, "R1 and the LED are in different rows.");
        let seen = server.join().unwrap();
        assert!(seen[1].starts_with("POST /v1/chat/completions"));
        assert!(seen[1].to_ascii_lowercase().contains("authorization: bearer lm-studio-token"));
        assert!(seen[1].contains("\"json_schema\""));
    }

    /// A server that isn't running gives an error that says what to start.
    #[test]
    fn missing_server_says_what_to_start() {
        let l = Local { url: "http://127.0.0.1:9/v1".into(), ..local() };
        let e = format!("{:#}", l.models().unwrap_err());
        assert!(e.contains("Is Ollama or LM Studio running"), "{e}");
    }

    /// A strict server that refuses `reasoning_effort` still gets an answer, asked again without it.
    #[test]
    fn retries_without_reasoning_effort_when_refused() {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/v1", listener.local_addr().unwrap());
        let server = std::thread::spawn(move || {
            let mut saw = Vec::new();
            for _ in 0..2 {
                let (mut conn, _) = listener.accept().unwrap();
                let mut req = Vec::new();
                let mut buf = [0u8; 65536];
                // Read headers and the whole body (Content-Length) of one request.
                loop {
                    let n = conn.read(&mut buf).unwrap();
                    req.extend_from_slice(&buf[..n]);
                    let text = String::from_utf8_lossy(&req);
                    if let Some(h) = text.find("\r\n\r\n") {
                        let len = text[..h].lines().find_map(|l| l.to_ascii_lowercase().strip_prefix("content-length:").map(|v| v.trim().parse::<usize>().unwrap())).unwrap_or(0);
                        if req.len() >= h + 4 + len {
                            break;
                        }
                    }
                }
                let refused = String::from_utf8_lossy(&req).contains("reasoning_effort");
                saw.push(refused);
                let (status, body) = if refused {
                    ("400 Bad Request", r#"{"error":{"message":"Unrecognized request argument supplied: reasoning_effort"}}"#.to_string())
                } else {
                    ("200 OK", json!({ "choices": [{ "message": { "content": r#"{"message": "Hi.", "issues": [], "ideas": []}"# } }] }).to_string())
                };
                write!(conn, "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
            }
            saw
        });
        let l = Local { url, api_key: None, model: "m".into() };
        assert_eq!(l.ask(&[], "CIRCUIT: x", "hi?").unwrap().message, "Hi.");
        assert_eq!(server.join().unwrap(), vec![true, false]);
    }
}
