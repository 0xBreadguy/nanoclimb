use std::{fmt, time::Instant};

use serde::{Deserialize, Deserializer, Serialize, Serializer, de};
use serde_json::Value;

use crate::error::{Error, Result};

pub const NANO_USD_PER_USD: u64 = 1_000_000_000;
const OPENAI_LONG_CONTEXT_TOKENS: u64 = 272_000;
const HAIKU_55_LONG_CONTEXT_TOKENS: u64 = 100_000;
const DEFAULT_CONTEXT_WINDOW_TOKENS: u64 = 200_000;
const SNIPPET_CMD_MAX: usize = 280;
const SNIPPET_NOTE_MAX: usize = 220;
const SNIPPET_OUT_MAX: usize = 220;

#[derive(Clone, Copy, Debug, Default, Eq, Ord, PartialEq, PartialOrd)]
pub struct NanoUsd(u64);

impl NanoUsd {
    pub const ZERO: Self = Self(0);

    pub const fn from_nano(nano_usd: u64) -> Self {
        Self(nano_usd)
    }

    pub const fn nano(self) -> u64 {
        self.0
    }

    pub const fn is_zero(self) -> bool {
        self.0 == 0
    }

    #[must_use]
    pub const fn saturating_add(self, other: Self) -> Self {
        Self(self.0.saturating_add(other.0))
    }

    #[must_use]
    pub const fn saturating_sub(self, other: Self) -> Self {
        Self(self.0.saturating_sub(other.0))
    }

    pub fn from_f64_usd(usd: f64) -> Option<Self> {
        if !usd.is_finite() || usd < 0.0 {
            return None;
        }
        let scaled = usd * 1_000_000_000.0;
        if scaled > 1.8e19 {
            return None;
        }
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "checked finite non-negative range below u64::MAX"
        )]
        Some(Self(scaled.round() as u64))
    }

    /// Parses a non-negative decimal USD string (with optional leading `$`) into nano-USD.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Usage`] if `value` is empty, has non-digit characters, exceeds nine
    /// fractional digits, or overflows `u64` nano-USD.
    pub fn parse_decimal(value: &str) -> Result<Self> {
        let trimmed = value.trim().strip_prefix('$').unwrap_or(value.trim());
        if trimmed.is_empty() {
            return Err(Error::Usage("USD amount must not be empty".to_owned()));
        }
        let (whole, fractional) = trimmed.split_once('.').unwrap_or((trimmed, ""));
        if whole.is_empty()
            || !whole.bytes().all(|byte| byte.is_ascii_digit())
            || !fractional.bytes().all(|byte| byte.is_ascii_digit())
        {
            return Err(Error::Usage(format!("invalid USD amount: {value}")));
        }
        if fractional.len() > 9 {
            return Err(Error::Usage(format!(
                "USD amount has more than 9 decimal places: {value}"
            )));
        }
        let digits = u32::try_from(fractional.len())
            .map_err(|_| Error::Usage("USD fractional digits overflow".to_owned()))?;
        let whole_num = whole
            .parse::<u64>()
            .map_err(|_| Error::Usage(format!("USD amount is too large: {value}")))?;
        let frac_num = parse_fractional_nano(fractional, digits, value)?;
        let total = whole_num
            .checked_mul(NANO_USD_PER_USD)
            .and_then(|base| base.checked_add(frac_num))
            .ok_or_else(|| Error::Usage(format!("USD amount overflows u64: {value}")))?;
        Ok(Self(total))
    }

    pub fn decimal(self) -> String {
        let whole = self.0 / NANO_USD_PER_USD;
        let fractional = self.0 % NANO_USD_PER_USD;
        if fractional == 0 {
            return whole.to_string();
        }
        let padded = format!("{fractional:09}");
        format!("{whole}.{}", padded.trim_end_matches('0'))
    }

    pub fn display_cents(self) -> String {
        let cents = (self.0.saturating_add(5_000_000)) / 10_000_000;
        format!("${}.{:02}", cents / 100, cents % 100)
    }
}

fn parse_fractional_nano(fractional: &str, digits: u32, raw: &str) -> Result<u64> {
    assert!(digits <= 9);
    if fractional.is_empty() {
        return Ok(0);
    }
    let scale = 10_u64.pow(9_u32.saturating_sub(digits));
    fractional
        .parse::<u64>()
        .ok()
        .and_then(|parsed| parsed.checked_mul(scale))
        .ok_or_else(|| Error::Usage(format!("USD amount is too large: {raw}")))
}

impl fmt::Display for NanoUsd {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "${}", self.decimal())
    }
}

impl Serialize for NanoUsd {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.decimal())
    }
}

impl<'de> Deserialize<'de> for NanoUsd {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let raw = String::deserialize(deserializer)?;
        Self::parse_decimal(&raw).map_err(de::Error::custom)
    }
}

#[derive(Clone, Debug)]
pub struct StepDigest {
    pub call_id: String,
    pub note: String,
    pub tool: String,
    pub command_summary: String,
    pub output_summary: String,
    pub is_code_write: bool,
    pub at_secs: f64,
    pub duration_secs: Option<f64>,
}

#[derive(Clone, Copy)]
struct TokenRates {
    input: u64,
    cached_input: u64,
    cache_write: u64,
    output: u64,
}

#[derive(Clone, Debug)]
struct PendingExec {
    call_id: String,
    note: String,
    code_summary: String,
    at_secs: f64,
}

#[derive(Clone, Debug, Default)]
pub struct TurnTelemetry {
    started_at: Option<Instant>,
    telemetry_top_ns: u64,
    top_batch_max_end_ns: u64,
    in_exec_max_child_end_ns: u64,
    active_top_calls: Vec<String>,
    active_exec_id: Option<String>,
    session_id: Option<String>,
    observed_model: Option<String>,
    last_cache_ttl_1h: bool,
    estimated_calls_cost: NanoUsd,
    reported_turn_cost: Option<NanoUsd>,
    live_context_tokens: u64,
    model_calls: u32,
    tool_calls: u32,
    assistant_text: String,
    pending_delta: String,
    pending_note: String,
    pending_exec: Option<PendingExec>,
    steps: Vec<StepDigest>,
    terminal_status: Option<String>,
    run_error: Option<String>,
}

impl TurnTelemetry {
    pub const fn new() -> Self {
        Self {
            started_at: None,
            telemetry_top_ns: 0,
            top_batch_max_end_ns: 0,
            in_exec_max_child_end_ns: 0,
            active_top_calls: Vec::new(),
            active_exec_id: None,
            session_id: None,
            observed_model: None,
            last_cache_ttl_1h: false,
            estimated_calls_cost: NanoUsd::ZERO,
            reported_turn_cost: None,
            live_context_tokens: 0,
            model_calls: 0,
            tool_calls: 0,
            assistant_text: String::new(),
            pending_delta: String::new(),
            pending_note: String::new(),
            pending_exec: None,
            steps: Vec::new(),
            terminal_status: None,
            run_error: None,
        }
    }

    pub fn session_id(&self) -> Option<&str> {
        self.session_id.as_deref()
    }

    pub fn observed_model(&self) -> Option<&str> {
        self.observed_model.as_deref()
    }

    pub const fn cost(&self) -> NanoUsd {
        match self.reported_turn_cost {
            Some(reported) => reported,
            None => self.estimated_calls_cost,
        }
    }

    pub const fn live_context_tokens(&self) -> u64 {
        self.live_context_tokens
    }

    pub const fn model_calls(&self) -> u32 {
        self.model_calls
    }

    pub const fn tool_calls(&self) -> u32 {
        self.tool_calls
    }

    pub fn steps(&self) -> &[StepDigest] {
        &self.steps
    }

    pub fn assistant_text(&self) -> &str {
        &self.assistant_text
    }

    pub fn terminal_status(&self) -> Option<&str> {
        self.terminal_status.as_deref()
    }

    pub fn run_error(&self) -> Option<&str> {
        self.run_error.as_deref()
    }

    pub fn telemetry_elapsed_secs(&self) -> f64 {
        let inflight_span = self.top_batch_max_end_ns.max(self.in_exec_max_child_end_ns);
        let total_ns = self.telemetry_top_ns.saturating_add(inflight_span);
        #[expect(
            clippy::cast_precision_loss,
            reason = "nanoseconds converted to f64 seconds for wall-clock telemetry"
        )]
        let secs = (total_ns as f64) * 1e-9;
        secs
    }

    fn flush_inflight_tool_spans(&mut self) {
        let span = self.top_batch_max_end_ns.max(self.in_exec_max_child_end_ns);
        if span > 0 {
            self.telemetry_top_ns = self.telemetry_top_ns.saturating_add(span);
            self.top_batch_max_end_ns = 0;
            self.in_exec_max_child_end_ns = 0;
        }
        self.active_top_calls.clear();
        self.active_exec_id = None;
    }

    pub fn elapsed_secs(&self) -> f64 {
        let wall = self.started_at.map_or(0.0, |t0| t0.elapsed().as_secs_f64());
        wall.max(self.telemetry_elapsed_secs())
    }

    pub fn observe_json_line(&mut self, line: &str) {
        if self.started_at.is_none() {
            self.started_at = Some(Instant::now());
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return;
        }
        let Ok(event) = serde_json::from_str::<Value>(trimmed) else {
            return;
        };
        let Some(kind) = event.get("type").and_then(Value::as_str) else {
            return;
        };
        let payload = event.get("payload").unwrap_or(&Value::Null);
        self.apply_event(kind, payload);
    }

    fn apply_event(&mut self, kind: &str, payload: &Value) {
        match kind {
            "input.accepted" => {
                if self.session_id.is_none() {
                    self.session_id = payload
                        .get("session_id")
                        .and_then(Value::as_str)
                        .filter(|id| !id.is_empty())
                        .map(str::to_owned);
                }
            }
            "reasoning.summary.delta" => {
                if let Some(text) = payload.get("text").and_then(Value::as_str)
                    && !text.is_empty()
                    && self.pending_note.len() < SNIPPET_NOTE_MAX * 2
                {
                    self.pending_note.push_str(text);
                }
            }
            "assistant.delta" => {
                if let Some(text) = payload.get("text").and_then(Value::as_str)
                    && !text.is_empty()
                {
                    self.pending_delta.push_str(text);
                    if self.pending_note.len() < SNIPPET_NOTE_MAX * 2 {
                        self.pending_note.push_str(text);
                    }
                }
            }
            "assistant.message" => {
                self.pending_delta.clear();
                if let Some(text) = payload.get("text").and_then(Value::as_str)
                    && !text.is_empty()
                {
                    if !self.assistant_text.is_empty() {
                        self.assistant_text.push('\n');
                    }
                    self.assistant_text.push_str(text);
                    self.pending_note = sanitize_snippet(text, SNIPPET_NOTE_MAX);
                }
            }
            "tool.call" => {
                self.record_tool_call(payload);
            }
            "tool.result" => {
                self.record_tool_result(payload);
            }
            "model.call.started" => {
                self.flush_inflight_tool_spans();
                self.last_cache_ttl_1h =
                    payload.get("cache_ttl").and_then(Value::as_str) == Some("1h");
            }
            "model.call.completed" => {
                self.flush_inflight_tool_spans();
                let call_dur_ns = payload
                    .get("duration_ns")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                self.telemetry_top_ns = self.telemetry_top_ns.saturating_add(call_dur_ns);
                if !self.pending_delta.is_empty() {
                    let delta = std::mem::take(&mut self.pending_delta);
                    if !self.assistant_text.is_empty() {
                        self.assistant_text.push('\n');
                    }
                    self.assistant_text.push_str(&delta);
                }
                self.model_calls = self.model_calls.saturating_add(1);
                if self.observed_model.is_none()
                    && let Some(model) = payload
                        .get("model")
                        .and_then(Value::as_str)
                        .filter(|m| !m.is_empty())
                {
                    self.observed_model = Some(model.to_owned());
                }
                let ctx_tokens = extract_live_context_tokens(payload);
                if ctx_tokens > 0 {
                    self.live_context_tokens = ctx_tokens;
                }
                let step_cost = estimate_model_call_cost(payload, self.last_cache_ttl_1h);
                self.estimated_calls_cost = self.estimated_calls_cost.saturating_add(step_cost);
            }
            "run.error" => {
                if payload.get("observational") != Some(&Value::Bool(true)) {
                    self.run_error = payload
                        .get("message")
                        .or_else(|| payload.get("error"))
                        .and_then(Value::as_str)
                        .map(str::to_owned);
                }
            }
            "run.completed" | "run.failed" => self.observe_terminal(kind, payload),
            _ => {}
        }
    }

    fn record_tool_call(&mut self, payload: &Value) {
        let call_id = payload
            .get("call_id")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        let tool = payload
            .get("tool")
            .and_then(Value::as_str)
            .unwrap_or("Tool")
            .to_owned();
        let args = payload.get("arguments").unwrap_or(&Value::Null);

        let at_secs = self.elapsed_secs();
        let is_child_call = payload
            .get("parent_call_id")
            .is_some_and(|val| !val.is_null())
            || self.active_exec_id.as_ref().is_some_and(|eid| {
                call_id.starts_with(eid) && call_id.as_bytes().get(eid.len()) == Some(&b'/')
            });

        // In nanocode Code Mode, outer `exec` tool calls wrap inner `tools.Bash` / `tools.Write`
        // calls whose `call_id` begins with `<exec_call_id>/`. Defer recording `exec` so we do not
        // double-count steps or steal `pending_note` from the real inner tool call; if `exec`
        // completes without inner tool calls (pure JS computation), `record_tool_result` flushes it.
        if tool == "exec" && args.get("code").is_some() && !call_id.is_empty() {
            if let Some(prev) = self.pending_exec.take() {
                self.tool_calls = self.tool_calls.saturating_add(1);
                self.steps.push(StepDigest {
                    call_id: prev.call_id,
                    note: prev.note,
                    tool: "exec".to_owned(),
                    command_summary: prev.code_summary,
                    output_summary: String::new(),
                    is_code_write: false,
                    at_secs: prev.at_secs,
                    duration_secs: None,
                });
            }
            self.active_exec_id = Some(call_id.clone());
            self.active_top_calls.push(call_id.clone());
            let code_raw = args
                .get("code")
                .and_then(Value::as_str)
                .map_or_else(|| args.to_string(), str::to_owned);
            let note = sanitize_snippet(&self.pending_note, SNIPPET_NOTE_MAX);
            self.pending_note.clear();
            self.pending_exec = Some(PendingExec {
                call_id,
                note,
                code_summary: sanitize_snippet(&code_raw, SNIPPET_CMD_MAX),
                at_secs,
            });
            return;
        }

        if !is_child_call && !call_id.is_empty() {
            self.active_top_calls.push(call_id.clone());
        }

        let inherited_note = if let Some(ref outer) = self.pending_exec
            && call_id.starts_with(&outer.call_id)
            && call_id.as_bytes().get(outer.call_id.len()) == Some(&b'/')
        {
            self.pending_exec.take().map(|p| p.note).unwrap_or_default()
        } else {
            String::new()
        };

        let (cmd_raw, is_write) = summarize_tool_arguments(&tool, args);
        let note = if self.pending_note.is_empty() {
            inherited_note
        } else {
            let n = sanitize_snippet(&self.pending_note, SNIPPET_NOTE_MAX);
            self.pending_note.clear();
            n
        };
        self.tool_calls = self.tool_calls.saturating_add(1);
        self.steps.push(StepDigest {
            call_id,
            note,
            tool,
            command_summary: sanitize_snippet(&cmd_raw, SNIPPET_CMD_MAX),
            output_summary: String::new(),
            is_code_write: is_write,
            at_secs,
            duration_secs: None,
        });
    }

    fn record_tool_result(&mut self, payload: &Value) {
        let Some(call_id) = payload.get("call_id").and_then(Value::as_str) else {
            return;
        };
        let dur_ns = payload.get("duration_ns").and_then(Value::as_u64);
        let started_after_ns = payload
            .get("started_after_ns")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let is_child = payload
            .get("parent_call_id")
            .is_some_and(|val| !val.is_null())
            || self.active_exec_id.as_ref().is_some_and(|eid| {
                call_id.starts_with(eid) && call_id.as_bytes().get(eid.len()) == Some(&b'/')
            });
        if is_child {
            let child_end = started_after_ns.saturating_add(dur_ns.unwrap_or(0));
            if child_end > self.in_exec_max_child_end_ns {
                self.in_exec_max_child_end_ns = child_end;
            }
        } else {
            let top_end = started_after_ns.saturating_add(dur_ns.unwrap_or(0));
            if top_end > self.top_batch_max_end_ns {
                self.top_batch_max_end_ns = top_end;
            }
            if let Some(pos) = self.active_top_calls.iter().position(|id| id == call_id) {
                self.active_top_calls.swap_remove(pos);
            }
            if self.active_exec_id.as_deref() == Some(call_id) {
                self.active_exec_id = None;
            }
            if self.active_top_calls.is_empty() {
                let span = self.top_batch_max_end_ns.max(self.in_exec_max_child_end_ns);
                self.telemetry_top_ns = self.telemetry_top_ns.saturating_add(span);
                self.top_batch_max_end_ns = 0;
                self.in_exec_max_child_end_ns = 0;
            }
        }
        let duration_secs = dur_ns.map(|ns| {
            #[expect(
                clippy::cast_precision_loss,
                reason = "tool duration nanoseconds converted to f64 seconds for display"
            )]
            let secs = (ns as f64) * 1e-9;
            secs
        });
        let out_raw = extract_tool_output_text(payload);
        if let Some(ref outer) = self.pending_exec
            && outer.call_id == call_id
            && let Some(flushed) = self.pending_exec.take()
        {
            self.tool_calls = self.tool_calls.saturating_add(1);
            self.steps.push(StepDigest {
                call_id: flushed.call_id,
                note: flushed.note,
                tool: "exec".to_owned(),
                command_summary: flushed.code_summary,
                output_summary: sanitize_snippet(&out_raw, SNIPPET_OUT_MAX),
                is_code_write: false,
                at_secs: flushed.at_secs,
                duration_secs,
            });
            return;
        }
        if let Some(step) = self.steps.iter_mut().rev().find(|st| st.call_id == call_id) {
            if let Some(d) = duration_secs {
                step.duration_secs = Some(d);
            }
            if !out_raw.is_empty() {
                step.output_summary = sanitize_snippet(&out_raw, SNIPPET_OUT_MAX);
            }
        }
    }

    fn observe_terminal(&mut self, kind: &str, payload: &Value) {
        self.flush_inflight_tool_spans();
        if !self.pending_delta.is_empty() {
            let delta = std::mem::take(&mut self.pending_delta);
            if !self.assistant_text.is_empty() {
                self.assistant_text.push('\n');
            }
            self.assistant_text.push_str(&delta);
        }
        let default_status = if kind == "run.completed" {
            "completed"
        } else {
            "failed"
        };
        self.terminal_status = Some(
            payload
                .get("status")
                .and_then(Value::as_str)
                .unwrap_or(default_status)
                .to_owned(),
        );
        if let Some(cost) = payload
            .get("cost_usd")
            .and_then(Value::as_f64)
            .and_then(NanoUsd::from_f64_usd)
        {
            self.reported_turn_cost = Some(cost);
        }
    }
}

/// Returns the model's default context window in tokens, matching `nanocode`'s model table.
pub fn default_context_window_tokens(model: Option<&str>) -> u64 {
    let raw = model
        .unwrap_or("claude-opus-5-5")
        .trim()
        .to_ascii_lowercase();
    let name = raw
        .strip_prefix("models/")
        .or_else(|| raw.strip_prefix("openai/"))
        .or_else(|| raw.strip_prefix("anthropic/"))
        .unwrap_or(&raw);
    if name.contains("opus-5")
        || name.contains("sonnet-5")
        || name.contains("haiku-5")
        || name.contains("fable-5")
        || name.contains("mythos-5")
        || name.contains("opus-4-8")
        || name.contains("opus-4-7")
        || name.contains("gemini-")
    {
        return 1_000_000;
    }
    if name.contains("6.3-astra")
        || name.contains("6.2-sol")
        || name.contains("6.2-astra")
        || name.contains("6-astra")
        || name.contains("6.1-sol")
        || name.contains("6.1-terra")
    {
        return 500_000;
    }
    if name.starts_with("gpt-")
        || name.starts_with("o1")
        || name.starts_with("o3")
        || name.starts_with("o4")
    {
        return 272_000;
    }
    DEFAULT_CONTEXT_WINDOW_TOKENS
}

pub fn sanitize_snippet(raw: &str, max_chars: usize) -> String {
    let collapsed = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut cleaned = String::with_capacity(collapsed.len());
    for token in collapsed.split(' ') {
        if token.is_empty() {
            continue;
        }
        if !cleaned.is_empty() {
            cleaned.push(' ');
        }
        let lower = token.to_ascii_lowercase();
        if token.starts_with('$')
            && token
                .as_bytes()
                .get(1)
                .copied()
                .is_some_and(|b| b.is_ascii_digit())
        {
            cleaned.push_str("[REDACTED_USD]");
        } else if lower.starts_with("cost_usd")
            || lower.starts_with("remaining_usd")
            || lower.starts_with("budget.reached")
        {
            cleaned.push_str("[REDACTED_BUDGET]");
        } else {
            cleaned.push_str(token);
        }
    }
    let count = cleaned.chars().count();
    if count <= max_chars {
        cleaned
    } else {
        let mut out: String = cleaned.chars().take(max_chars).collect();
        out.push_str("...");
        out
    }
}

fn summarize_tool_arguments(tool: &str, args: &Value) -> (String, bool) {
    let lower = tool.to_ascii_lowercase();
    if lower == "bash" || lower == "shell" || lower == "exec_command" {
        let cmd = args
            .get("command")
            .or_else(|| args.get("cmd"))
            .and_then(Value::as_str)
            .map_or_else(|| args.to_string(), str::to_owned);
        let writes = cmd.contains("cat <<")
            || cmd.contains("cat >")
            || cmd.contains("python3 - <<")
            || cmd.contains(".write(")
            || cmd.contains("apply_patch");
        return (cmd, writes);
    }
    if matches!(
        lower.as_str(),
        "write" | "edit" | "multiedit" | "apply_patch" | "write_file" | "edit_file"
    ) {
        let path = args
            .get("file_path")
            .or_else(|| args.get("path"))
            .and_then(Value::as_str)
            .unwrap_or("");
        let body = args
            .get("new_string")
            .or_else(|| args.get("content"))
            .or_else(|| args.get("patch"))
            .and_then(Value::as_str)
            .map(str::to_owned)
            .or_else(|| args.get("edits").map(Value::to_string))
            .unwrap_or_default();
        if !path.is_empty() || !body.is_empty() {
            return (format!("file={path} (len={}): {body}", body.len()), true);
        }
        return (args.to_string(), true);
    }
    (args.to_string(), false)
}

fn extract_tool_output_text(payload: &Value) -> String {
    if let Some(res) = payload.get("result") {
        if let Some(s) = res.as_str() {
            return s.to_owned();
        }
        if let Some(s) = res
            .get("text")
            .or_else(|| res.get("output"))
            .or_else(|| res.get("stdout"))
            .and_then(Value::as_str)
        {
            return s.to_owned();
        }
        if let Some(blocks) = res.get("content_blocks").and_then(Value::as_array) {
            let mut parts = Vec::new();
            for block in blocks {
                if let Some(txt) = block.get("text").and_then(Value::as_str) {
                    let trimmed = txt.trim();
                    if !trimmed.is_empty() && !trimmed.starts_with("Script completed\nWall time") {
                        parts.push(trimmed);
                    }
                }
            }
            if !parts.is_empty() {
                return parts.join(" ");
            }
        }
    }
    if let Some(struct_res) = payload.get("structured_result") {
        if let Some(s) = struct_res
            .get("output")
            .or_else(|| struct_res.get("stdout"))
            .or_else(|| struct_res.get("text"))
            .and_then(Value::as_str)
        {
            return s.to_owned();
        }
        if !struct_res.is_null() {
            return struct_res.to_string();
        }
    }
    String::new()
}

fn extract_live_context_tokens(payload: &Value) -> u64 {
    let usage = payload.get("usage").unwrap_or(&Value::Null);
    let input_total = usage
        .get("input_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let details = usage.get("input_tokens_details").unwrap_or(&Value::Null);
    let cached = details
        .get("cached_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let cache_write = details
        .get("cache_write_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    input_total.max(cached.saturating_add(cache_write))
}

fn estimate_model_call_cost(payload: &Value, one_hour_cache: bool) -> NanoUsd {
    let usage = payload.get("usage").unwrap_or(&Value::Null);
    if let Some(direct) = usage
        .get("cost")
        .and_then(Value::as_f64)
        .and_then(NanoUsd::from_f64_usd)
    {
        return direct;
    }
    if let Some(reported) = usage
        .get("reported_cost")
        .and_then(|rc| rc.get("usd"))
        .and_then(Value::as_str)
        .and_then(|raw| NanoUsd::parse_decimal(raw).ok())
    {
        return reported;
    }
    let model = payload
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let fast = payload.get("speed").and_then(Value::as_str) == Some("fast");
    let input_total = usage
        .get("input_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let details = usage.get("input_tokens_details").unwrap_or(&Value::Null);
    let cached = details
        .get("cached_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let cache_write = details
        .get("cache_write_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let output = usage
        .get("output_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let uncached = input_total
        .saturating_sub(cached)
        .saturating_sub(cache_write);
    let mut rates = rates_for_model(model, input_total, fast);
    if one_hour_cache && name_is_anthropic(model) {
        // Anthropic 1-hour ephemeral cache writes cost 2.0x base input (1.6x the 5m cache-write rate).
        rates.cache_write = rates.input.saturating_mul(2);
    }
    let nano = uncached
        .saturating_mul(rates.input)
        .saturating_add(cached.saturating_mul(rates.cached_input))
        .saturating_add(cache_write.saturating_mul(rates.cache_write))
        .saturating_add(output.saturating_mul(rates.output));
    NanoUsd::from_nano(nano)
}

fn name_is_anthropic(model: &str) -> bool {
    let lower = model.trim().to_ascii_lowercase();
    lower.contains("claude")
        || lower.contains("opus-")
        || lower.contains("sonnet-")
        || lower.contains("haiku-")
        || lower.contains("fable-")
        || lower.contains("mythos-")
}

fn rates_for_model(model: &str, prompt_tokens: u64, fast: bool) -> TokenRates {
    let lower = model.trim().to_ascii_lowercase();
    let name = lower.strip_prefix("models/").unwrap_or(&lower);
    let scale = if fast { 2 } else { 1 };
    if name.contains("fable-5-2") || name.contains("mythos-5-2") {
        return scaled_rates(8_000, 200, 10_000, 40_000, scale);
    }
    if name.contains("fable-5") || name.contains("mythos-5") {
        return scaled_rates(10_000, 250, 12_500, 50_000, 1);
    }
    if name.contains("opus-5") {
        return scaled_rates(4_000, 200, 5_000, 20_000, scale);
    }
    if name.contains("sonnet-5") {
        return scaled_rates(2_000, 100, 2_500, 10_000, 1);
    }
    if name.contains("haiku-5") {
        if prompt_tokens > HAIKU_55_LONG_CONTEXT_TOKENS {
            return scaled_rates(500, 50, 625, 2_500, 1);
        }
        return scaled_rates(100, 10, 125, 500, 1);
    }
    if name.contains("opus-4") {
        return scaled_rates(5_000, 500, 6_250, 25_000, 1);
    }
    if name.contains("sonnet-4") {
        return scaled_rates(3_000, 300, 3_750, 15_000, 1);
    }
    if name.contains("haiku-4") {
        return scaled_rates(1_000, 100, 1_250, 5_000, 1);
    }
    openai_or_other_rates(name, prompt_tokens, scale)
}

fn openai_or_other_rates(name: &str, prompt_tokens: u64, scale: u64) -> TokenRates {
    let long = prompt_tokens > OPENAI_LONG_CONTEXT_TOKENS;
    if name.contains("6.3-astra") || name.contains("6.2-astra") {
        return if long {
            scaled_rates(16_000, 800, 20_000, 60_000, scale)
        } else {
            scaled_rates(8_000, 400, 10_000, 40_000, scale)
        };
    }
    if name.contains("astra") {
        return if long {
            scaled_rates(20_000, 2_000, 25_000, 75_000, scale)
        } else {
            scaled_rates(10_000, 1_000, 12_500, 50_000, scale)
        };
    }
    if name.contains("6-sol") {
        return if long {
            scaled_rates(4_000, 400, 5_000, 15_000, scale)
        } else {
            scaled_rates(2_000, 200, 2_500, 10_000, scale)
        };
    }
    if name.contains("sol") {
        return if long {
            scaled_rates(4_000, 200, 5_000, 15_000, scale)
        } else {
            scaled_rates(2_000, 100, 2_500, 10_000, scale)
        };
    }
    if name.contains("terra") {
        return if long {
            scaled_rates(2_000, 100, 2_500, 7_500, scale)
        } else {
            scaled_rates(1_000, 50, 1_250, 5_000, scale)
        };
    }
    if name.contains("luna") {
        return if long {
            scaled_rates(200, 20, 250, 750, scale)
        } else {
            scaled_rates(100, 10, 125, 500, scale)
        };
    }
    if name.contains("gemini-4-neon") || name.contains("kimi") {
        return scaled_rates(3_000, 150, 3_000, 15_000, 1);
    }
    if name.contains("glm-5") {
        return scaled_rates(1_400, 260, 1_400, 4_400, 1);
    }
    if name.contains("mimo") {
        return scaled_rates(435, 4, 435, 870, 1);
    }
    scaled_rates(4_000, 200, 5_000, 20_000, 1)
}

const fn scaled_rates(
    input: u64,
    cached_input: u64,
    cache_write: u64,
    output: u64,
    scale: u64,
) -> TokenRates {
    assert!(scale >= 1);
    TokenRates {
        input: input.saturating_mul(scale),
        cached_input: cached_input.saturating_mul(scale),
        cache_write: cache_write.saturating_mul(scale),
        output: output.saturating_mul(scale),
    }
}
