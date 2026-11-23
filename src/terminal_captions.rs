//! Terminal captions for `live --cli`.
//!
//! Same JSON events as the floating window. Human mode redraws the open line;
//! `--json` prints one NDJSON object per event on stdout. Keys change display
//! language, capture, and the saved caption log.

use std::io::{self, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use anyhow::{Context, Result};
use crossbeam_channel::Receiver;
use crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use crossterm::terminal::{disable_raw_mode, enable_raw_mode};
use serde_json::Value;

/// Drive the terminal until `running` is cleared or the caption channel closes.
pub fn run(
    running: Arc<AtomicBool>,
    lines: Receiver<String>,
    langs: Arc<crate::LangPair>,
    hear: Arc<crate::HearFlags>,
    saved: Arc<crate::caption_log::CaptionLog>,
    json: bool,
) -> Result<()> {
    let tty = crossterm::tty::IsTty::is_tty(&io::stdin());
    let raw = tty && enable_raw_mode().is_ok();
    if raw {
        note(
            "keys: j/e display language · i/o input/output · c clear · q quit",
            raw,
        );
    }
    print_status(&langs, &hear, json, raw);
    let mut preview: Option<String> = None;
    let mut out = io::stdout();
    while running.load(Ordering::SeqCst) {
        if raw {
            while event::poll(Duration::from_millis(0)).unwrap_or(false) {
                let Ok(Event::Key(key)) = event::read() else {
                    continue;
                };
                if key.kind != KeyEventKind::Press {
                    continue;
                }
                if handle_key(
                    key,
                    &running,
                    &langs,
                    &hear,
                    &saved,
                    &mut preview,
                    json,
                    raw,
                )? {
                    print_status(&langs, &hear, json, raw);
                    if !json
                        && let Some(text) = preview.as_ref()
                    {
                        write!(out, "\r{text}")?;
                        out.flush()?;
                    }
                }
            }
        }
        match lines.recv_timeout(Duration::from_millis(50)) {
            Ok(line) => {
                apply_event(&line, &mut preview, &mut out, json, raw)?;
            }
            Err(crossbeam_channel::RecvTimeoutError::Timeout) => {}
            Err(crossbeam_channel::RecvTimeoutError::Disconnected) => break,
        }
    }
    finish_preview(&mut preview, &mut out, json, raw)?;
    if raw {
        let _ = disable_raw_mode();
    }
    Ok(())
}

fn handle_key(
    key: KeyEvent,
    running: &AtomicBool,
    langs: &crate::LangPair,
    hear: &crate::HearFlags,
    saved: &crate::caption_log::CaptionLog,
    preview: &mut Option<String>,
    json: bool,
    raw: bool,
) -> Result<bool> {
    if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('c') {
        running.store(false, Ordering::SeqCst);
        return Ok(false);
    }
    let KeyCode::Char(ch) = key.code else {
        return Ok(false);
    };
    match ch {
        'q' | 'Q' => {
            running.store(false, Ordering::SeqCst);
            Ok(false)
        }
        'j' | 'J' => {
            langs.set_primary(crate::CaptionLang::Ja);
            saved.set_primary("ja");
            Ok(true)
        }
        'e' | 'E' => {
            langs.set_primary(crate::CaptionLang::En);
            saved.set_primary("en");
            Ok(true)
        }
        'i' | 'I' => {
            hear.set_input(!hear.input());
            Ok(true)
        }
        'o' | 'O' => {
            hear.set_output(!hear.output());
            Ok(true)
        }
        'c' | 'C' => {
            if !json && let Some(text) = preview.take() {
                clear_preview_line(&text, raw)?;
            } else {
                *preview = None;
            }
            saved.clear();
            if json {
                emit_line(
                    &mut io::stdout(),
                    &serde_json::json!({"kind":"clear"}).to_string(),
                    raw,
                )?;
            }
            Ok(true)
        }
        _ => Ok(false),
    }
}

fn apply_event(
    line: &str,
    preview: &mut Option<String>,
    out: &mut impl Write,
    json: bool,
    raw: bool,
) -> Result<()> {
    let value: Value = serde_json::from_str(line).context("caption json")?;
    let kind = value.get("kind").and_then(Value::as_str).unwrap_or("");
    if json {
        emit_line(out, line, raw)?;
        if kind == "preview" {
            *preview = Some(line.to_string());
        } else if kind == "commit" || kind == "drop" {
            *preview = None;
        }
        if matches!(kind, "status" | "hear")
            && let Some(message) = value.get("message").and_then(Value::as_str)
            && !message.is_empty()
        {
            note(message, raw);
        }
        return Ok(());
    }
    match kind {
        "preview" => {
            let text = format_preview(&value);
            rewrite_preview(preview, &text, out, raw)?;
        }
        "commit" => {
            finish_preview(preview, out, false, raw)?;
            let text = format_caption(&value);
            if !text.is_empty() {
                emit_line(out, &text, raw)?;
            }
        }
        "drop" => {
            if let Some(text) = preview.take() {
                clear_preview_line(&text, raw)?;
            }
        }
        "status" | "hear" => {
            if let Some(message) = value.get("message").and_then(Value::as_str)
                && !message.is_empty()
            {
                note(message, raw);
            }
        }
        _ => {}
    }
    Ok(())
}

fn rewrite_preview(
    preview: &mut Option<String>,
    text: &str,
    out: &mut impl Write,
    raw: bool,
) -> Result<()> {
    if text.is_empty() {
        return Ok(());
    }
    if let Some(prev) = preview.as_ref()
        && prev != text
    {
        clear_preview_line(prev, raw)?;
    }
    write!(out, "\r{text}")?;
    out.flush()?;
    *preview = Some(text.to_string());
    Ok(())
}

fn finish_preview(
    preview: &mut Option<String>,
    out: &mut impl Write,
    json: bool,
    raw: bool,
) -> Result<()> {
    let Some(text) = preview.take() else {
        return Ok(());
    };
    if json {
        return Ok(());
    }
    if raw {
        write!(out, "\r{text}\r\n")?;
    } else {
        write!(out, "\r{text}\n")?;
    }
    out.flush()?;
    Ok(())
}

fn clear_preview_line(text: &str, _raw: bool) -> Result<()> {
    let width = text.chars().count().max(1);
    let blank = " ".repeat(width);
    let mut out = io::stdout();
    write!(out, "\r{blank}\r")?;
    out.flush()?;
    Ok(())
}

fn print_status(langs: &crate::LangPair, hear: &crate::HearFlags, json: bool, raw: bool) {
    let hear = match (hear.input(), hear.output()) {
        (true, true) => "in+out",
        (true, false) => "in",
        (false, true) => "out",
        (false, false) => "off",
    };
    let line = format!(
        "display={} hear={hear}  [j/e i/o c q]",
        langs.primary().label()
    );
    if json {
        let _ = emit_line(
            &mut io::stderr(),
            &serde_json::json!({
                "kind": "status",
                "message": line,
                "primary": langs.primary().label(),
                "hear": hear,
            })
            .to_string(),
            raw,
        );
    } else {
        note(&line, raw);
    }
}

fn note(message: &str, raw: bool) {
    let _ = emit_line(&mut io::stderr(), message, raw);
}

fn emit_line(out: &mut impl Write, text: &str, raw: bool) -> Result<()> {
    if raw {
        let text = text.replace('\n', "\r\n");
        write!(out, "{text}\r\n")?;
    } else {
        writeln!(out, "{text}")?;
    }
    out.flush()?;
    Ok(())
}

/// Single open line: translation when present, otherwise the source.
pub fn format_preview(value: &Value) -> String {
    if let Some(turns) = value.get("turns").and_then(Value::as_array) {
        let mut parts = Vec::new();
        for turn in turns {
            let speaker = turn.get("speaker").and_then(Value::as_u64).unwrap_or(0);
            let source = turn.get("source").and_then(Value::as_str).unwrap_or("");
            let target = turn.get("target").and_then(Value::as_str).unwrap_or("");
            let text = if target.is_empty() { source } else { target };
            if text.is_empty() {
                continue;
            }
            parts.push(format_who(speaker, text));
        }
        return parts.join(" · ");
    }
    let speaker = value.get("speaker").and_then(Value::as_u64).unwrap_or(0);
    if value.get("single").and_then(Value::as_bool) == Some(true) {
        let text = value
            .get("text")
            .and_then(Value::as_str)
            .or_else(|| value.get("source").and_then(Value::as_str))
            .unwrap_or("");
        return format_who(speaker, text);
    }
    let source = value.get("source").and_then(Value::as_str).unwrap_or("");
    let target = value.get("target").and_then(Value::as_str).unwrap_or("");
    let text = if target.is_empty() { source } else { target };
    format_who(speaker, text)
}

/// Settled lines: source and translation, with speaker labels.
pub fn format_caption(value: &Value) -> String {
    if let Some(turns) = value.get("turns").and_then(Value::as_array) {
        let mut parts = Vec::new();
        for turn in turns {
            let speaker = turn.get("speaker").and_then(Value::as_u64).unwrap_or(0);
            let source = turn.get("source").and_then(Value::as_str).unwrap_or("");
            let target = turn.get("target").and_then(Value::as_str).unwrap_or("");
            parts.push(format_pair(speaker, source, target));
        }
        return parts.join("\n");
    }
    let speaker = value.get("speaker").and_then(Value::as_u64).unwrap_or(0);
    if value.get("single").and_then(Value::as_bool) == Some(true) {
        let text = value
            .get("text")
            .and_then(Value::as_str)
            .or_else(|| value.get("source").and_then(Value::as_str))
            .unwrap_or("");
        return format_pair(speaker, text, "");
    }
    let source = value.get("source").and_then(Value::as_str).unwrap_or("");
    let target = value.get("target").and_then(Value::as_str).unwrap_or("");
    format_pair(speaker, source, target)
}

fn format_who(speaker: u64, text: &str) -> String {
    if text.is_empty() {
        return String::new();
    }
    if speaker > 0 {
        format!("話者{speaker} {text}")
    } else {
        text.to_string()
    }
}

fn format_pair(speaker: u64, source: &str, target: &str) -> String {
    if target.is_empty() {
        format_who(speaker, source)
    } else if source.is_empty() {
        format_who(speaker, target)
    } else {
        format!(
            "{}\n{}",
            format_who(speaker, source),
            format_who(speaker, target)
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_language_stays_one_line() {
        let value = serde_json::json!({
            "kind": "commit",
            "single": true,
            "text": "こんにちは。"
        });
        assert_eq!(format_caption(&value), "こんにちは。");
        assert_eq!(format_preview(&value), "こんにちは。");
    }

    #[test]
    fn preview_prefers_the_translation() {
        let value = serde_json::json!({
            "kind": "preview",
            "single": false,
            "source": "No, wait.",
            "target": "いや、待って。"
        });
        assert_eq!(format_preview(&value), "いや、待って。");
    }

    #[test]
    fn translation_prints_source_then_target() {
        let value = serde_json::json!({
            "kind": "commit",
            "single": false,
            "source": "No, wait.",
            "target": "いや、待って。"
        });
        assert_eq!(format_caption(&value), "No, wait.\nいや、待って。");
    }

    #[test]
    fn speaker_turns_keep_their_labels() {
        let value = serde_json::json!({
            "kind": "commit",
            "single": false,
            "turns": [
                {"speaker": 1, "source": "Hello.", "target": "こんにちは。"},
                {"speaker": 2, "source": "説明がある。", "target": ""}
            ]
        });
        assert_eq!(
            format_caption(&value),
            "話者1 Hello.\n話者1 こんにちは。\n話者2 説明がある。"
        );
    }
}
