//! Shared notes store persisted at workspace/notes.json.

use std::cell::{Cell, RefCell};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use quantum_agent_harness::prelude::{Fail, ToolRef, tool_fn};
use quantum_agent_harness::quantum_agent_llm::tool::ToolRuntime;
use serde_json::{Map, Value, json};
use uuid::Uuid;

const UNBOUND: &str = "no engagement workspace is bound to this tool call; the run state carries workspace_path and EngagementContextMiddleware binds it per call";
const VALID_CATEGORIES: [&str; 7] = [
    "credentials",
    "findings",
    "general",
    "methodology",
    "plan",
    "questions",
    "wiki",
];

static NOTES_LOCK: Mutex<()> = Mutex::new(());

thread_local! {
    static FROZEN_TIME: Cell<Option<f64>> = const { Cell::new(None) };
    static FROZEN_UUID: RefCell<Option<String>> = const { RefCell::new(None) };
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NotesError {
    pub kind: &'static str,
    pub message: String,
}

impl NotesError {
    fn new(kind: &'static str, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }
}

fn notes_path(workspace: &Path) -> PathBuf {
    workspace.join("notes.json")
}

fn now_seconds() -> f64 {
    if let Some(frozen) = FROZEN_TIME.get() {
        return frozen;
    }
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |elapsed| elapsed.as_secs_f64())
}

fn note_id() -> String {
    if let Some(frozen) = FROZEN_UUID.with(|slot| slot.borrow().clone()) {
        return frozen;
    }
    Uuid::new_v4().to_string()[..8].to_string()
}

fn with_lock<T>(body: impl FnOnce() -> T) -> T {
    let _guard = NOTES_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    body()
}

fn python_type(value: &Value) -> &'static str {
    match value {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(number) => {
            let raw = number.to_string();
            if raw.contains('.') || raw.contains('e') || raw.contains('E') {
                "float"
            } else {
                "int"
            }
        }
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

fn decode_utf8(bytes: &[u8]) -> Result<String, NotesError> {
    let mut chars = String::new();
    let mut i = 0;
    while i < bytes.len() {
        let b0 = bytes[i];
        if b0 < 0x80 {
            chars.push(b0 as char);
            i += 1;
            continue;
        }
        let (need, min2, max2) = match b0 {
            0xC2..=0xDF => (1, 0x80, 0xBF),
            0xE0 => (2, 0xA0, 0xBF),
            0xE1..=0xEC | 0xEE..=0xEF => (2, 0x80, 0xBF),
            0xED => (2, 0x80, 0x9F),
            0xF0 => (3, 0x90, 0xBF),
            0xF1..=0xF3 => (3, 0x80, 0xBF),
            0xF4 => (3, 0x80, 0x8F),
            _ => {
                return Err(NotesError::new(
                    "UnicodeDecodeError",
                    format!(
                        "'utf-8' codec can't decode byte 0x{b0:02x} in position {i}: invalid start byte"
                    ),
                ));
            }
        };
        if i + need >= bytes.len() {
            let end = bytes.len() - 1;
            let message = if end == i {
                format!(
                    "'utf-8' codec can't decode byte 0x{b0:02x} in position {i}: unexpected end of data"
                )
            } else {
                format!(
                    "'utf-8' codec can't decode bytes in position {i}-{end}: unexpected end of data"
                )
            };
            return Err(NotesError::new("UnicodeDecodeError", message));
        }
        let b1 = bytes[i + 1];
        if b1 < min2 || b1 > max2 {
            return Err(NotesError::new(
                "UnicodeDecodeError",
                format!(
                    "'utf-8' codec can't decode byte 0x{b0:02x} in position {i}: invalid continuation byte"
                ),
            ));
        }
        for offset in 2..=need {
            let cont = bytes[i + offset];
            if !(0x80..=0xBF).contains(&cont) {
                return Err(NotesError::new(
                    "UnicodeDecodeError",
                    format!(
                        "'utf-8' codec can't decode byte 0x{b0:02x} in position {i}: invalid continuation byte"
                    ),
                ));
            }
        }
        let width = need + 1;
        let slice = &bytes[i..i + width];
        chars.push_str(std::str::from_utf8(slice).map_err(|_| {
            NotesError::new(
                "UnicodeDecodeError",
                format!(
                    "'utf-8' codec can't decode byte 0x{b0:02x} in position {i}: invalid start byte"
                ),
            )
        })?);
        i += width;
    }
    Ok(chars)
}

fn dump_string(value: &str, ensure_ascii: bool) -> String {
    let mut out = String::from("\"");
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c if ensure_ascii && (c as u32) > 0x7E => {
                let mut units = [0u16; 2];
                for unit in c.encode_utf16(&mut units) {
                    out.push_str(&format!("\\u{unit:04x}"));
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn dump_number(number: &serde_json::Number) -> String {
    number.to_string()
}

fn dump_value(value: &Value, ensure_ascii: bool, indent: usize, level: usize) -> String {
    match value {
        Value::Null => "null".into(),
        Value::Bool(true) => "true".into(),
        Value::Bool(false) => "false".into(),
        Value::Number(number) => dump_number(number),
        Value::String(text) => dump_string(text, ensure_ascii),
        Value::Array(items) => {
            if items.is_empty() {
                return "[]".into();
            }
            let pad = " ".repeat(indent * (level + 1));
            let close = " ".repeat(indent * level);
            let mut out = String::from("[\n");
            for (index, item) in items.iter().enumerate() {
                out.push_str(&pad);
                out.push_str(&dump_value(item, ensure_ascii, indent, level + 1));
                if index + 1 != items.len() {
                    out.push(',');
                }
                out.push('\n');
            }
            out.push_str(&close);
            out.push(']');
            out
        }
        Value::Object(map) => {
            if map.is_empty() {
                return "{}".into();
            }
            let pad = " ".repeat(indent * (level + 1));
            let close = " ".repeat(indent * level);
            let mut out = String::from("{\n");
            for (index, (key, item)) in map.iter().enumerate() {
                out.push_str(&pad);
                out.push_str(&dump_string(key, ensure_ascii));
                out.push_str(": ");
                out.push_str(&dump_value(item, ensure_ascii, indent, level + 1));
                if index + 1 != map.len() {
                    out.push(',');
                }
                out.push('\n');
            }
            out.push_str(&close);
            out.push('}');
            out
        }
    }
}

fn dumps(value: &Value, ensure_ascii: bool) -> String {
    dump_value(value, ensure_ascii, 2, 0)
}

fn load(workspace: &Path) -> Result<Value, NotesError> {
    let path = notes_path(workspace);
    if !path.exists() {
        return Ok(Value::Array(Vec::new()));
    }
    let bytes = match fs::read(&path) {
        Ok(bytes) => bytes,
        Err(_) => return Ok(Value::Array(Vec::new())),
    };
    let text = decode_utf8(&bytes)?;
    match serde_json::from_str::<Value>(&text) {
        Ok(value) => Ok(value),
        Err(_) => Ok(Value::Array(Vec::new())),
    }
}

fn save(workspace: &Path, notes: &Value) -> Result<(), NotesError> {
    let path = notes_path(workspace);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|error| NotesError::new("OSError", format!("[Errno] {error}")))?;
    }
    let tmp = path.with_extension("tmp");
    fs::write(&tmp, dumps(notes, true))
        .map_err(|error| NotesError::new("OSError", format!("[Errno] {error}")))?;
    match fs::rename(&tmp, &path) {
        Ok(()) => Ok(()),
        Err(_) if path.is_dir() => Err(NotesError::new(
            "IsADirectoryError",
            format!(
                "[Errno 21] Is a directory: '{}' -> '{}'",
                tmp.display(),
                path.display()
            ),
        )),
        Err(error) => Err(NotesError::new("OSError", format!("[Errno] {error}"))),
    }
}

fn python_len(value: &Value) -> Result<usize, NotesError> {
    match value {
        Value::Array(items) => Ok(items.len()),
        Value::Object(map) => Ok(map.len()),
        Value::String(text) => Ok(text.chars().count()),
        other => Err(NotesError::new(
            "TypeError",
            format!("object of type '{}' has no len()", python_type(other)),
        )),
    }
}

fn python_iter(value: &Value) -> Result<Vec<Value>, NotesError> {
    match value {
        Value::Array(items) => Ok(items.clone()),
        Value::Object(map) => Ok(map.keys().cloned().map(Value::String).collect()),
        Value::String(text) => Ok(text
            .chars()
            .map(|ch| Value::String(ch.to_string()))
            .collect()),
        other => Err(NotesError::new(
            "TypeError",
            format!("'{}' object is not iterable", python_type(other)),
        )),
    }
}

fn python_getitem<'a>(value: &'a Value, key: &str) -> Result<&'a Value, NotesError> {
    match value {
        Value::Object(map) => map
            .get(key)
            .ok_or_else(|| NotesError::new("KeyError", format!("'{key}'"))),
        Value::Array(_) => Err(NotesError::new(
            "TypeError",
            "list indices must be integers or slices, not str",
        )),
        Value::String(_) => Err(NotesError::new(
            "TypeError",
            "string indices must be integers, not 'str'",
        )),
        other => Err(NotesError::new(
            "TypeError",
            format!("'{}' object is not subscriptable", python_type(other)),
        )),
    }
}

fn python_get<'a>(
    value: &'a Value,
    key: &str,
    default: &'a Value,
) -> Result<&'a Value, NotesError> {
    match value {
        Value::Object(map) => Ok(map.get(key).unwrap_or(default)),
        other => Err(NotesError::new(
            "AttributeError",
            format!("'{}' object has no attribute 'get'", python_type(other)),
        )),
    }
}

fn python_lower(value: &Value) -> Result<String, NotesError> {
    match value {
        Value::String(text) => Ok(text.to_lowercase()),
        other => Err(NotesError::new(
            "AttributeError",
            format!("'{}' object has no attribute 'lower'", python_type(other)),
        )),
    }
}

fn python_contains(haystack: &Value, needle: &str) -> Result<bool, NotesError> {
    match haystack {
        Value::String(text) => Ok(text.contains(needle)),
        other => Err(NotesError::new(
            "TypeError",
            format!("argument of type '{}' is not iterable", python_type(other)),
        )),
    }
}

fn python_slice_280(value: &Value) -> Result<Value, NotesError> {
    match value {
        Value::String(text) => Ok(Value::String(text.chars().take(280).collect())),
        Value::Array(items) => Ok(Value::Array(items.iter().take(280).cloned().collect())),
        Value::Object(_) => Err(NotesError::new("KeyError", "slice(None, 280, None)")),
        other => Err(NotesError::new(
            "TypeError",
            format!("'{}' object is not subscriptable", python_type(other)),
        )),
    }
}

fn split_tags(tags: &str) -> Vec<Value> {
    if tags.is_empty() {
        return Vec::new();
    }
    tags.split(',')
        .map(str::trim)
        .filter(|tag| !tag.is_empty())
        .map(|tag| Value::String(tag.to_string()))
        .collect()
}

fn query_tags(tags: &str) -> Vec<String> {
    tags.split(',')
        .map(str::trim)
        .filter(|tag| !tag.is_empty())
        .map(|tag| tag.to_lowercase())
        .collect()
}

fn ids_equal(left: &Value, note_id: &str) -> bool {
    match left {
        Value::String(text) => text == note_id,
        other => other == &json!(note_id),
    }
}

pub fn create_note(
    workspace: &Path,
    title: &str,
    content: &str,
    category: &str,
    tags: &str,
    agent_name: &str,
) -> Result<String, NotesError> {
    let cat = category.to_lowercase();
    if !VALID_CATEGORIES.contains(&cat.as_str()) {
        return Ok(dumps(
            &json!({"error": format!("invalid category: {cat}"), "valid": VALID_CATEGORIES}),
            false,
        ));
    }
    let mut note = Map::new();
    let id = note_id();
    note.insert("id".into(), json!(id.clone()));
    note.insert("title".into(), json!(title));
    note.insert("content".into(), json!(content));
    note.insert("category".into(), json!(cat));
    note.insert("tags".into(), Value::Array(split_tags(tags)));
    note.insert("author".into(), json!(agent_name));
    note.insert("created_at".into(), json!(now_seconds()));
    with_lock(|| {
        let mut notes = load(workspace)?;
        match &mut notes {
            Value::Array(items) => items.push(Value::Object(note.clone())),
            other => {
                return Err(NotesError::new(
                    "AttributeError",
                    format!("'{}' object has no attribute 'append'", python_type(other)),
                ));
            }
        }
        save(workspace, &notes)?;
        Ok(dumps(
            &json!({"created": true, "note": {"id": id, "title": title}}),
            false,
        ))
    })
}

fn filter_category(notes: Value, category: &str) -> Result<Value, NotesError> {
    if category.is_empty() {
        return Ok(notes);
    }
    let wanted = category.to_lowercase();
    let mut kept = Vec::new();
    for item in python_iter(&notes)? {
        let stored = python_getitem(&item, "category")?;
        if stored.as_str() == Some(wanted.as_str()) {
            kept.push(item);
        }
    }
    Ok(Value::Array(kept))
}

fn filter_tags(notes: Value, tags: &str) -> Result<Value, NotesError> {
    if tags.is_empty() {
        return Ok(notes);
    }
    let wanted = query_tags(tags);
    let empty = Value::Array(Vec::new());
    let mut kept = Vec::new();
    for item in python_iter(&notes)? {
        let stored = python_get(&item, "tags", &empty)?;
        let mut overlap = false;
        for tag in python_iter(stored)? {
            let lowered = python_lower(&tag)?;
            if wanted.iter().any(|query| query == &lowered) {
                overlap = true;
                break;
            }
        }
        if overlap {
            kept.push(item);
        }
    }
    Ok(Value::Array(kept))
}

fn filter_search(notes: Value, search: &str) -> Result<Value, NotesError> {
    if search.is_empty() {
        return Ok(notes);
    }
    let needle = search.to_lowercase();
    let empty = Value::String(String::new());
    let mut kept = Vec::new();
    for item in python_iter(&notes)? {
        let title = python_lower(python_get(&item, "title", &empty)?)?;
        let title_hit = python_contains(&Value::String(title), &needle)?;
        let matched = if title_hit {
            true
        } else {
            let content = python_lower(python_get(&item, "content", &empty)?)?;
            python_contains(&Value::String(content), &needle)?
        };
        if matched {
            kept.push(item);
        }
    }
    Ok(Value::Array(kept))
}

fn listed_row(item: &Value) -> Result<Value, NotesError> {
    let empty_tags = Value::Array(Vec::new());
    let empty_author = Value::String(String::new());
    let content = python_getitem(item, "content")?;
    Ok(json!({
        "id": python_getitem(item, "id")?,
        "title": python_getitem(item, "title")?,
        "category": python_getitem(item, "category")?,
        "tags": python_get(item, "tags", &empty_tags)?,
        "author": python_get(item, "author", &empty_author)?,
        "preview": python_slice_280(content)?,
    }))
}

pub fn list_notes(
    workspace: &Path,
    category: &str,
    tags: &str,
    search: &str,
) -> Result<String, NotesError> {
    let mut notes = load(workspace)?;
    notes = filter_category(notes, category)?;
    notes = filter_tags(notes, tags)?;
    notes = filter_search(notes, search)?;
    let total = python_len(&notes)?;
    let mut rows = Vec::new();
    for item in python_iter(&notes)? {
        rows.push(listed_row(&item)?);
    }
    Ok(dumps(&json!({"total": total, "notes": rows}), false))
}

pub fn get_note(workspace: &Path, note_id: &str) -> Result<String, NotesError> {
    let notes = load(workspace)?;
    for item in python_iter(&notes)? {
        let stored = python_getitem(&item, "id")?;
        if ids_equal(stored, note_id) {
            return Ok(dumps(&item, false));
        }
    }
    Ok(dumps(
        &json!({"error": format!("note not found: {note_id}")}),
        false,
    ))
}

pub fn update_note(
    workspace: &Path,
    note_id: &str,
    content: &str,
    title: &str,
    tags: &str,
) -> Result<String, NotesError> {
    with_lock(|| {
        let mut notes = load(workspace)?;
        let items = python_iter(&notes)?;
        for (index, item) in items.iter().enumerate() {
            let stored = python_getitem(item, "id")?.clone();
            if ids_equal(&stored, note_id) {
                let Value::Array(rows) = &mut notes else {
                    return Err(NotesError::new(
                        "TypeError",
                        format!(
                            "'{}' object does not support item assignment",
                            python_type(&notes)
                        ),
                    ));
                };
                let kind = python_type(&rows[index]);
                let object = rows[index].as_object_mut().ok_or_else(|| {
                    NotesError::new(
                        "TypeError",
                        format!("'{kind}' object does not support item assignment"),
                    )
                })?;
                if !content.is_empty() {
                    object.insert("content".into(), json!(content));
                }
                if !title.is_empty() {
                    object.insert("title".into(), json!(title));
                }
                if !tags.is_empty() {
                    object.insert("tags".into(), Value::Array(split_tags(tags)));
                }
                object.insert("updated_at".into(), json!(now_seconds()));
                save(workspace, &notes)?;
                return Ok(dumps(&json!({"updated": true, "id": note_id}), false));
            }
        }
        Ok(dumps(
            &json!({"error": format!("note not found: {note_id}")}),
            false,
        ))
    })
}

pub fn delete_note(workspace: &Path, note_id: &str) -> Result<String, NotesError> {
    with_lock(|| {
        let notes = load(workspace)?;
        let original_len = python_len(&notes)?;
        let mut kept = Vec::new();
        for item in python_iter(&notes)? {
            let stored = python_getitem(&item, "id")?;
            if !ids_equal(stored, note_id) {
                kept.push(item);
            }
        }
        if kept.len() == original_len {
            return Ok(dumps(
                &json!({"error": format!("note not found: {note_id}")}),
                false,
            ));
        }
        save(workspace, &Value::Array(kept))?;
        Ok(dumps(&json!({"deleted": true, "id": note_id}), false))
    })
}

fn arg_str<'a>(args: &'a Map<String, Value>, key: &str, default: &'a str) -> &'a str {
    args.get(key).and_then(Value::as_str).unwrap_or(default)
}

fn bound_workspace(state: &Value) -> Option<&Path> {
    state
        .get("workspace_path")
        .and_then(Value::as_str)
        .filter(|path| !path.is_empty())
        .map(Path::new)
}

fn unbound_json() -> String {
    dumps(&json!({"error": UNBOUND}), false)
}

fn finish(result: Result<String, NotesError>) -> Result<Value, Fail> {
    match result {
        Ok(text) => Ok(Value::String(text)),
        Err(error) => Err(Fail::Py(error.kind, error.message)),
    }
}

fn create_note_tool() -> ToolRef {
    tool_fn(
        "create_note",
        "Create a shared note visible to all agents.\n\nWHEN TO USE: When you discover information other agents need:\ncredentials, endpoint lists, observed behaviors, methodology decisions.\n\nArgs:\n    title: Short descriptive title\n    content: The note content\n    category: One of: general, findings, methodology, questions, plan, wiki, credentials\n    tags: Comma-separated tags",
        json!({
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "content": {"type": "string"},
                "category": {"type": "string", "default": "general"},
                "tags": {"type": "string", "default": ""},
                "agent_name": {"type": "string", "default": ""}
            },
            "required": ["title", "content"]
        }),
        |args, runtime: ToolRuntime| async move {
            let Some(workspace) = bound_workspace(&runtime.state) else {
                return Ok::<_, Fail>(Value::String(unbound_json()));
            };
            finish(create_note(
                workspace,
                arg_str(&args, "title", ""),
                arg_str(&args, "content", ""),
                arg_str(&args, "category", "general"),
                arg_str(&args, "tags", ""),
                arg_str(&args, "agent_name", ""),
            ))
        },
    )
    .into_ref()
}

fn list_notes_tool() -> ToolRef {
    tool_fn(
        "list_notes",
        "List shared notes with optional filtering.\n\nArgs:\n    category: Filter by category\n    tags: Filter by comma-separated tags (any match)\n    search: Search in title and content",
        json!({
            "type": "object",
            "properties": {
                "category": {"type": "string", "default": ""},
                "tags": {"type": "string", "default": ""},
                "search": {"type": "string", "default": ""}
            }
        }),
        |args, runtime: ToolRuntime| async move {
            let Some(workspace) = bound_workspace(&runtime.state) else {
                return Ok::<_, Fail>(Value::String(unbound_json()));
            };
            finish(list_notes(
                workspace,
                arg_str(&args, "category", ""),
                arg_str(&args, "tags", ""),
                arg_str(&args, "search", ""),
            ))
        },
    )
    .into_ref()
}

fn get_note_tool() -> ToolRef {
    tool_fn(
        "get_note",
        "Get the full content of a specific note.",
        json!({
            "type": "object",
            "properties": {
                "note_id": {"type": "string"}
            },
            "required": ["note_id"]
        }),
        |args, runtime: ToolRuntime| async move {
            let Some(workspace) = bound_workspace(&runtime.state) else {
                return Ok::<_, Fail>(Value::String(unbound_json()));
            };
            finish(get_note(workspace, arg_str(&args, "note_id", "")))
        },
    )
    .into_ref()
}

fn update_note_tool() -> ToolRef {
    tool_fn(
        "update_note",
        "Update an existing note.",
        json!({
            "type": "object",
            "properties": {
                "note_id": {"type": "string"},
                "content": {"type": "string", "default": ""},
                "title": {"type": "string", "default": ""},
                "tags": {"type": "string", "default": ""}
            },
            "required": ["note_id"]
        }),
        |args, runtime: ToolRuntime| async move {
            let Some(workspace) = bound_workspace(&runtime.state) else {
                return Ok::<_, Fail>(Value::String(unbound_json()));
            };
            finish(update_note(
                workspace,
                arg_str(&args, "note_id", ""),
                arg_str(&args, "content", ""),
                arg_str(&args, "title", ""),
                arg_str(&args, "tags", ""),
            ))
        },
    )
    .into_ref()
}

fn delete_note_tool() -> ToolRef {
    tool_fn(
        "delete_note",
        "Delete a note.",
        json!({
            "type": "object",
            "properties": {
                "note_id": {"type": "string"}
            },
            "required": ["note_id"]
        }),
        |args, runtime: ToolRuntime| async move {
            let Some(workspace) = bound_workspace(&runtime.state) else {
                return Ok::<_, Fail>(Value::String(unbound_json()));
            };
            finish(delete_note(workspace, arg_str(&args, "note_id", "")))
        },
    )
    .into_ref()
}

pub fn tools() -> Vec<ToolRef> {
    vec![
        create_note_tool(),
        list_notes_tool(),
        get_note_tool(),
        update_note_tool(),
        delete_note_tool(),
    ]
}

#[cfg(test)]
fn freeze(time: f64, id: &str) {
    FROZEN_TIME.set(Some(time));
    FROZEN_UUID.with(|slot| *slot.borrow_mut() = Some(id.to_string()));
}

#[cfg(test)]
fn unfreeze() {
    FROZEN_TIME.set(None);
    FROZEN_UUID.with(|slot| *slot.borrow_mut() = None);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::roles;
    use crate::{AgentBuild, build_agent};
    use quantum_agent_harness::prelude::{
        BackendRef, GenericFakeChatModel, ModelInfo, StateBackend, messages,
    };
    use std::sync::Arc;

    const NOTE_NAMES: [&str; 5] = [
        "create_note",
        "list_notes",
        "get_note",
        "update_note",
        "delete_note",
    ];
    const FROZEN_TIME_VALUE: f64 = 1700000000.125;

    fn parse(raw: &str) -> Value {
        serde_json::from_str(raw).expect("notes json")
    }

    fn expect_ok(result: Result<String, NotesError>) -> String {
        result.expect("notes ok")
    }

    fn expect_err(result: Result<String, NotesError>, kind: &str, message: &str) {
        let error = result.expect_err("notes error");
        assert_eq!(error.kind, kind);
        assert_eq!(error.message, message);
    }

    fn tool_json(text: &str) -> Value {
        let trimmed = text.trim();
        if let Ok(value) = serde_json::from_str::<Value>(trimmed) {
            return value;
        }
        let start = trimmed.find('{').expect("notes tool json");
        let end = trimmed.rfind('}').expect("notes tool json");
        serde_json::from_str(&trimmed[start..=end]).expect("notes tool json")
    }

    async fn invoke_note_text(
        name: &str,
        args: Value,
        workspace: Option<&str>,
    ) -> Result<String, Fail> {
        let graph = build_agent(AgentBuild {
            model: Arc::new(GenericFakeChatModel::new([
                messages::ai("", None, &[messages::ToolCall::new(name, args, "note-1")]),
                json!("Recorded."),
            ])),
            role: "analyst".into(),
            system_prompt: "Use note tools as data.".into(),
            backend: Arc::new(StateBackend) as BackendRef,
            subagents: vec![],
            tools: tools(),
            model_info: ModelInfo::default(),
            step_budget: None,
            budget: None,
            sandbox_notification: None,
            model_override: None,
            run_controls: None,
        })
        .expect("graph");
        let mut state = json!({"messages":[{"role":"user","content":"Track the note"}]});
        if let Some(workspace) = workspace {
            state["workspace_path"] = json!(workspace);
        }
        match Arc::new(graph).invoke(state).await {
            Ok(output) => {
                let message = output.value["messages"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|message| {
                        message.get("tool_call_id").and_then(Value::as_str) == Some("note-1")
                    })
                    .unwrap();
                Ok(messages::content_text(message))
            }
            Err(error) => Err(error),
        }
    }

    #[test]
    fn tools_export_five_note_names() {
        let names: Vec<_> = tools().iter().map(|tool| tool.name().to_string()).collect();
        assert_eq!(names, NOTE_NAMES);
    }

    #[test]
    fn tool_schemas_match_python_defaults() {
        let exported = tools();
        let create = exported[0].args_schema();
        assert_eq!(create["required"], json!(["title", "content"]));
        assert_eq!(create["properties"]["category"]["default"], "general");
        assert_eq!(create["properties"]["tags"]["default"], "");
        assert_eq!(create["properties"]["agent_name"]["default"], "");
        let list = exported[1].args_schema();
        assert_eq!(list["properties"]["category"]["default"], "");
        assert_eq!(list["properties"]["tags"]["default"], "");
        assert_eq!(list["properties"]["search"]["default"], "");
        assert_eq!(exported[2].args_schema()["required"], json!(["note_id"]));
        let update = exported[3].args_schema();
        assert_eq!(update["required"], json!(["note_id"]));
        assert_eq!(update["properties"]["content"]["default"], "");
        assert_eq!(update["properties"]["title"]["default"], "");
        assert_eq!(update["properties"]["tags"]["default"], "");
        assert_eq!(exported[4].args_schema()["required"], json!(["note_id"]));
        for tool in &exported {
            assert!(
                tool.args_schema()["properties"]
                    .as_object()
                    .unwrap()
                    .get("workspace_path")
                    .is_none(),
                "{} schema exposes workspace_path",
                tool.name()
            );
        }
        assert_eq!(
            exported[0].description(),
            "Create a shared note visible to all agents.\n\nWHEN TO USE: When you discover information other agents need:\ncredentials, endpoint lists, observed behaviors, methodology decisions.\n\nArgs:\n    title: Short descriptive title\n    content: The note content\n    category: One of: general, findings, methodology, questions, plan, wiki, credentials\n    tags: Comma-separated tags"
        );
        assert_eq!(
            exported[1].description(),
            "List shared notes with optional filtering.\n\nArgs:\n    category: Filter by category\n    tags: Filter by comma-separated tags (any match)\n    search: Search in title and content"
        );
        assert_eq!(
            exported[2].description(),
            "Get the full content of a specific note."
        );
        assert_eq!(exported[3].description(), "Update an existing note.");
        assert_eq!(exported[4].description(), "Delete a note.");
    }

    #[test]
    fn create_list_get_update_delete_round_trip() {
        freeze(FROZEN_TIME_VALUE, "aaaaaaaa");
        let workspace = tempfile::tempdir().unwrap();
        let created = expect_ok(create_note(
            workspace.path(),
            "t",
            &"c".repeat(300),
            "general",
            "x,y",
            "",
        ));
        assert_eq!(
            created,
            "{\n  \"created\": true,\n  \"note\": {\n    \"id\": \"aaaaaaaa\",\n    \"title\": \"t\"\n  }\n}"
        );
        let file = fs::read_to_string(workspace.path().join("notes.json")).unwrap();
        assert!(file.contains("\"id\": \"aaaaaaaa\""));
        assert!(file.contains("\"created_at\": 1700000000.125"));
        let listed = parse(&expect_ok(list_notes(workspace.path(), "", "", "")));
        assert_eq!(listed["total"], 1);
        assert_eq!(listed["notes"][0]["preview"].as_str().unwrap().len(), 280);
        let got = parse(&expect_ok(get_note(workspace.path(), "aaaaaaaa")));
        assert_eq!(got["content"].as_str().unwrap().len(), 300);
        let updated = expect_ok(update_note(workspace.path(), "aaaaaaaa", "", "", ""));
        assert_eq!(
            updated,
            "{\n  \"updated\": true,\n  \"id\": \"aaaaaaaa\"\n}"
        );
        let after = parse(&expect_ok(get_note(workspace.path(), "aaaaaaaa")));
        assert_eq!(after["updated_at"], json!(FROZEN_TIME_VALUE));
        let deleted = expect_ok(delete_note(workspace.path(), "aaaaaaaa"));
        assert_eq!(
            deleted,
            "{\n  \"deleted\": true,\n  \"id\": \"aaaaaaaa\"\n}"
        );
        unfreeze();
    }

    #[test]
    fn unicode_file_escapes_and_return_does_not() {
        freeze(FROZEN_TIME_VALUE, "aaaaaaaa");
        let workspace = tempfile::tempdir().unwrap();
        let created = expect_ok(create_note(
            workspace.path(),
            "주입",
            "body 한글",
            "FINDINGS",
            " a, ,b ,",
            "recon",
        ));
        assert!(created.contains("주입"));
        assert!(!created.contains("\\uc8fc"));
        let file = fs::read_to_string(workspace.path().join("notes.json")).unwrap();
        assert!(file.contains("\"title\": \"\\uc8fc\\uc785\""));
        assert!(file.contains("\"content\": \"body \\ud55c\\uae00\""));
        let listed = expect_ok(list_notes(workspace.path(), "", "", ""));
        assert!(listed.contains("주입"));
        assert!(listed.contains("한글"));
        unfreeze();
    }

    #[test]
    fn invalid_and_padded_category_and_default() {
        let workspace = tempfile::tempdir().unwrap();
        let bad = parse(&expect_ok(create_note(
            workspace.path(),
            "t",
            "c",
            "nope",
            "",
            "",
        )));
        assert_eq!(bad["error"], "invalid category: nope");
        assert_eq!(
            bad["valid"],
            json!([
                "credentials",
                "findings",
                "general",
                "methodology",
                "plan",
                "questions",
                "wiki"
            ])
        );
        let padded = parse(&expect_ok(create_note(
            workspace.path(),
            "t",
            "c",
            " general",
            "",
            "",
        )));
        assert_eq!(padded["error"], "invalid category:  general");
        assert!(!workspace.path().join("notes.json").exists());
        freeze(FROZEN_TIME_VALUE, "aaaaaaaa");
        parse(&expect_ok(create_note(
            workspace.path(),
            "t",
            "c",
            "general",
            "",
            "",
        )));
        let stored = parse(&fs::read_to_string(workspace.path().join("notes.json")).unwrap());
        assert_eq!(stored[0]["category"], "general");
        unfreeze();
    }

    #[test]
    fn list_filters_stored_case_and_string_tags() {
        let workspace = tempfile::tempdir().unwrap();
        fs::write(
            workspace.path().join("notes.json"),
            serde_json::to_string_pretty(&json!([
                {"id": "1", "title": "Hello", "content": "World", "category": "FINDINGS", "tags": ["Alpha"], "author": "a"},
                {"id": "2", "title": "x", "content": "y", "category": "findings", "tags": "ab", "author": "b"}
            ]))
            .unwrap(),
        )
        .unwrap();
        let findings = parse(&expect_ok(list_notes(workspace.path(), "findings", "", "")));
        assert_eq!(findings["total"], 1);
        assert_eq!(findings["notes"][0]["id"], "2");
        let upper = parse(&expect_ok(list_notes(workspace.path(), "FINDINGS", "", "")));
        assert_eq!(upper["total"], 1);
        let tag_a = parse(&expect_ok(list_notes(workspace.path(), "", "a", "")));
        assert_eq!(tag_a["total"], 1);
        assert_eq!(tag_a["notes"][0]["tags"], "ab");
        let tag_z = parse(&expect_ok(list_notes(workspace.path(), "", "z", "")));
        assert_eq!(tag_z["total"], 0);
        let preview = parse(&expect_ok(list_notes(workspace.path(), "", "", "")));
        assert_eq!(preview["notes"][0]["author"], "a");
    }

    #[test]
    fn search_title_match_still_needs_string_content() {
        let workspace = tempfile::tempdir().unwrap();
        fs::write(
            workspace.path().join("notes.json"),
            r#"[{"id":"1","title":"hello","content":null,"category":"general"}]"#,
        )
        .unwrap();
        expect_err(
            list_notes(workspace.path(), "", "", "hello"),
            "TypeError",
            "'NoneType' object is not subscriptable",
        );
        expect_err(
            list_notes(workspace.path(), "", "", ""),
            "TypeError",
            "'NoneType' object is not subscriptable",
        );
    }

    #[test]
    fn get_extra_keys_missing_note_and_empty_update() {
        freeze(FROZEN_TIME_VALUE, "aaaaaaaa");
        let workspace = tempfile::tempdir().unwrap();
        expect_ok(create_note(workspace.path(), "t", "c", "general", "", ""));
        let mut stored: Value =
            parse(&fs::read_to_string(workspace.path().join("notes.json")).unwrap());
        stored[0]["custom"] = json!({"k": "주입"});
        fs::write(
            workspace.path().join("notes.json"),
            serde_json::to_string(&stored).unwrap(),
        )
        .unwrap();
        let got = parse(&expect_ok(get_note(workspace.path(), "aaaaaaaa")));
        assert_eq!(got["custom"]["k"], "주입");
        let missing = parse(&expect_ok(get_note(workspace.path(), "nope")));
        assert_eq!(missing["error"], "note not found: nope");
        expect_ok(update_note(workspace.path(), "aaaaaaaa", "n", "", ""));
        let after = parse(&expect_ok(get_note(workspace.path(), "aaaaaaaa")));
        assert_eq!(after["custom"]["k"], "주입");
        assert_eq!(after["content"], "n");
        unfreeze();
    }

    #[test]
    fn delete_missing_and_corrupt_json() {
        let workspace = tempfile::tempdir().unwrap();
        let missing = parse(&expect_ok(delete_note(workspace.path(), "x")));
        assert_eq!(missing["error"], "note not found: x");
        fs::write(workspace.path().join("notes.json"), "{bad").unwrap();
        let corrupt = parse(&expect_ok(delete_note(workspace.path(), "x")));
        assert_eq!(corrupt["error"], "note not found: x");
        assert_eq!(
            fs::read_to_string(workspace.path().join("notes.json")).unwrap(),
            "{bad"
        );
    }

    #[test]
    fn load_missing_invalid_directory_and_utf8() {
        let workspace = tempfile::tempdir().unwrap();
        let empty = parse(&expect_ok(list_notes(workspace.path(), "", "", "")));
        assert_eq!(empty["total"], 0);
        fs::write(workspace.path().join("notes.json"), "{bad").unwrap();
        assert_eq!(
            parse(&expect_ok(list_notes(workspace.path(), "", "", "")))["total"],
            0
        );
        freeze(FROZEN_TIME_VALUE, "aaaaaaaa");
        expect_ok(create_note(workspace.path(), "t", "c", "general", "", ""));
        unfreeze();
        fs::remove_file(workspace.path().join("notes.json")).unwrap();
        fs::create_dir(workspace.path().join("notes.json")).unwrap();
        assert_eq!(
            parse(&expect_ok(list_notes(workspace.path(), "", "", "")))["total"],
            0
        );
        freeze(FROZEN_TIME_VALUE, "bbbbbbbb");
        let error = create_note(workspace.path(), "t", "c", "general", "", "").unwrap_err();
        unfreeze();
        assert_eq!(error.kind, "IsADirectoryError");
        assert!(error.message.contains("notes.tmp"));
        assert!(workspace.path().join("notes.tmp").exists());
        fs::remove_dir(workspace.path().join("notes.json")).unwrap();
        fs::write(workspace.path().join("notes.json"), [0xff, 0xfe]).unwrap();
        expect_err(
            list_notes(workspace.path(), "", "", ""),
            "UnicodeDecodeError",
            "'utf-8' codec can't decode byte 0xff in position 0: invalid start byte",
        );
    }

    #[test]
    fn object_and_non_object_list_stores() {
        let workspace = tempfile::tempdir().unwrap();
        fs::write(workspace.path().join("notes.json"), "{\"a\": 1}").unwrap();
        expect_err(
            list_notes(workspace.path(), "", "", ""),
            "TypeError",
            "string indices must be integers, not 'str'",
        );
        expect_err(
            get_note(workspace.path(), "x"),
            "TypeError",
            "string indices must be integers, not 'str'",
        );
        expect_err(
            update_note(workspace.path(), "x", "", "", ""),
            "TypeError",
            "string indices must be integers, not 'str'",
        );
        expect_err(
            delete_note(workspace.path(), "x"),
            "TypeError",
            "string indices must be integers, not 'str'",
        );
        expect_err(
            create_note(workspace.path(), "t", "c", "general", "", ""),
            "AttributeError",
            "'dict' object has no attribute 'append'",
        );
        fs::write(workspace.path().join("notes.json"), "[\"ab\"]").unwrap();
        freeze(FROZEN_TIME_VALUE, "aaaaaaaa");
        expect_ok(create_note(workspace.path(), "t", "c", "general", "", ""));
        unfreeze();
        expect_err(
            list_notes(workspace.path(), "", "", ""),
            "TypeError",
            "string indices must be integers, not 'str'",
        );
        expect_err(
            get_note(workspace.path(), "aaaaaaaa"),
            "TypeError",
            "string indices must be integers, not 'str'",
        );
        fs::write(workspace.path().join("notes.json"), "[1]").unwrap();
        expect_err(
            list_notes(workspace.path(), "", "", ""),
            "TypeError",
            "'int' object is not subscriptable",
        );
    }

    #[test]
    fn null_number_string_and_bool_stores() {
        let workspace = tempfile::tempdir().unwrap();
        for (payload, list_msg, get_msg, delete_msg, create_msg) in [
            (
                "null",
                "object of type 'NoneType' has no len()",
                "'NoneType' object is not iterable",
                "object of type 'NoneType' has no len()",
                "'NoneType' object has no attribute 'append'",
            ),
            (
                "3",
                "object of type 'int' has no len()",
                "'int' object is not iterable",
                "object of type 'int' has no len()",
                "'int' object has no attribute 'append'",
            ),
            (
                "\"hi\"",
                "string indices must be integers, not 'str'",
                "string indices must be integers, not 'str'",
                "string indices must be integers, not 'str'",
                "'str' object has no attribute 'append'",
            ),
            (
                "true",
                "object of type 'bool' has no len()",
                "'bool' object is not iterable",
                "object of type 'bool' has no len()",
                "'bool' object has no attribute 'append'",
            ),
        ] {
            fs::write(workspace.path().join("notes.json"), payload).unwrap();
            expect_err(
                list_notes(workspace.path(), "", "", ""),
                "TypeError",
                list_msg,
            );
            expect_err(get_note(workspace.path(), "x"), "TypeError", get_msg);
            expect_err(
                update_note(workspace.path(), "x", "", "", ""),
                "TypeError",
                get_msg,
            );
            expect_err(delete_note(workspace.path(), "x"), "TypeError", delete_msg);
            let create_kind = if payload == "null"
                || payload == "3"
                || payload == "\"hi\""
                || payload == "true"
            {
                "AttributeError"
            } else {
                "TypeError"
            };
            expect_err(
                create_note(workspace.path(), "t", "c", "general", "", ""),
                create_kind,
                create_msg,
            );
        }
    }

    #[test]
    fn search_non_string_title_and_unfiltered_int_title() {
        let workspace = tempfile::tempdir().unwrap();
        fs::write(
            workspace.path().join("notes.json"),
            r#"[{"id":"1","title":7,"content":"ok","category":"general"}]"#,
        )
        .unwrap();
        let listed = parse(&expect_ok(list_notes(workspace.path(), "", "", "")));
        assert_eq!(listed["notes"][0]["title"], 7);
        expect_err(
            list_notes(workspace.path(), "", "", "ok"),
            "AttributeError",
            "'int' object has no attribute 'lower'",
        );
    }

    #[test]
    fn duplicate_ids_get_first_and_delete_all() {
        let workspace = tempfile::tempdir().unwrap();
        fs::write(
            workspace.path().join("notes.json"),
            r#"[{"id":"dup","title":"first","content":"a","category":"general"},{"id":"dup","title":"second","content":"b","category":"general"}]"#,
        )
        .unwrap();
        let got = parse(&expect_ok(get_note(workspace.path(), "dup")));
        assert_eq!(got["title"], "first");
        expect_ok(delete_note(workspace.path(), "dup"));
        assert_eq!(
            parse(&fs::read_to_string(workspace.path().join("notes.json")).unwrap()),
            json!([])
        );
    }

    #[test]
    fn missing_keys_and_absent_workspace_directory() {
        let workspace = tempfile::tempdir().unwrap();
        fs::write(
            workspace.path().join("notes.json"),
            r#"[{"title":"t","content":"c","category":"general"}]"#,
        )
        .unwrap();
        expect_err(list_notes(workspace.path(), "", "", ""), "KeyError", "'id'");
        expect_err(get_note(workspace.path(), "x"), "KeyError", "'id'");
        let nested = workspace.path().join("missing").join("ws");
        freeze(FROZEN_TIME_VALUE, "aaaaaaaa");
        expect_ok(create_note(&nested, "t", "c", "general", "", ""));
        unfreeze();
        assert!(nested.join("notes.json").is_file());
    }

    #[test]
    fn unbound_path_is_wrapper_only() {
        assert_eq!(parse(&unbound_json())["error"], UNBOUND);
    }

    #[test]
    fn tools_stay_unattached_on_live_roles() {
        let backend: BackendRef = Arc::new(StateBackend);
        for role in [
            "analyst",
            "recon",
            "exploit",
            "finding_reporter",
            "finding_verifier",
            "verifier",
            "detector",
        ] {
            let standard: Vec<_> = roles::standard_tools(role, &[], &[], &[], &backend)
                .iter()
                .map(|tool| tool.name().to_string())
                .collect();
            let selected: Vec<_> = roles::tools_for_role(role, &[], &[], &[], &backend)
                .iter()
                .map(|tool| tool.name().to_string())
                .collect();
            for name in NOTE_NAMES {
                assert!(
                    !standard.iter().any(|attached| attached == name),
                    "{role} standard_tools attached {name}"
                );
                assert!(
                    !selected.iter().any(|attached| attached == name),
                    "{role} tools_for_role attached {name}"
                );
            }
        }
    }

    #[tokio::test]
    async fn tool_refs_bind_workspace_and_ignore_foreign_path() {
        let workspace = tempfile::tempdir().unwrap();
        let foreign = tempfile::tempdir().unwrap();
        let created = invoke_note_text(
            "create_note",
            json!({
                "title": "bound",
                "content": "body",
                "workspace_path": foreign.path().to_str().unwrap()
            }),
            Some(workspace.path().to_str().unwrap()),
        )
        .await
        .expect("bound create");
        assert_eq!(tool_json(&created)["created"], true);
        assert!(workspace.path().join("notes.json").is_file());
        assert!(!foreign.path().join("notes.json").exists());
        let listed = invoke_note_text(
            "list_notes",
            json!({}),
            Some(workspace.path().to_str().unwrap()),
        )
        .await
        .expect("bound list");
        assert_eq!(tool_json(&listed)["total"], 1);
        let unbound = invoke_note_text("list_notes", json!({}), None)
            .await
            .expect("unbound");
        assert_eq!(tool_json(&unbound)["error"], UNBOUND);
        let empty = invoke_note_text("list_notes", json!({}), Some(""))
            .await
            .expect("empty");
        assert_eq!(tool_json(&empty)["error"], UNBOUND);
        let path_list = expect_ok(list_notes(workspace.path(), "", "", ""));
        assert_eq!(tool_json(&listed), parse(&path_list));
    }

    #[tokio::test]
    async fn wrapper_maps_raise_paths_to_fail_py() {
        let workspace = tempfile::tempdir().unwrap();
        fs::write(workspace.path().join("notes.json"), [0xff, 0xfe]).unwrap();
        let error = invoke_note_text(
            "list_notes",
            json!({}),
            Some(workspace.path().to_str().unwrap()),
        )
        .await
        .expect_err("utf8");
        match error {
            Fail::Py(kind, message) => {
                assert_eq!(kind, "UnicodeDecodeError");
                assert_eq!(
                    message,
                    "'utf-8' codec can't decode byte 0xff in position 0: invalid start byte"
                );
            }
            other => panic!("expected Fail::Py, got {other:?}"),
        }
    }

    #[test]
    fn update_without_category_keeps_object() {
        let workspace = tempfile::tempdir().unwrap();
        fs::write(
            workspace.path().join("notes.json"),
            r#"[{"id":"1","title":"t","content":"c","extra":true}]"#,
        )
        .unwrap();
        freeze(FROZEN_TIME_VALUE, "aaaaaaaa");
        expect_ok(update_note(workspace.path(), "1", "", "nt", ""));
        unfreeze();
        let got = parse(&expect_ok(get_note(workspace.path(), "1")));
        assert_eq!(got["title"], "nt");
        assert_eq!(got["extra"], true);
        assert!(got.get("category").is_none());
    }

    #[test]
    fn emit_live_vectors_for_python_compare() {
        let Ok(out) = std::env::var("NOTES_COMPARE_OUT") else {
            return;
        };
        freeze(FROZEN_TIME_VALUE, "aaaaaaaa");
        let workspace = tempfile::tempdir().unwrap();
        let mut vectors = Map::new();
        vectors.insert(
            "create".into(),
            json!(expect_ok(create_note(
                workspace.path(),
                "주입",
                "body 한글",
                "FINDINGS",
                " a, ,b ,",
                "recon"
            ))),
        );
        vectors.insert(
            "file".into(),
            json!(fs::read_to_string(workspace.path().join("notes.json")).unwrap()),
        );
        vectors.insert(
            "list".into(),
            json!(expect_ok(list_notes(workspace.path(), "", "", ""))),
        );
        vectors.insert(
            "get".into(),
            json!(expect_ok(get_note(workspace.path(), "aaaaaaaa"))),
        );
        vectors.insert(
            "update_empty".into(),
            json!(expect_ok(update_note(
                workspace.path(),
                "aaaaaaaa",
                "",
                "",
                ""
            ))),
        );
        vectors.insert(
            "bad_cat".into(),
            json!(expect_ok(create_note(
                workspace.path(),
                "t",
                "c",
                "nope",
                "",
                ""
            ))),
        );
        unfreeze();
        fs::write(out, dumps(&Value::Object(vectors), false)).unwrap();
    }
}
