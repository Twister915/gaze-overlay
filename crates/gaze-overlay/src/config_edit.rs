//! Writes settings back into `config.toml` without disturbing the rest of the file.
//!
//! [`apply_edits`] changes one `key = value` line per edit and leaves everything else (comments,
//! blank lines, order, unknown keys, line endings) byte for byte as it was:
//!
//! * a key that is set is replaced in place, keeping its indentation and any trailing comment;
//! * otherwise its commented-out line (`# key = default`, as the template writes them) is
//!   uncommented and given the value;
//! * otherwise the line is added at the end of its section, or a new section is appended;
//! * a key set back to its default is commented out again (`# key = default`), so the default
//!   keeps coming from the code; a key that is not set stays as it is.
//!
//! The result is parsed again and checked (every edited key holds what was asked, or is unset);
//! when that fails nothing is written. [`write_edits`] writes atomically (temporary file, then
//! rename), and when the file changed on disk since it was read it applies the edits to what is
//! there now rather than overwriting someone else's changes.

use std::path::Path;

use crate::toml_lite::{Table, Value};

/// One change: `[section] key` gets `value` (TOML text, e.g. `0.5` or `"Ctrl+Alt+C"`), or goes
/// back to its default (`None`), which is written as `# key = default`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeyEdit {
    /// Section name without brackets.
    pub section: String,
    /// Key.
    pub key: String,
    /// New value as TOML text; `None` = the default.
    pub value: Option<String>,
    /// The default as TOML text (written in the comment when the key goes back to it).
    pub default: String,
}

impl KeyEdit {
    /// Sets `section.key` to `value` (TOML text).
    pub fn set(section: &str, key: &str, value: impl Into<String>, default: impl Into<String>) -> Self {
        Self { section: section.into(), key: key.into(), value: Some(value.into()), default: default.into() }
    }

    /// Puts `section.key` back to its default.
    pub fn reset(section: &str, key: &str, default: impl Into<String>) -> Self {
        Self { section: section.into(), key: key.into(), value: None, default: default.into() }
    }
}

/// A line split into its content and its terminator (`"\n"`, `"\r\n"` or `""` for the last).
#[derive(Debug, Clone)]
struct Line {
    text: String,
    end: &'static str,
}

fn split_lines(text: &str) -> Vec<Line> {
    let mut out = Vec::new();
    let mut rest = text;
    while !rest.is_empty() {
        match rest.find('\n') {
            Some(i) => {
                let (body, crlf) = match rest[..i].strip_suffix('\r') {
                    Some(b) => (b, true),
                    None => (&rest[..i], false),
                };
                out.push(Line { text: body.to_string(), end: if crlf { "\r\n" } else { "\n" } });
                rest = &rest[i + 1..];
            }
            None => {
                out.push(Line { text: rest.to_string(), end: "" });
                rest = "";
            }
        }
    }
    out
}

fn join_lines(lines: &[Line]) -> String {
    let mut s = String::new();
    for l in lines {
        s.push_str(&l.text);
        s.push_str(l.end);
    }
    s
}

/// The file's line ending: CRLF when most of its lines end that way.
fn newline_of(lines: &[Line]) -> &'static str {
    let crlf = lines.iter().filter(|l| l.end == "\r\n").count();
    let lf = lines.iter().filter(|l| l.end == "\n").count();
    if crlf > lf { "\r\n" } else { "\n" }
}

/// The section a header line opens (`[name]`, `[ name ]`, `["name"]`, with an optional comment).
fn header_name(line: &str) -> Option<String> {
    let t = line.trim_start();
    if !t.starts_with('[') || t.starts_with("[[") {
        return None;
    }
    let close = t.find(']')?;
    let name = t[1..close].trim();
    let name = name.strip_prefix('"').and_then(|n| n.strip_suffix('"')).unwrap_or(name);
    let name = name.strip_prefix('\'').and_then(|n| n.strip_suffix('\'')).unwrap_or(name);
    Some(name.to_string())
}

/// If `line` (without leading whitespace) is `key = ...` for this key (bare or quoted), the
/// byte offset just after the `=`.
fn key_value_start(line: &str, key: &str) -> Option<usize> {
    let rest = if let Some(r) = line.strip_prefix(key) {
        r
    } else if let Some(r) = line.strip_prefix('"').and_then(|r| r.strip_prefix(key)).and_then(|r| r.strip_prefix('"')) {
        r
    } else {
        line.strip_prefix('\'').and_then(|r| r.strip_prefix(key)).and_then(|r| r.strip_prefix('\''))?
    };
    let after = rest.trim_start();
    if !after.starts_with('=') {
        return None;
    }
    // The key must end where the `=` (or whitespace) starts, not run on (`opacity2 = `).
    Some(line.len() - after.len() + 1)
}

/// Where a value's trailing comment starts (the whitespace before the `#`), skipping `#` inside
/// strings. `None`: no comment. `Err` for multi-line strings, which this writer does not edit.
fn comment_start(value: &str) -> Result<Option<usize>, String> {
    let v = value.trim_start();
    if v.starts_with("\"\"\"") || v.starts_with("'''") {
        return Err("a multi-line string".into());
    }
    let mut in_basic = false;
    let mut in_literal = false;
    let mut escaped = false;
    for (i, c) in value.char_indices() {
        if in_basic {
            match (escaped, c) {
                (true, _) => escaped = false,
                (false, '\\') => escaped = true,
                (false, '"') => in_basic = false,
                _ => {}
            }
        } else if in_literal {
            if c == '\'' {
                in_literal = false;
            }
        } else {
            match c {
                '"' => in_basic = true,
                '\'' => in_literal = true,
                '#' => {
                    let ws = value[..i].len() - value[..i].trim_end().len();
                    return Ok(Some(i - ws));
                }
                _ => {}
            }
        }
    }
    Ok(None)
}

/// True if `value` (the text after `=`, possibly with a comment) is one valid TOML value.
fn parses_as_value(value: &str) -> bool {
    format!("x = {value}").parse::<Table>().is_ok()
}

/// What a line is, for one key in one section.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Found {
    /// `key = value` at this line.
    Active(usize),
    /// `# key = value` at this line.
    Commented(usize),
}

/// The lines `[start, end)` of `section` (after its header), if the file has it.
fn section_range(lines: &[Line], section: &str) -> Option<(usize, usize)> {
    let start = lines.iter().position(|l| header_name(&l.text).as_deref() == Some(section))? + 1;
    let end = lines[start..].iter().position(|l| header_name(&l.text).is_some()).map_or(lines.len(), |i| start + i);
    Some((start, end))
}

fn find_key(lines: &[Line], range: (usize, usize), key: &str) -> (Option<usize>, Option<usize>) {
    let mut active = None;
    let mut commented = None;
    for (i, l) in lines.iter().enumerate().take(range.1).skip(range.0) {
        let t = l.text.trim_start();
        if let Some(c) = t.strip_prefix('#') {
            let c = c.trim_start();
            if commented.is_none()
                && let Some(v) = key_value_start(c, key)
                && parses_as_value(&c[v..])
            {
                commented = Some(i);
            }
        } else if active.is_none() && key_value_start(t, key).is_some() {
            active = Some(i);
        }
    }
    (active, commented)
}

fn indent_of(s: &str) -> &str {
    &s[..s.len() - s.trim_start().len()]
}

/// Applies one edit to `lines`.
fn apply_one(lines: &mut Vec<Line>, e: &KeyEdit) -> Result<(), String> {
    let nl = newline_of(lines);
    let Some(range) = section_range(lines, &e.section) else {
        let Some(value) = &e.value else { return Ok(()) };
        // A new section at the end, after a blank line.
        if let Some(last) = lines.last_mut()
            && last.end.is_empty()
        {
            last.end = nl;
        }
        if lines.last().is_some_and(|l| !l.text.trim().is_empty()) {
            lines.push(Line { text: String::new(), end: nl });
        }
        lines.push(Line { text: format!("[{}]", e.section), end: nl });
        lines.push(Line { text: format!("{} = {value}", e.key), end: nl });
        return Ok(());
    };
    let (active, commented) = find_key(lines, range, &e.key);
    let found = active.map(Found::Active).or(commented.map(Found::Commented));
    match (found, &e.value) {
        (Some(Found::Active(i)), value) => {
            let line = &lines[i].text;
            let indent = indent_of(line).to_string();
            let body = line.trim_start();
            let v = key_value_start(body, &e.key).ok_or("internal: key line lost")?;
            let comment = match comment_start(&body[v..]).map_err(|what| format!("{}.{} holds {what}; edit it by hand", e.section, e.key))? {
                Some(c) => body[v + c..].to_string(),
                None => String::new(),
            };
            lines[i].text = match value {
                Some(value) => format!("{indent}{} = {value}{comment}", e.key),
                None => format!("{indent}# {} = {}{comment}", e.key, e.default),
            };
        }
        (Some(Found::Commented(i)), Some(value)) => {
            let indent = indent_of(&lines[i].text).to_string();
            lines[i].text = format!("{indent}{} = {value}", e.key);
        }
        // Back to the default and not set: nothing to do.
        (Some(Found::Commented(_)) | None, None) => {}
        (None, Some(value)) => {
            // After the last non-blank line of the section.
            let (start, end) = range;
            let at = (start..end).rev().find(|&i| !lines[i].text.trim().is_empty()).map_or(start, |i| i + 1);
            if at > 0 && lines[at - 1].end.is_empty() {
                lines[at - 1].end = nl;
            }
            lines.insert(at, Line { text: format!("{} = {value}", e.key), end: nl });
        }
    }
    Ok(())
}

/// `(byte-order mark or "", the rest)`.
fn split_bom(text: &str) -> (&'static str, &str) {
    match text.strip_prefix('\u{feff}') {
        Some(rest) => ("\u{feff}", rest),
        None => ("", text),
    }
}

fn table_value<'a>(t: &'a Table, section: &str, key: &str) -> Option<&'a Value> {
    t.get(section).and_then(Value::as_table).and_then(|s| s.get(key))
}

/// Applies `edits` to config text (see the module docs). `Err` when the text is not valid TOML
/// before or after, or an edit did not come out as asked; the caller then writes nothing.
pub fn apply_edits(text: &str, edits: &[KeyEdit]) -> Result<String, String> {
    text.parse::<Table>().map_err(|e| format!("config.toml is not valid TOML ({e}); fix or delete it first"))?;
    // A UTF-8 byte-order mark (Notepad may write one) is kept, but must not hide the first line.
    let (bom, text) = split_bom(text);
    let mut lines = split_lines(text);
    for e in edits {
        if let Some(v) = &e.value
            && (!parses_as_value(v) || v.contains('\n'))
        {
            return Err(format!("{}.{}: `{v}` is not a single TOML value", e.section, e.key));
        }
        apply_one(&mut lines, e)?;
    }
    let out = format!("{bom}{}", join_lines(&lines));
    let table: Table = out.parse().map_err(|e| format!("the edited config would not be valid TOML ({e}); nothing written"))?;
    for e in edits {
        // The last edit of a key wins.
        if edits.iter().rposition(|o| o.section == e.section && o.key == e.key) != edits.iter().position(|o| std::ptr::eq(o, e)) {
            continue;
        }
        let got = table_value(&table, &e.section, &e.key);
        let ok = match &e.value {
            Some(v) => {
                let want: Table = format!("x = {v}").parse().map_err(|err| format!("{}.{}: {err}", e.section, e.key))?;
                got == want.get("x")
            }
            None => got.is_none(),
        };
        if !ok {
            return Err(format!("{}.{} could not be written to config.toml (it is set in an unusual way there); edit it by hand", e.section, e.key));
        }
    }
    Ok(out)
}

/// [`apply_edits`] for the settings window: a file from an older template (no
/// [`crate::config::TEMPLATE_MARKER`] line) is first brought to the current one, keeping what
/// it means: the values the parser ignores there (see [`crate::config::unpinned_keys`]) are
/// commented out and the marker line is added at the top. Without edits the text is returned
/// as it is.
pub fn apply_settings_edits(text: &str, edits: &[KeyEdit]) -> Result<String, String> {
    if edits.is_empty() {
        return apply_edits(text, edits);
    }
    let unpinned = crate::config::unpinned_keys(text);
    let text = if text.contains(crate::config::TEMPLATE_MARKER) || text.parse::<Table>().is_err() {
        text.to_string()
    } else {
        let defaults = crate::config::Config::default();
        let resets: Vec<KeyEdit> = unpinned
            .iter()
            .map(|(s, k)| KeyEdit::reset(s, k, crate::config::value_text(&defaults, s, k).unwrap_or_default()))
            .collect();
        let settled = apply_edits(text, &resets)?;
        let nl = if settled.contains("\r\n") { "\r\n" } else { "\n" };
        if !unpinned.is_empty() {
            tracing::info!("config: moving the file to the current template; these keys held old defaults and are now commented out: {unpinned:?}");
        }
        // The marker goes after a byte-order mark, which must stay first.
        let (bom, settled) = split_bom(&settled);
        format!("{bom}{}{nl}{settled}", crate::config::TEMPLATE_MARKER)
    };
    apply_edits(&text, edits)
}

/// Writes `edits` into the file at `path`. `read` is the text this program last read from (or
/// wrote to) it: when the file holds something else now (edited meanwhile), the edits are
/// applied to the current contents instead. A missing file starts from `template`. Returns the
/// text written. Atomic: a temporary file next to it, then a rename.
pub fn write_edits(path: &Path, read: &str, template: &str, edits: &[KeyEdit]) -> Result<String, String> {
    let current = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => template.to_string(),
        Err(e) => return Err(format!("could not read {}: {e}", path.display())),
    };
    if current != read {
        tracing::info!("{} changed on disk since it was read; applying the settings to the current file", path.display());
    }
    let out = apply_settings_edits(&current, edits)?;
    if out != current {
        crate::saved::save_atomic(path, out.as_bytes()).map_err(|e| format!("could not write {}: {e}", path.display()))?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{Config, KEYS, default_config_text, parse_config, value_text};

    fn set(s: &str, k: &str, v: &str) -> KeyEdit {
        let d = value_text(&Config::default(), s, k).unwrap_or_else(|| "\"\"".into());
        KeyEdit::set(s, k, v, d)
    }

    fn reset(s: &str, k: &str) -> KeyEdit {
        KeyEdit::reset(s, k, value_text(&Config::default(), s, k).unwrap())
    }

    /// Every line of `a` except those at `changed` (0-based) is in `b` unchanged and in order.
    fn only_lines_changed(a: &str, b: &str) -> Vec<String> {
        let (la, lb): (Vec<&str>, Vec<&str>) = (a.split('\n').collect(), b.split('\n').collect());
        let mut diff = Vec::new();
        for (x, y) in la.iter().zip(&lb) {
            if x != y {
                diff.push(format!("{x} -> {y}"));
            }
        }
        if la.len() != lb.len() {
            diff.push(format!("{} -> {} lines", la.len(), lb.len()));
        }
        diff
    }

    #[test]
    fn every_key_round_trips_through_the_template() {
        let template = default_config_text();
        let changed = crate::config::tests::every_key_changed();
        let d = Config::default();
        for k in KEYS {
            let v = value_text(&changed, k.section, k.key).unwrap();
            let text = apply_edits(&template, &[set(k.section, k.key, &v)]).unwrap_or_else(|e| panic!("{}: {e}", k.name()));
            let (cfg, w) = parse_config(&text).unwrap();
            assert!(w.is_empty(), "{}: {w:?}", k.name());
            assert_eq!(value_text(&cfg, k.section, k.key).unwrap(), v, "{}", k.name());
            // Exactly one line changed: the key's own (commented or active) line, in place.
            let diff = only_lines_changed(&template, &text);
            assert_eq!(diff.len(), 1, "{}: {diff:?}", k.name());
            assert!(diff[0].ends_with(&format!("-> {} = {v}", k.key)), "{}: {diff:?}", k.name());
            // Back to the default: commented out again, the file means the defaults again.
            let back = apply_edits(&text, &[reset(k.section, k.key)]).unwrap();
            let (cfg, w) = parse_config(&back).unwrap();
            assert!(w.is_empty() && cfg == d, "{}: {w:?}", k.name());
            assert!(back.contains(&format!("\n# {} = {}", k.key, value_text(&d, k.section, k.key).unwrap())), "{}", k.name());
        }
        // All at once.
        let edits: Vec<KeyEdit> = KEYS.iter().map(|k| set(k.section, k.key, &value_text(&changed, k.section, k.key).unwrap())).collect();
        let text = apply_edits(&template, &edits).unwrap();
        assert_eq!(parse_config(&text).unwrap(), (changed, vec![]));
        let resets: Vec<KeyEdit> = KEYS.iter().map(|k| reset(k.section, k.key)).collect();
        let back = apply_edits(&text, &resets).unwrap();
        assert_eq!(parse_config(&back).unwrap(), (d, vec![]));
    }

    #[test]
    fn user_comments_order_and_unknown_keys_survive() {
        let text = "\
# My settings, do not lose this comment.
[overlay]
  opacity   =   0.3   # dimmer for Elden Ring
colormap = 'glow' # a '#' in a comment
mystery_key = 42

# tuning below
[heatmap]
# decay_seconds = 2.5
intensity = 1.5
[extra]
keep = \"me # not a comment\"
";
        let out = apply_edits(
            text,
            &[set("overlay", "opacity", "0.6"), set("heatmap", "decay_seconds", "4.0"), set("overlay", "colormap", "\"viridis\""), set("heatmap", "threshold", "0.1")],
        )
        .unwrap();
        assert_eq!(
            out,
            "\
# My settings, do not lose this comment.
[overlay]
  opacity = 0.6   # dimmer for Elden Ring
colormap = \"viridis\" # a '#' in a comment
mystery_key = 42

# tuning below
[heatmap]
decay_seconds = 4.0
intensity = 1.5
threshold = 0.1
[extra]
keep = \"me # not a comment\"
"
        );
        // Back to defaults: commented, comments and other keys kept.
        let back = apply_edits(&out, &[reset("overlay", "opacity"), reset("heatmap", "intensity"), reset("heatmap", "threshold")]).unwrap();
        assert!(back.contains("\n  # opacity = 0.75   # dimmer for Elden Ring\n"), "{back}");
        assert!(back.contains("\n# intensity = 1.0\n# threshold = 0.06\n"), "{back}");
        assert!(back.contains("mystery_key = 42") && back.contains("keep = \"me # not a comment\""));
        // A default for a key that is not set changes nothing.
        assert_eq!(apply_edits(text, &[reset("heatmap", "softness"), reset("tracking", "smoothing")]).unwrap(), text);
    }

    #[test]
    fn missing_sections_and_empty_files() {
        let out = apply_edits("", &[set("tracking", "smoothing", "0.7")]).unwrap();
        assert_eq!(out, "[tracking]\nsmoothing = 0.7\n");
        let out = apply_edits("[overlay]\nopacity = 0.5", &[set("hotkeys", "quit", "\"Ctrl+Alt+F4\""), set("overlay", "monitor", "1")]).unwrap();
        assert_eq!(out, "[overlay]\nopacity = 0.5\nmonitor = 1\n\n[hotkeys]\nquit = \"Ctrl+Alt+F4\"\n");
        // An empty section gets its first key right under the header.
        let out = apply_edits("[camera]\n\n[tracking]\n", &[set("camera", "device", "\"Logitech\"")]).unwrap();
        assert_eq!(out, "[camera]\ndevice = \"Logitech\"\n\n[tracking]\n");
        // Quoted headers and keys, spaces in headers.
        let out = apply_edits("[ \"overlay\" ]\n\"opacity\" = 0.1\n", &[set("overlay", "opacity", "0.2")]).unwrap();
        assert_eq!(out, "[ \"overlay\" ]\nopacity = 0.2\n");
    }

    #[test]
    fn line_endings_are_kept() {
        let crlf = "[overlay]\r\n# opacity = 0.75\r\ncolormap = \"inferno\"\r\n";
        let out = apply_edits(crlf, &[set("overlay", "opacity", "0.5"), set("overlay", "max_fps", "30"), set("debug", "record_dir", "'C:\\rec'")]).unwrap();
        assert_eq!(out, "[overlay]\r\nopacity = 0.5\r\ncolormap = \"inferno\"\r\nmax_fps = 30\r\n\r\n[debug]\r\nrecord_dir = 'C:\\rec'\r\n");
        assert!(!out.replace("\r\n", "").contains('\n'));
        let lf = "[overlay]\n# opacity = 0.75\n";
        assert_eq!(apply_edits(lf, &[set("overlay", "opacity", "0.5")]).unwrap(), "[overlay]\nopacity = 0.5\n");
        // No final newline: kept as it was when the last line is edited...
        assert_eq!(apply_edits("[overlay]\nopacity = 0.1", &[set("overlay", "opacity", "0.2")]).unwrap(), "[overlay]\nopacity = 0.2");
        // ...and added before a line appended after it.
        assert_eq!(apply_edits("[overlay]\r\nopacity = 0.1", &[set("overlay", "max_fps", "30")]).unwrap(), "[overlay]\r\nopacity = 0.1\r\nmax_fps = 30\r\n");
    }

    /// Notepad and other editors may save UTF-8 with a byte-order mark: the first section must
    /// still be found (not appended again, which would make the file invalid), and the mark kept.
    #[test]
    fn a_byte_order_mark_is_kept_and_does_not_hide_the_first_section() {
        let text = "\u{feff}[overlay]\r\nopacity = 0.5\r\n[heatmap]\r\n# intensity = 1.0\r\n";
        let out = apply_edits(text, &[set("overlay", "opacity", "0.6"), set("overlay", "max_fps", "30"), set("heatmap", "intensity", "2.0")]).unwrap();
        assert_eq!(out, "\u{feff}[overlay]\r\nopacity = 0.6\r\nmax_fps = 30\r\n[heatmap]\r\nintensity = 2.0\r\n");
        let (cfg, w) = parse_config(&out).unwrap();
        assert!(w.is_empty() && cfg.overlay.opacity == 0.6, "{w:?}");
        // A key on the very first line.
        assert_eq!(apply_edits("\u{feff}title = 1\n", &[set("overlay", "opacity", "0.6")]).unwrap(), "\u{feff}title = 1\n\n[overlay]\nopacity = 0.6\n");
        // An old-template file with a mark: the template marker goes after it.
        let out = apply_settings_edits("\u{feff}[overlay]\nopacity = 0.5\n", &[set("overlay", "opacity", "0.6")]).unwrap();
        assert_eq!(out, format!("\u{feff}{}\n[overlay]\nopacity = 0.6\n", crate::config::TEMPLATE_MARKER));
        assert!(parse_config(&out).unwrap().1.is_empty());
    }

    #[test]
    fn similar_names_and_prose_are_not_mistaken_for_the_key() {
        let text = "\
[heatmap]
# Heat below this is fully transparent...
# threshold of visibility = see the docs
# threshold_old = 1
threshold_x = 2
# threshold = 0.06
";
        let out = apply_edits(text, &[set("heatmap", "threshold", "0.2")]).unwrap();
        assert_eq!(out, text.replace("# threshold = 0.06", "threshold = 0.2"));
        // The same key in another section is left alone.
        let text = "[overlay]\nopacity = 0.5\n[heatmap]\n";
        let out = apply_edits(text, &[set("heatmap", "intensity", "2.0"), reset("overlay", "opacity")]).unwrap();
        assert_eq!(out, "[overlay]\n# opacity = 0.75\n[heatmap]\nintensity = 2.0\n");
    }

    #[test]
    fn refuses_what_it_cannot_do_safely() {
        assert!(apply_edits("[overlay\nopacity=", &[set("overlay", "opacity", "0.5")]).unwrap_err().contains("not valid TOML"));
        assert!(apply_edits("", &[set("overlay", "opacity", "0.5 0.6")]).is_err());
        assert!(apply_edits("", &[set("overlay", "opacity", "1\nx = 2")]).is_err());
        // A key set as a dotted key at the top level cannot be edited in its section.
        let e = apply_edits("overlay.opacity = 0.5\n", &[set("overlay", "opacity", "0.6")]).unwrap_err();
        assert!(e.contains("edit it by hand") || e.contains("not be valid"), "{e}");
        // Multi-line strings are left to the user.
        let e = apply_edits("[camera]\ndevice = \"\"\"\nLogitech\"\"\"\n", &[set("camera", "device", "\"x\"")]).unwrap_err();
        assert!(e.contains("multi-line"), "{e}");
    }

    #[test]
    fn old_template_files_are_brought_to_the_current_template_on_first_write() {
        use crate::config::{TEMPLATE_MARKER, parse_config_with_notes};
        // decay_seconds 2.5 and smoothing 0.5 are values the first template wrote: ignored.
        let old = "# my old file\r\n[heatmap]\r\ndecay_seconds = 2.5\r\nintensity = 3.0\r\n[tracking]\r\nsmoothing = 0.5\r\n";
        let (before, _, notes) = parse_config_with_notes(old).unwrap();
        assert!(!notes.is_empty());
        let out = apply_settings_edits(old, &[set("overlay", "opacity", "0.5")]).unwrap();
        assert!(out.starts_with(&format!("{TEMPLATE_MARKER}\r\n# my old file\r\n")), "{out}");
        assert!(out.contains("\r\n# decay_seconds = ") && out.contains("intensity = 3.0") && out.contains("\r\n# smoothing = "), "{out}");
        let (after, w, notes) = parse_config_with_notes(&out).unwrap();
        assert!(w.is_empty() && notes.is_empty(), "{w:?} {notes:?}");
        assert_eq!(after.heatmap, before.heatmap);
        assert_eq!(after.tracking, before.tracking);
        assert_eq!(after.overlay.opacity, 0.5);
        // Now an old default chosen on purpose stays.
        let out = apply_settings_edits(&out, &[set("heatmap", "decay_seconds", "2.5")]).unwrap();
        assert_eq!(parse_config_with_notes(&out).unwrap().0.heatmap.decay_seconds, 2.5);
        assert_eq!(out.matches(TEMPLATE_MARKER).count(), 1);
        // Nothing to write: nothing changes.
        assert_eq!(apply_settings_edits(old, &[]).unwrap(), old);
    }

    #[test]
    fn writes_atomically_and_respects_changes_on_disk() {
        let dir = std::env::temp_dir().join(format!("gaze-overlay-edit-{}-{:?}", std::process::id(), std::thread::current().id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("config.toml");
        let template = default_config_text();
        // Missing file: starts from the template.
        let written = write_edits(&path, "", &template, &[set("overlay", "opacity", "0.4")]).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), written);
        assert_eq!(parse_config(&written).unwrap().0.overlay.opacity, 0.4);
        // Someone edits the file meanwhile: their change is kept, ours applied on top.
        let theirs = written.replace("colormap = \"inferno\"", "colormap = \"glow\"");
        std::fs::write(&path, &theirs).unwrap();
        let out = write_edits(&path, &written, &template, &[set("overlay", "max_fps", "30")]).unwrap();
        let (cfg, _) = parse_config(&out).unwrap();
        assert_eq!((cfg.overlay.colormap.name(), cfg.overlay.max_fps, cfg.overlay.opacity), ("glow", 30, 0.4));
        assert!(!dir.join("config.toml.tmp").exists());
        // A refused edit writes nothing.
        std::fs::write(&path, "not = = toml").unwrap();
        assert!(write_edits(&path, &out, &template, &[set("overlay", "max_fps", "40")]).is_err());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "not = = toml");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
