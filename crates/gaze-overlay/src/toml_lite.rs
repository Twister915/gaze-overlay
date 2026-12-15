//! Owned TOML document model on top of `toml`'s parser.
//!
//! The workspace enables `toml` with `features = ["std", "parse"]` only; `toml::Table` and
//! `toml::Value` exist only with the `serde` feature, so the parse-only API
//! (`toml::de::DeTable::parse`) is converted into this small owned model. Keys come out
//! sorted (`toml` is built without `preserve_order`).

use std::fmt;
use std::str::FromStr;

use toml::de::{DeTable, DeValue};

/// A TOML value.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    /// String.
    String(String),
    /// Integer (64-bit).
    Integer(i64),
    /// Float (may be inf/nan as TOML allows).
    Float(f64),
    /// Boolean.
    Boolean(bool),
    /// Date/time, kept as text (unused by the config).
    Datetime(String),
    /// Array.
    Array(Vec<Value>),
    /// Table.
    Table(Table),
}

impl Value {
    /// The string, if this is one.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s),
            _ => None,
        }
    }

    /// The integer, if this is one.
    pub fn as_integer(&self) -> Option<i64> {
        match self {
            Self::Integer(n) => Some(*n),
            _ => None,
        }
    }

    /// The float, if this is one.
    pub fn as_float(&self) -> Option<f64> {
        match self {
            Self::Float(x) => Some(*x),
            _ => None,
        }
    }

    /// The boolean, if this is one.
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Boolean(b) => Some(*b),
            _ => None,
        }
    }

    /// True if this is a table.
    pub fn is_table(&self) -> bool {
        matches!(self, Self::Table(_))
    }

    /// The table, if this is one.
    pub fn as_table(&self) -> Option<&Table> {
        match self {
            Self::Table(t) => Some(t),
            _ => None,
        }
    }

    /// TOML type name.
    pub fn type_str(&self) -> &'static str {
        match self {
            Self::String(_) => "string",
            Self::Integer(_) => "integer",
            Self::Float(_) => "float",
            Self::Boolean(_) => "boolean",
            Self::Datetime(_) => "datetime",
            Self::Array(_) => "array",
            Self::Table(_) => "table",
        }
    }
}

/// A TOML table (keys sorted, as produced by the parser).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Table(Vec<(String, Value)>);

impl Table {
    /// Value for `key`.
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.0.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    /// Number of keys.
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// True if empty.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Keys (sorted).
    pub fn keys(&self) -> impl Iterator<Item = &String> {
        self.0.iter().map(|(k, _)| k)
    }

    /// Iterates `(key, value)` pairs (sorted by key).
    pub fn iter(&self) -> impl Iterator<Item = (&String, &Value)> {
        self.0.iter().map(|(k, v)| (k, v))
    }
}

impl<'a> IntoIterator for &'a Table {
    type Item = (&'a String, &'a Value);
    type IntoIter = std::iter::Map<std::slice::Iter<'a, (String, Value)>, fn(&'a (String, Value)) -> (&'a String, &'a Value)>;
    fn into_iter(self) -> Self::IntoIter {
        fn pair(e: &(String, Value)) -> (&String, &Value) {
            (&e.0, &e.1)
        }
        self.0.iter().map(pair as fn(&'a (String, Value)) -> (&'a String, &'a Value))
    }
}

/// Parse failure (message includes the location).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseError(pub String);

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0.trim_end())
    }
}

impl std::error::Error for ParseError {}

fn convert_value(v: &DeValue<'_>) -> Result<Value, ParseError> {
    Ok(match v {
        DeValue::String(s) => Value::String(s.to_string()),
        DeValue::Integer(i) => Value::Integer(
            i64::from_str_radix(i.as_str(), i.radix()).map_err(|_| ParseError(format!("integer {i} is out of range")))?,
        ),
        DeValue::Float(x) => Value::Float(x.as_str().parse::<f64>().map_err(|_| ParseError(format!("invalid float {x}")))?),
        DeValue::Boolean(b) => Value::Boolean(*b),
        DeValue::Datetime(d) => Value::Datetime(d.to_string()),
        DeValue::Array(a) => Value::Array(a.iter().map(|e| convert_value(e.get_ref())).collect::<Result<_, _>>()?),
        DeValue::Table(t) => Value::Table(convert_table(t)?),
    })
}

fn convert_table(t: &DeTable<'_>) -> Result<Table, ParseError> {
    let mut out = Vec::with_capacity(t.len());
    for (k, v) in t {
        out.push((k.get_ref().to_string(), convert_value(v.get_ref())?));
    }
    Ok(Table(out))
}

impl FromStr for Table {
    type Err = ParseError;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let doc = DeTable::parse(s).map_err(|e| ParseError(e.to_string()))?;
        convert_table(doc.get_ref())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_all_types_in_order() {
        let t: Table = r#"
            b = 2
            a = "x"
            [sec]
            f = 1.5
            hex = 0xff
            under = 1_000
            inf = inf
            yes = true
            arr = [1, 2]
            when = 1979-05-27
            [sec.inner]
            k = 1
        "#
        .parse()
        .unwrap();
        let keys: Vec<&String> = t.iter().map(|(k, _)| k).collect();
        assert_eq!(keys, ["a", "b", "sec"], "sorted");
        let sec = t.get("sec").and_then(Value::as_table).unwrap();
        assert_eq!(sec.get("f").and_then(Value::as_float), Some(1.5));
        assert_eq!(sec.get("hex").and_then(Value::as_integer), Some(255));
        assert_eq!(sec.get("under").and_then(Value::as_integer), Some(1000));
        assert_eq!(sec.get("inf").and_then(Value::as_float), Some(f64::INFINITY));
        assert_eq!(sec.get("yes").and_then(Value::as_bool), Some(true));
        assert_eq!(sec.get("arr").map(Value::type_str), Some("array"));
        assert_eq!(sec.get("when").map(Value::type_str), Some("datetime"));
        assert_eq!(sec.get("inner").and_then(Value::as_table).map(Table::len), Some(1));
        assert_eq!(t.get("a").and_then(Value::as_str), Some("x"));
        assert!(t.get("missing").is_none());
    }

    #[test]
    fn errors() {
        assert!("a = = 1".parse::<Table>().is_err());
        assert!("a = 1\na = 2".parse::<Table>().is_err(), "duplicate keys are rejected");
        assert!("a = 99999999999999999999".parse::<Table>().is_err());
        assert!("".parse::<Table>().unwrap().is_empty());
    }
}
