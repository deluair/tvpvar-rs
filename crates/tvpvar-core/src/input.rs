//! Chronological rectangular CSV and JSON. Never collapse interior time gaps.
use crate::M;
use serde_json::Value;
use std::{collections::HashSet, path::Path};

#[derive(Default, Clone, Copy)]
pub enum Missing {
    #[default]
    Reject,
    Carry,
}

pub struct Panel {
    pub names: Vec<String>,
    pub dates: Vec<String>,
    pub values: M,
    pub carried: usize,
}

fn absent(s: &str) -> bool {
    ["", ".", "nan", "na", "n/a", "null"]
        .iter()
        .any(|a| s.eq_ignore_ascii_case(a))
}

fn json_rows(bytes: &[u8]) -> Result<Vec<Vec<String>>, String> {
    let doc: Value = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
    let records = doc.as_array().ok_or("expected JSON array")?;
    let keys = records
        .first()
        .and_then(Value::as_object)
        .map(|o| o.keys().cloned().collect::<Vec<_>>());
    let mut rows = Vec::new();
    if let Some(k) = &keys {
        rows.push(k.clone());
    }
    let cell = |v: &Value| match v {
        Value::String(s) => Ok(s.trim().to_owned()),
        Value::Number(n) => Ok(n.to_string()),
        Value::Null => Ok(String::new()),
        _ => Err("expected scalar JSON cell".to_owned()),
    };
    for r in records {
        let row = match (&keys, r) {
            (Some(k), Value::Object(o)) if o.keys().all(|s| k.contains(s)) => {
                k.iter().map(|s| cell(&r[s])).collect::<Result<_, _>>()?
            }
            (None, Value::Array(a)) => a.iter().map(cell).collect::<Result<_, _>>()?,
            _ => return Err("inconsistent JSON records or unexpected key".into()),
        };
        rows.push(row);
    }
    Ok(rows)
}

pub fn read(path: impl AsRef<Path>, columns: &[&str], missing: Missing) -> Result<Panel, String> {
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    let bytes = bytes.strip_prefix(&[239, 187, 191]).unwrap_or(&bytes);
    let mut rows = if bytes.iter().find(|b| !b.is_ascii_whitespace()) == Some(&b'[') {
        json_rows(bytes)?
    } else {
        csv::ReaderBuilder::new()
            .has_headers(false)
            .trim(csv::Trim::All)
            .from_reader(bytes)
            .records()
            .map(|r| {
                r.map(|r| r.iter().map(String::from).collect())
                    .map_err(|e| e.to_string())
            })
            .collect::<Result<Vec<_>, _>>()?
    };
    let first = rows.first().ok_or("empty input")?;
    let width = first.len();
    let header = first
        .iter()
        .all(|s| !s.is_empty() && s.parse::<f64>().is_err() && !absent(s));
    let labels = if header {
        rows.remove(0)
    } else {
        (0..width).map(|i| i.to_string()).collect()
    };
    if rows.is_empty() || labels.iter().collect::<HashSet<_>>().len() != width {
        return Err("expected observations and unique column names".into());
    }
    let date = header
        .then(|| {
            labels.iter().position(|s| {
                matches!(
                    s.to_lowercase().as_str(),
                    "date" | "quarter" | "observation_date" | "sasdate" | "time"
                )
            })
        })
        .flatten();
    let selected = if columns.is_empty() {
        (0..width).filter(|&i| Some(i) != date).collect::<Vec<_>>()
    } else {
        columns
            .iter()
            .map(|s| {
                labels
                    .iter()
                    .position(|v| v == s)
                    .ok_or_else(|| format!("unknown column {s}"))
            })
            .collect::<Result<Vec<_>, _>>()?
    };
    if selected.is_empty() || selected.iter().collect::<HashSet<_>>().len() != selected.len() {
        return Err("expected distinct numeric columns".into());
    }
    let mut values = M::zeros(rows.len(), selected.len());
    let mut dates = Vec::new();
    let mut seen = HashSet::new();
    let mut carried = 0;
    for (i, row) in rows.iter().enumerate() {
        if row.len() != width {
            return Err(format!("ragged data at row {i}"));
        }
        if let Some(d) = date {
            if absent(&row[d]) || !seen.insert(&row[d]) {
                return Err(format!("missing or duplicate date at row {i}"));
            }
            dates.push(row[d].clone());
        }
        for (j, &c) in selected.iter().enumerate() {
            let v = &row[c];
            values[(i, j)] = if absent(v) && i > 0 && matches!(missing, Missing::Carry) {
                carried += 1;
                values[(i - 1, j)]
            } else {
                v.parse::<f64>()
                    .ok()
                    .filter(|x| x.is_finite())
                    .ok_or_else(|| {
                        format!("missing or invalid value at row {i}, column {}", labels[c])
                    })?
            };
        }
    }
    Ok(Panel {
        names: selected.iter().map(|&j| labels[j].clone()).collect(),
        dates,
        values,
        carried,
    })
}
