//! Makes a published ONNX model loadable by the in-box Windows ML runtime without changing
//! what it computes.
//!
//! The in-box runtime on Windows 11 24H2/25H2 is ONNX Runtime 1.17 (max IR version 9, max
//! `ai.onnx` opset 20). Current Qualcomm AI Hub exports are IR 10 / opset 21 and keep their
//! weights in a separate `.data` file, which Windows ML cannot resolve (it hands ONNX Runtime a
//! model without a path). [`prepare_for_inbox_runtime`] therefore:
//!
//! 1. inlines every external initializer (`data_location = EXTERNAL`) as `raw_data`, byte for
//!    byte;
//! 2. lowers `ir_version` 10 to 9 when no 4-bit tensor types (the only IR 10 addition) appear in
//!    the initializers;
//! 3. lowers the default-domain opset 21 to 20 only when every operator in the graph is on an
//!    allowlist of operators whose opset-21 revision added tensor types and nothing else (or that
//!    did not change at all), so the computation is identical.
//!
//! Everything else (graph, node order, attributes, weights) is copied verbatim. This is a tiny
//! hand-written protobuf pass, not a general converter: it refuses anything it does not
//! understand ([`PrepError`]).

use std::path::Path;

/// Why a model could not be prepared.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum PrepError {
    /// The bytes are not a well-formed protobuf message of the expected shape.
    #[error("malformed ONNX protobuf: {0}")]
    Malformed(&'static str),
    /// An external-data reference points outside the data file or uses an unsupported key.
    #[error("external data for initializer {name:?}: {why}")]
    ExternalData {
        /// Initializer name.
        name: String,
        /// What was wrong.
        why: String,
    },
    /// The model needs a newer runtime and cannot be lowered safely.
    #[error("cannot lower the model for the in-box runtime: {0}")]
    NotLowerable(String),
}

/// What [`prepare_for_inbox_runtime`] did.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PrepReport {
    /// IR version before / after.
    pub ir_version: (u64, u64),
    /// Default-domain opset before / after.
    pub opset: (u64, u64),
    /// Number of initializers whose external data was inlined.
    pub inlined_initializers: usize,
    /// Bytes inlined.
    pub inlined_bytes: usize,
    /// Distinct operator types in the main graph, sorted.
    pub op_types: Vec<String>,
}

/// Highest IR version the in-box runtime accepts.
pub const INBOX_MAX_IR_VERSION: u64 = 9;
/// Highest `ai.onnx` opset the in-box runtime accepts.
pub const INBOX_MAX_OPSET: u64 = 20;

/// Operators whose opset-21 schema differs from their opset-20 schema only by added tensor
/// types (int4/uint4 and friends), or that did not change in opset 21 at all. Lowering a model
/// stamped 21 to 20 is exact when it uses only these. Deliberately excluded: GroupNormalization
/// (semantics changed in 21), QuantizeLinear / DequantizeLinear / QLinearMatMul (blocked
/// quantization), and control flow (If / Loop / Scan, whose subgraphs this pass does not walk).
const OPSET21_SAFE_OPS: &[&str] = &[
    "Abs", "Add", "AveragePool", "BatchNormalization", "Cast", "Clip", "Concat", "Constant",
    "ConstantOfShape", "Conv", "ConvTranspose", "Div", "Exp", "Flatten", "Gather", "Gemm",
    "GlobalAveragePool", "HardSigmoid", "HardSwish", "Identity", "LeakyRelu", "MatMul", "Max",
    "MaxPool", "Min", "Mul", "Neg", "PRelu", "Pad", "Pow", "ReduceMax", "ReduceMean", "ReduceSum",
    "Relu", "Reshape", "Resize", "Shape", "Sigmoid", "Slice", "Softmax", "Split", "Sqrt",
    "Squeeze", "Sub", "Tanh", "Transpose", "Unsqueeze",
];

/// Why the in-box runtime would refuse `model` as is (IR version, opset, external weights), or
/// `None` if it looks loadable. Only the top-level message and the initializer headers are read.
pub fn inbox_incompatibility(model: &[u8]) -> Option<String> {
    let fields = match parse_fields(model) {
        Ok(f) => f,
        Err(e) => return Some(e.to_string()),
    };
    let mut problems = Vec::new();
    for f in &fields {
        match (f.number, &f.value) {
            (1, Value::Varint(ir)) if *ir > INBOX_MAX_IR_VERSION => problems.push(format!("IR version {ir} > {INBOX_MAX_IR_VERSION}")),
            (8, Value::Bytes(r)) => {
                if let Ok((domain, v)) = parse_opset(&model[r.clone()])
                    && (domain.is_empty() || domain == "ai.onnx")
                    && v > INBOX_MAX_OPSET
                {
                    problems.push(format!("opset {v} > {INBOX_MAX_OPSET}"));
                }
            }
            (7, Value::Bytes(r)) => {
                let g = &model[r.clone()];
                let external = parse_fields(g).ok().is_some_and(|gf| {
                    gf.iter().any(|t| match (t.number, &t.value) {
                        (5, Value::Bytes(tr)) => parse_fields(&g[tr.clone()])
                            .ok()
                            .is_some_and(|tf| tf.iter().any(|x| x.number == 14 && x.value == Value::Varint(1))),
                        _ => false,
                    })
                });
                if external {
                    problems.push("weights stored in an external .data file".to_string());
                }
            }
            _ => {}
        }
    }
    (!problems.is_empty()).then(|| problems.join(", "))
}

/// Reads `model_path` (and any external data it references, resolved relative to the model's
/// directory) and returns a self-contained model the in-box runtime can load.
pub fn prepare_file(model_path: &Path) -> Result<(Vec<u8>, PrepReport), std::io::Error> {
    let bytes = std::fs::read(model_path)?;
    let dir = model_path.parent().map(Path::to_path_buf).unwrap_or_default();
    let mut cache: Vec<(String, Vec<u8>)> = Vec::new();
    let mut load = |location: &str| -> Result<Vec<u8>, String> {
        if location.contains("..") || Path::new(location).is_absolute() {
            return Err(format!("refusing external data location {location:?}"));
        }
        if let Some((_, d)) = cache.iter().find(|(l, _)| l == location) {
            return Ok(d.clone());
        }
        let d = std::fs::read(dir.join(location)).map_err(|e| format!("{location}: {e}"))?;
        cache.push((location.to_string(), d.clone()));
        Ok(d)
    };
    prepare_for_inbox_runtime(&bytes, &mut load).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
}

/// Core of [`prepare_file`]: `external(location)` returns the contents of an external data file.
pub fn prepare_for_inbox_runtime(
    model: &[u8],
    external: &mut dyn FnMut(&str) -> Result<Vec<u8>, String>,
) -> Result<(Vec<u8>, PrepReport), PrepError> {
    let mut report = PrepReport::default();
    let fields = parse_fields(model)?;

    // Pass 1: inspect.
    let mut ir = 0u64;
    let mut opset = None;
    let mut graph = None;
    for f in &fields {
        match (f.number, &f.value) {
            (1, Value::Varint(v)) => ir = *v,
            (7, Value::Bytes(r)) => graph = Some(r.clone()),
            (8, Value::Bytes(r)) => {
                let (domain, version) = parse_opset(&model[r.clone()])?;
                if domain.is_empty() || domain == "ai.onnx" {
                    opset = Some(version);
                }
            }
            _ => {}
        }
    }
    let graph = graph.ok_or(PrepError::Malformed("model has no graph"))?;
    let opset = opset.ok_or(PrepError::Malformed("model has no default-domain opset"))?;
    let graph_bytes = &model[graph];
    let mut ops: Vec<String> = Vec::new();
    let mut max_dtype = 0u64;
    for f in parse_fields(graph_bytes)? {
        match (f.number, &f.value) {
            (1, Value::Bytes(r)) => {
                for nf in parse_fields(&graph_bytes[r.clone()])? {
                    if let (4, Value::Bytes(op)) = (nf.number, &nf.value) {
                        let op = std::str::from_utf8(&graph_bytes[r.start + op.start..r.start + op.end])
                            .map_err(|_| PrepError::Malformed("op_type is not UTF-8"))?;
                        if !ops.iter().any(|o| o == op) {
                            ops.push(op.to_string());
                        }
                    }
                }
            }
            (5, Value::Bytes(r)) => {
                for tf in parse_fields(&graph_bytes[r.clone()])? {
                    if let (2, Value::Varint(t)) = (tf.number, &tf.value) {
                        max_dtype = max_dtype.max(*t);
                    }
                }
            }
            (15, _) => return Err(PrepError::NotLowerable("sparse initializers are not supported".into())),
            _ => {}
        }
    }
    ops.sort();
    report.op_types = ops.clone();

    let new_ir = if ir > INBOX_MAX_IR_VERSION {
        // IR 10 added UINT4 (21) and INT4 (22) tensor types; nothing else that a plain graph uses.
        if ir == 10 && max_dtype < 21 {
            INBOX_MAX_IR_VERSION
        } else {
            return Err(PrepError::NotLowerable(format!("IR version {ir} (tensor data type up to {max_dtype})")));
        }
    } else {
        ir
    };
    let new_opset = if opset > INBOX_MAX_OPSET {
        let unsafe_ops: Vec<&String> = ops.iter().filter(|o| !OPSET21_SAFE_OPS.contains(&o.as_str())).collect();
        if opset == 21 && unsafe_ops.is_empty() {
            INBOX_MAX_OPSET
        } else {
            return Err(PrepError::NotLowerable(format!("opset {opset} with operators {unsafe_ops:?}")));
        }
    } else {
        opset
    };
    report.ir_version = (ir, new_ir);
    report.opset = (opset, new_opset);

    // Pass 2: rewrite.
    let mut out = Vec::with_capacity(model.len());
    for f in &fields {
        match (f.number, &f.value) {
            (1, Value::Varint(_)) => {
                put_key(&mut out, 1, 0);
                put_varint(&mut out, new_ir);
            }
            (8, Value::Bytes(r)) => {
                let (domain, version) = parse_opset(&model[r.clone()])?;
                if (domain.is_empty() || domain == "ai.onnx") && version != new_opset {
                    let mut m = Vec::new();
                    if !domain.is_empty() {
                        put_bytes(&mut m, 1, domain.as_bytes());
                    }
                    put_key(&mut m, 2, 0);
                    put_varint(&mut m, new_opset);
                    put_bytes(&mut out, 8, &m);
                } else {
                    out.extend_from_slice(&model[f.span.clone()]);
                }
            }
            (7, Value::Bytes(r)) => {
                let g = rewrite_graph(&model[r.clone()], external, &mut report)?;
                put_bytes(&mut out, 7, &g);
            }
            _ => out.extend_from_slice(&model[f.span.clone()]),
        }
    }
    Ok((out, report))
}

fn rewrite_graph(
    graph: &[u8],
    external: &mut dyn FnMut(&str) -> Result<Vec<u8>, String>,
    report: &mut PrepReport,
) -> Result<Vec<u8>, PrepError> {
    let mut out = Vec::with_capacity(graph.len());
    for f in parse_fields(graph)? {
        match (f.number, &f.value) {
            (5, Value::Bytes(r)) => {
                let t = rewrite_tensor(&graph[r.clone()], external, report)?;
                put_bytes(&mut out, 5, &t);
            }
            _ => out.extend_from_slice(&graph[f.span.clone()]),
        }
    }
    Ok(out)
}

fn rewrite_tensor(
    tensor: &[u8],
    external: &mut dyn FnMut(&str) -> Result<Vec<u8>, String>,
    report: &mut PrepReport,
) -> Result<Vec<u8>, PrepError> {
    let fields = parse_fields(tensor)?;
    let is_external = fields.iter().any(|f| f.number == 14 && matches!(f.value, Value::Varint(1)));
    if !is_external {
        return Ok(tensor.to_vec());
    }
    let mut name = String::new();
    let (mut location, mut offset, mut length) = (None, 0usize, None);
    for f in &fields {
        match (f.number, &f.value) {
            (8, Value::Bytes(r)) => name = String::from_utf8_lossy(&tensor[r.clone()]).into_owned(),
            (13, Value::Bytes(r)) => {
                let (mut key, mut value) = (String::new(), String::new());
                for kv in parse_fields(&tensor[r.clone()])? {
                    if let Value::Bytes(s) = &kv.value {
                        let s = String::from_utf8_lossy(&tensor[r.start + s.start..r.start + s.end]).into_owned();
                        match kv.number {
                            1 => key = s,
                            2 => value = s,
                            _ => {}
                        }
                    }
                }
                let num = |v: &str| v.parse::<usize>().map_err(|_| format!("bad {key} {v:?}"));
                match key.as_str() {
                    "location" => location = Some(value),
                    "offset" => offset = num(&value).map_err(|why| PrepError::ExternalData { name: name.clone(), why })?,
                    "length" => {
                        length = Some(num(&value).map_err(|why| PrepError::ExternalData { name: name.clone(), why })?)
                    }
                    "checksum" => {}
                    other => {
                        return Err(PrepError::ExternalData { name, why: format!("unsupported key {other:?}") });
                    }
                }
            }
            _ => {}
        }
    }
    let location =
        location.ok_or_else(|| PrepError::ExternalData { name: name.clone(), why: "no location".into() })?;
    let data = external(&location).map_err(|why| PrepError::ExternalData { name: name.clone(), why })?;
    let end = match length {
        Some(l) => offset.checked_add(l),
        None => Some(data.len()),
    };
    let bytes = end
        .filter(|&e| e <= data.len() && offset <= e)
        .map(|e| &data[offset..e])
        .ok_or_else(|| PrepError::ExternalData { name: name.clone(), why: format!("range out of bounds ({} bytes)", data.len()) })?;
    let mut out = Vec::with_capacity(tensor.len() + bytes.len() + 8);
    for f in &fields {
        if f.number != 13 && f.number != 14 {
            out.extend_from_slice(&tensor[f.span.clone()]);
        }
    }
    put_bytes(&mut out, 9, bytes);
    report.inlined_initializers += 1;
    report.inlined_bytes += bytes.len();
    Ok(out)
}

fn parse_opset(m: &[u8]) -> Result<(String, u64), PrepError> {
    let (mut domain, mut version) = (String::new(), 0);
    for f in parse_fields(m)? {
        match (f.number, &f.value) {
            (1, Value::Bytes(r)) => domain = String::from_utf8_lossy(&m[r.clone()]).into_owned(),
            (2, Value::Varint(v)) => version = *v,
            _ => {}
        }
    }
    Ok((domain, version))
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Value {
    Varint(u64),
    /// Payload range of a length-delimited field (relative to the parsed slice).
    Bytes(std::ops::Range<usize>),
    Fixed,
}

#[derive(Debug, Clone)]
struct Field {
    number: u64,
    value: Value,
    /// Whole field (key + payload) range.
    span: std::ops::Range<usize>,
}

fn read_varint(b: &[u8], p: &mut usize) -> Result<u64, PrepError> {
    let mut v = 0u64;
    for shift in (0..64).step_by(7) {
        let byte = *b.get(*p).ok_or(PrepError::Malformed("truncated varint"))?;
        *p += 1;
        v |= u64::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return Ok(v);
        }
    }
    Err(PrepError::Malformed("varint too long"))
}

fn parse_fields(b: &[u8]) -> Result<Vec<Field>, PrepError> {
    let mut out = Vec::new();
    let mut p = 0;
    while p < b.len() {
        let start = p;
        let key = read_varint(b, &mut p)?;
        let number = key >> 3;
        let value = match key & 7 {
            0 => Value::Varint(read_varint(b, &mut p)?),
            1 => {
                p = p.checked_add(8).filter(|&e| e <= b.len()).ok_or(PrepError::Malformed("truncated fixed64"))?;
                Value::Fixed
            }
            2 => {
                let len = usize::try_from(read_varint(b, &mut p)?).map_err(|_| PrepError::Malformed("length overflow"))?;
                let end = p.checked_add(len).filter(|&e| e <= b.len()).ok_or(PrepError::Malformed("truncated field"))?;
                let r = p..end;
                p = end;
                Value::Bytes(r)
            }
            5 => {
                p = p.checked_add(4).filter(|&e| e <= b.len()).ok_or(PrepError::Malformed("truncated fixed32"))?;
                Value::Fixed
            }
            _ => return Err(PrepError::Malformed("unsupported wire type")),
        };
        if number == 0 {
            return Err(PrepError::Malformed("field number 0"));
        }
        out.push(Field { number, value, span: start..p });
    }
    Ok(out)
}

fn put_varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn put_key(out: &mut Vec<u8>, number: u64, wire: u64) {
    put_varint(out, (number << 3) | wire);
}

fn put_bytes(out: &mut Vec<u8>, number: u64, bytes: &[u8]) {
    put_key(out, number, 2);
    put_varint(out, bytes.len() as u64);
    out.extend_from_slice(bytes);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tensor_external(name: &str, offset: usize, len: usize) -> Vec<u8> {
        let mut t = Vec::new();
        put_key(&mut t, 1, 0);
        put_varint(&mut t, len as u64 / 4); // dims
        put_key(&mut t, 2, 0);
        put_varint(&mut t, 1); // FLOAT
        put_bytes(&mut t, 8, name.as_bytes());
        for (k, v) in [("location", "w.data".to_string()), ("offset", offset.to_string()), ("length", len.to_string())] {
            let mut kv = Vec::new();
            put_bytes(&mut kv, 1, k.as_bytes());
            put_bytes(&mut kv, 2, v.as_bytes());
            put_bytes(&mut t, 13, &kv);
        }
        put_key(&mut t, 14, 0);
        put_varint(&mut t, 1);
        t
    }

    fn model(ir: u64, opset: u64, ops: &[&str], tensors: &[Vec<u8>]) -> Vec<u8> {
        let mut g = Vec::new();
        for op in ops {
            let mut n = Vec::new();
            put_bytes(&mut n, 1, b"x");
            put_bytes(&mut n, 4, op.as_bytes());
            put_bytes(&mut g, 1, &n);
        }
        put_bytes(&mut g, 2, b"main_graph");
        for t in tensors {
            put_bytes(&mut g, 5, t);
        }
        let mut m = Vec::new();
        put_key(&mut m, 1, 0);
        put_varint(&mut m, ir);
        put_bytes(&mut m, 2, b"producer");
        put_bytes(&mut m, 7, &g);
        let mut o = Vec::new();
        put_bytes(&mut o, 1, b"");
        put_key(&mut o, 2, 0);
        put_varint(&mut o, opset);
        put_bytes(&mut m, 8, &o);
        m
    }

    #[test]
    fn varint_roundtrip() {
        for v in [0u64, 1, 127, 128, 300, 1 << 35, u64::MAX] {
            let mut b = Vec::new();
            put_varint(&mut b, v);
            let mut p = 0;
            assert_eq!(read_varint(&b, &mut p).unwrap(), v);
            assert_eq!(p, b.len());
        }
        assert!(read_varint(&[0x80], &mut 0).is_err());
    }

    #[test]
    fn inlines_and_lowers() {
        let data: Vec<u8> = (0..32u8).collect();
        let m = model(10, 21, &["Conv", "PRelu", "Pad"], &[tensor_external("w", 8, 16)]);
        let mut ext = |loc: &str| if loc == "w.data" { Ok(data.clone()) } else { Err("missing".to_string()) };
        let (out, rep) = prepare_for_inbox_runtime(&m, &mut ext).unwrap();
        assert_eq!(rep.ir_version, (10, 9));
        assert_eq!(rep.opset, (21, 20));
        assert_eq!(rep.inlined_initializers, 1);
        assert_eq!(rep.inlined_bytes, 16);
        assert_eq!(rep.op_types, vec!["Conv", "PRelu", "Pad"].into_iter().map(String::from).collect::<Vec<_>>().tap_sort());
        // Re-parse the result: no external markers, raw_data holds bytes 8..24.
        let top = parse_fields(&out).unwrap();
        assert!(matches!(top[0].value, Value::Varint(9)));
        let g = top.iter().find(|f| f.number == 7).unwrap();
        let Value::Bytes(gr) = &g.value else { panic!() };
        let gb = &out[gr.clone()];
        let t = parse_fields(gb).unwrap().into_iter().find(|f| f.number == 5).unwrap();
        let Value::Bytes(tr) = t.value else { panic!() };
        let tb = &gb[tr];
        let tf = parse_fields(tb).unwrap();
        assert!(!tf.iter().any(|f| f.number == 13 || f.number == 14));
        let raw = tf.iter().find(|f| f.number == 9).unwrap();
        let Value::Bytes(rr) = &raw.value else { panic!() };
        assert_eq!(&tb[rr.clone()], &data[8..24]);
        // Producer string preserved; opset rewritten.
        let o = top.iter().find(|f| f.number == 8).unwrap();
        let Value::Bytes(or) = &o.value else { panic!() };
        assert_eq!(parse_opset(&out[or.clone()]).unwrap(), (String::new(), 20));
        // The pre-check flags the original and accepts the result.
        let why = inbox_incompatibility(&m).unwrap();
        assert!(why.contains("IR version 10") && why.contains("opset 21") && why.contains("external"), "{why}");
        assert_eq!(inbox_incompatibility(&out), None);
        assert!(inbox_incompatibility(b"\x0a\x09").is_some());
        // Idempotent on an already-prepared model.
        let (again, rep2) = prepare_for_inbox_runtime(&out, &mut ext).unwrap();
        assert_eq!(again, out);
        assert_eq!(rep2.inlined_initializers, 0);
    }

    #[test]
    fn refuses_unsafe_lowering() {
        let mut ext = |_: &str| Ok(vec![0u8; 64]);
        let m = model(10, 21, &["Conv", "GroupNormalization"], &[]);
        assert!(matches!(prepare_for_inbox_runtime(&m, &mut ext), Err(PrepError::NotLowerable(_))));
        let m = model(11, 20, &["Conv"], &[]);
        assert!(matches!(prepare_for_inbox_runtime(&m, &mut ext), Err(PrepError::NotLowerable(_))));
        let m = model(10, 22, &["Conv"], &[]);
        assert!(matches!(prepare_for_inbox_runtime(&m, &mut ext), Err(PrepError::NotLowerable(_))));
        // Out-of-range external data.
        let m = model(9, 17, &["Conv"], &[tensor_external("w", 60, 16)]);
        assert!(matches!(prepare_for_inbox_runtime(&m, &mut ext), Err(PrepError::ExternalData { .. })));
        // Garbage.
        assert!(prepare_for_inbox_runtime(&[0x0a, 0x05, 1], &mut ext).is_err());
        // Old models pass through untouched.
        let m = model(8, 13, &["Conv"], &[]);
        let (out, rep) = prepare_for_inbox_runtime(&m, &mut ext).unwrap();
        assert_eq!(out, m);
        assert_eq!((rep.ir_version, rep.opset), ((8, 8), (13, 13)));
    }

    trait TapSort {
        fn tap_sort(self) -> Self;
    }
    impl TapSort for Vec<String> {
        fn tap_sort(mut self) -> Self {
            self.sort();
            self
        }
    }
}
