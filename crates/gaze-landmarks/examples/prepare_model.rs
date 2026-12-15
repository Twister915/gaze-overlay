//! Turns a published ONNX model (possibly IR 10 / opset 21 with external `.data` weights) into a
//! single self-contained file the in-box Windows ML runtime can load. See
//! `gaze_landmarks::onnx_prep` for exactly what is (and is not) changed.
//!
//! Usage: prepare_model <published.onnx> <output.onnx>

use std::path::Path;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (Some(src), Some(dst)) = (args.get(1), args.get(2)) else {
        eprintln!("usage: prepare_model <published.onnx> <output.onnx>");
        std::process::exit(2);
    };
    match gaze_landmarks::onnx_prep::prepare_file(Path::new(src)) {
        Ok((bytes, report)) => {
            if let Err(e) = std::fs::write(dst, &bytes) {
                eprintln!("writing {dst}: {e}");
                std::process::exit(1);
            }
            println!("wrote {dst} ({} bytes)", bytes.len());
            println!("{report:#?}");
        }
        Err(e) => {
            eprintln!("{src}: {e}");
            std::process::exit(1);
        }
    }
}
