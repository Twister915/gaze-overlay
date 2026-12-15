//! Feasibility probe: loads an ONNX model with the in-box Windows ML runtime, prints its
//! input/output descriptors and evaluates it on zero (or constant) inputs on the CPU and the GPU.
//!
//! Usage: winml_probe <model.onnx> [fill_value]

use std::time::Instant;

use windows::AI::MachineLearning::{
    LearningModel, LearningModelBinding, LearningModelDevice, LearningModelDeviceKind, LearningModelSession,
    TensorFeatureDescriptor, TensorFloat,
};
use windows::Win32::System::Com::{COINIT_MULTITHREADED, CoInitializeEx};
use windows::core::{HSTRING, Interface};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).expect("usage: winml_probe <model.onnx> [fill]");
    let fill: f32 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(0.0);
    // SAFETY: plain COM initialisation of this (main) thread for the process lifetime.
    let _ = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };

    let t = Instant::now();
    let model = match LearningModel::LoadFromFilePath(&HSTRING::from(path.as_str())) {
        Ok(m) => m,
        Err(e) => {
            println!("LOAD FAILED: {e} (hresult {:?})", e.code());
            return;
        }
    };
    println!("loaded in {:?}", t.elapsed());
    println!(
        "name={:?} author={:?} domain={:?} version={:?}",
        model.Name().unwrap_or_default(),
        model.Author().unwrap_or_default(),
        model.Domain().unwrap_or_default(),
        model.Version().unwrap_or_default()
    );
    let mut inputs = Vec::new();
    let ins = model.InputFeatures().unwrap();
    for i in 0..ins.Size().unwrap() {
        let d = ins.GetAt(i).unwrap();
        let name = d.Name().unwrap();
        let shape: Vec<i64> = match d.cast::<TensorFeatureDescriptor>() {
            Ok(td) => {
                let s = td.Shape().unwrap();
                (0..s.Size().unwrap()).map(|k| s.GetAt(k).unwrap()).collect()
            }
            Err(_) => vec![],
        };
        println!("input  {name}: kind={:?} shape={shape:?}", d.Kind().unwrap());
        inputs.push((name, shape));
    }
    let outs = model.OutputFeatures().unwrap();
    let mut outputs = Vec::new();
    for i in 0..outs.Size().unwrap() {
        let d = outs.GetAt(i).unwrap();
        let name = d.Name().unwrap();
        let shape: Vec<i64> = match d.cast::<TensorFeatureDescriptor>() {
            Ok(td) => {
                let s = td.Shape().unwrap();
                (0..s.Size().unwrap()).map(|k| s.GetAt(k).unwrap()).collect()
            }
            Err(_) => vec![],
        };
        println!("output {name}: kind={:?} shape={shape:?}", d.Kind().unwrap());
        outputs.push((name, shape));
    }

    for (label, kind) in [("Cpu", LearningModelDeviceKind::Cpu), ("DirectX", LearningModelDeviceKind::DirectX)] {
        println!("--- device {label}");
        let device = match LearningModelDevice::Create(kind) {
            Ok(d) => d,
            Err(e) => {
                println!("device create failed: {e}");
                continue;
            }
        };
        let t = Instant::now();
        let session = match LearningModelSession::CreateFromModelOnDevice(&model, &device) {
            Ok(s) => s,
            Err(e) => {
                println!("SESSION FAILED: {e} (hresult {:?})", e.code());
                continue;
            }
        };
        println!("session created in {:?}", t.elapsed());
        let binding = LearningModelBinding::CreateFromSession(&session).unwrap();
        for (name, shape) in &inputs {
            let shape: Vec<i64> = shape.iter().map(|&d| d.max(1)).collect();
            let n: i64 = shape.iter().product();
            let data = vec![fill; n as usize];
            let tensor = TensorFloat::CreateFromShapeArrayAndDataArray(&shape, &data).unwrap();
            binding.Bind(name, &tensor).unwrap();
        }
        for iter in 0..20 {
            let t = Instant::now();
            let r = match session.Evaluate(&binding, &HSTRING::from("probe")) {
                Ok(r) => r,
                Err(e) => {
                    println!("EVALUATE FAILED: {e} (hresult {:?})", e.code());
                    break;
                }
            };
            let dt = t.elapsed();
            if iter == 0 || iter == 19 {
                println!("evaluate #{iter}: {dt:?} succeeded={:?}", r.Succeeded());
            }
            if iter == 0 {
                let map = r.Outputs().unwrap();
                for (name, _) in &outputs {
                    let v = map.Lookup(name).unwrap();
                    if let Ok(tf) = v.cast::<TensorFloat>() {
                        let s = tf.Shape().unwrap();
                        let shape: Vec<i64> = (0..s.Size().unwrap()).map(|k| s.GetAt(k).unwrap()).collect();
                        let vv = tf.GetAsVectorView().unwrap();
                        let n = vv.Size().unwrap();
                        let first: Vec<f32> = (0..n.min(8)).map(|k| vv.GetAt(k).unwrap()).collect();
                        println!("  {name}: shape={shape:?} n={n} first={first:?}");
                    } else {
                        println!("  {name}: not a TensorFloat");
                    }
                }
            }
        }
    }
}
