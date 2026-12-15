//! `--setup`: validation of the camera set-up signature ([`SetupSignature`]) over the runs.
//!
//! Per run: the *run* signature as the tracker stores it (six reference-capture frames, then
//! one frame a second to the end of the collection), a *start* signature over the
//! reference-capture phase (`wait_reference`, else the first 45 collect frames), an *end*
//! signature over the last 45 collect frames, *windows* of 30 consecutive face frames through
//! the whole run, *live* checks (one frame per second; a single frame, and the last five such
//! frames) and exposure-altered windows. Each is compared with every run's run signature;
//! `--groups` gives the true set-up of every run.

use gaze_landmarks::{SetupAccumulator, SetupMatch, SetupSignature, SetupVerdict};

use crate::{Phase, Run, short};

fn merged<'a>(accs: impl Iterator<Item = &'a SetupAccumulator>) -> Option<SetupSignature> {
    let mut a = SetupAccumulator::new();
    accs.for_each(|x| a.merge(x));
    a.signature()
}

struct Sigs {
    /// The run signature as the tracker builds it.
    reference: Option<SetupSignature>,
    /// Reference-capture phase (or first 45 collect frames).
    start: Option<SetupSignature>,
    end: Option<SetupSignature>,
    windows: Vec<SetupSignature>,
    live1: Vec<SetupSignature>,
    live3: Vec<SetupSignature>,
    live5: Vec<SetupSignature>,
    dim: Vec<SetupSignature>,
}

fn signatures(run: &Run) -> Sigs {
    let s = &run.session;
    let face: Vec<usize> = (0..run.setup.len()).filter(|&i| run.setup[i].is_some()).collect();
    let acc = |i: usize| run.setup[i].as_ref().unwrap();
    let wait: Vec<usize> = face.iter().copied().filter(|&i| s.frames[i].phase == Phase::WaitReference).take(60).collect();
    let collect: Vec<usize> = face.iter().copied().filter(|&i| s.frames[i].phase == Phase::Collect).collect();
    let ref_idx: Vec<usize> = if wait.len() >= 10 { wait } else { collect.iter().copied().take(45).collect() };
    let start = merged(ref_idx.iter().map(|&i| acc(i)));
    // What the tracker stores with the run: the six reference-capture frames, then one frame a
    // second to the end of the collection.
    let first: Vec<usize> = ref_idx.iter().copied().take(6).collect();
    let last_collect = collect.last().copied().unwrap_or(0);
    let later = face.iter().copied().filter(|&i| first.last().is_some_and(|&f| i > f) && i <= last_collect).step_by(30);
    let reference = merged(first.iter().copied().chain(later).map(acc));
    let end = merged(collect.iter().rev().take(45).map(|&i| acc(i)));
    let windows = face.chunks(30).filter(|c| c.len() >= 15).filter_map(|c| merged(c.iter().map(|&i| acc(i)))).collect();
    let sparse: Vec<usize> = face.iter().copied().step_by(30).collect();
    let live1 = sparse.iter().filter_map(|&i| acc(i).signature()).collect();
    let live5 = sparse.windows(5).filter_map(|w| merged(w.iter().map(|&i| acc(i)))).collect();
    let live3 = sparse.windows(3).filter_map(|w| merged(w.iter().map(|&i| acc(i)))).collect();
    let dims: Vec<&SetupAccumulator> = run.setup_dim.iter().flatten().collect();
    let dim = dims.chunks(5).filter(|c| c.len() >= 3).filter_map(|c| merged(c.iter().copied())).collect();
    Sigs { reference, start, end, windows, live1, live3, live5, dim }
}

fn v(m: &SetupMatch) -> &'static str {
    match m.verdict {
        SetupVerdict::Same => "SAME",
        SetupVerdict::Different => "diff",
        SetupVerdict::Unsure => "uns?",
    }
}

#[derive(Default)]
struct Tally {
    /// [truth same?][verdict: same, unsure, different]
    n: [[usize; 3]; 2],
    /// Background scores by truth.
    scores: [Vec<f32>; 2],
    poses: [Vec<f32>; 2],
    /// Aim shift where the background matched (score >= 0.75), by truth.
    shifts: [Vec<f32>; 2],
}

impl Tally {
    fn add(&mut self, same: bool, m: &SetupMatch) {
        let k = usize::from(same);
        self.n[k][match m.verdict {
            SetupVerdict::Same => 0,
            SetupVerdict::Unsure => 1,
            SetupVerdict::Different => 2,
        }] += 1;
        if let Some(b) = m.background {
            self.scores[k].push(b);
            if b >= 0.75 {
                self.shifts[k].push(m.shift_magnitude());
            }
        }
        self.poses[k].push(m.pose_distance);
    }

    fn print(&self, name: &str) {
        let q = |v: &[f32], p: f32| {
            let mut s = v.to_vec();
            s.sort_by(f32::total_cmp);
            s.get(((s.len().max(1) - 1) as f32 * p).round() as usize).copied().unwrap_or(f32::NAN)
        };
        let [d, s] = &self.n;
        println!(
            "  {name:<34} true same: {:>4} same {:>4} unsure {:>4} DIFFERENT | true different: {:>4} SAME {:>4} unsure {:>4} different | bg score same min {:.2} p5 {:.2}, different max {:.2} p95 {:.2}; pose dist same max {:.2}, different min {:.2}; shift where bg >= 0.75: same max {:.1}% p95 {:.1}%, different min {:.1}% ({} pairs)",
            s[0],
            s[1],
            s[2],
            d[0],
            d[1],
            d[2],
            q(&self.scores[1], 0.0),
            q(&self.scores[1], 0.05),
            q(&self.scores[0], 1.0),
            q(&self.scores[0], 0.95),
            q(&self.poses[1], 1.0),
            q(&self.poses[0], 0.0),
            100.0 * q(&self.shifts[1], 1.0),
            100.0 * q(&self.shifts[1], 0.95),
            100.0 * q(&self.shifts[0], 0.0),
            self.shifts[0].len()
        );
    }
}

/// Prints the pairwise matrix, within-run stability and verdict counts.
pub fn study(runs: &[Run], groups: &[String]) {
    println!("\n##### camera set-up signature #####");
    let mut ms: Vec<f64> = runs.iter().flat_map(|r| r.setup_ms.iter().copied()).collect();
    ms.sort_by(f64::total_cmp);
    if !ms.is_empty() {
        println!("SetupAccumulator::add cost per frame: median {:.3} ms, p95 {:.3} ms", ms[ms.len() / 2], ms[ms.len() * 95 / 100]);
    }
    let sigs: Vec<Sigs> = runs.iter().map(signatures).collect();
    let all: Vec<&SetupSignature> = sigs.iter().filter_map(|s| s.reference.as_ref()).collect();
    if all.len() >= 2 {
        let t = std::time::Instant::now();
        let mut n = 0;
        for a in &all {
            for b in &all {
                std::hint::black_box(a.compare(b));
                n += 1;
            }
        }
        println!("SetupSignature::compare cost: {:.3} ms; encoded size {} bytes", t.elapsed().as_secs_f64() * 1e3 / f64::from(n), SetupSignature::ENCODED_LEN);
    }
    for (k, (r, s)) in runs.iter().zip(&sigs).enumerate() {
        match &s.reference {
            Some(g) => {
                let p = g.pose();
                println!(
                    "  {} [{}]: run signature over {} frames, {} textured background cells of 144; pose yaw {:.1} pitch {:.1} deg, eyes at ({:.2}, {:.2}), ln scale {:.2}; {} windows",
                    short(&r.session.name),
                    groups[k],
                    g.frames(),
                    g.textured_cells(),
                    p.yaw,
                    p.pitch,
                    p.position[0],
                    p.position[1],
                    p.log_scale,
                    s.windows.len()
                );
            }
            None => println!("  {}: no reference signature", short(&r.session.name)),
        }
    }
    // Pairwise matrix of references.
    println!("\nrun signature vs run signature: background match fraction / comparable cells / aim shift (% of width) / pose distance / verdict (row vs column)");
    print!("{:>8}", "");
    for r in runs {
        print!(" {:>28}", short(&r.session.name));
    }
    println!();
    let mut matrix = Tally::default();
    for (a, ra) in runs.iter().enumerate() {
        print!("{:>8}", short(&ra.session.name));
        for (b, sb) in sigs.iter().enumerate() {
            match (&sigs[a].reference, &sb.reference) {
                (Some(x), Some(y)) => {
                    let m = x.compare(y);
                    let bg = m.background.map_or("  -- ".to_string(), |s| format!("{s:.2}"));
                    print!(" {bg:>5}/{:>3}/{:>4.1}%/{:>3.1} {}", m.cells, 100.0 * m.shift_magnitude(), m.pose_distance, v(&m));
                    if a < b {
                        matrix.add(groups[a] == groups[b], &m);
                    }
                }
                _ => print!(" {:>28}", "n/a"),
            }
        }
        println!();
    }
    // Within run.
    println!("\nwithin run (start vs end; windows and live checks vs the run's own run signature):");
    for (r, s) in runs.iter().zip(&sigs) {
        let Some(rf) = &s.reference else { continue };
        let e = s.start.as_ref().zip(s.end.as_ref()).map(|(a, e)| a.compare(e));
        let stats = |list: &[SetupSignature]| {
            let ms: Vec<SetupMatch> = list.iter().map(|w| rf.compare(w)).collect();
            let count = |k: SetupVerdict| ms.iter().filter(|m| m.verdict == k).count();
            let min = ms.iter().filter_map(|m| m.background).fold(f32::INFINITY, f32::min);
            let pmax = ms.iter().map(|m| m.pose_distance).fold(0.0, f32::max);
            let smax = ms.iter().map(|m| m.shift_magnitude()).filter(|s| s.is_finite()).fold(0.0, f32::max);
            format!("{}/{}/{} (min bg {:.2}, max shift {:.1}%, max pose {:.1})", count(SetupVerdict::Same), count(SetupVerdict::Unsure), count(SetupVerdict::Different), min, 100.0 * smax, pmax)
        };
        println!(
            "  {}: start vs end {} | windows same/unsure/diff {} | live 1 frame {} | live 3 s {} | live 5 s {} | exposure-altered {}",
            short(&r.session.name),
            e.map_or("n/a".into(), |m| format!("{} {:.2}/{}/{:.1}%/{:.1}", v(&m), m.background.unwrap_or(f32::NAN), m.cells, 100.0 * m.shift_magnitude(), m.pose_distance)),
            stats(&s.windows),
            stats(&s.live1),
            stats(&s.live3),
            stats(&s.live5),
            stats(&s.dim)
        );
    }
    // Windows that do not read "same" against their own run.
    for (r, s) in runs.iter().zip(&sigs) {
        let Some(rf) = &s.reference else { continue };
        let face: Vec<usize> = (0..r.setup.len()).filter(|&i| r.setup[i].is_some()).collect();
        for (k, w) in s.windows.iter().enumerate() {
            let m = rf.compare(w);
            if m.verdict != SetupVerdict::Same {
                let p = w.pose();
                println!(
                    "    {} window {k} (frames {}.., {} frames): {} bg {:?} cells {} shift ({:.1}%, {:.1}%) pose dist {:.1} (yaw {:.0} pitch {:.0} eyes {:.2},{:.2})",
                    short(&r.session.name),
                    face.get(30 * k).copied().unwrap_or(0),
                    w.frames(),
                    v(&m),
                    m.background,
                    m.cells,
                    100.0 * m.shift[0],
                    100.0 * m.shift[1],
                    m.pose_distance,
                    p.yaw,
                    p.pitch,
                    p.position[0],
                    p.position[1]
                );
            }
        }
    }
    // Cross-run tallies: every signature kind of run b against run a's reference.
    println!("\nverdict counts against every run's run signature (pairs of different runs unless noted):");
    matrix.print("run vs run signature");
    let mut tallies: [(&str, Tally); 7] = [
        ("end vs run signature", Tally::default()),
        ("30-frame windows", Tally::default()),
        ("live, 1 frame", Tally::default()),
        ("live, 3 frames over 3 s", Tally::default()),
        ("live, 5 frames over 5 s", Tally::default()),
        ("exposure-altered windows", Tally::default()),
        ("windows, same run", Tally::default()),
    ];
    for (a, sa) in sigs.iter().enumerate() {
        let Some(rf) = &sa.reference else { continue };
        for (b, sb) in sigs.iter().enumerate() {
            let same = groups[a] == groups[b];
            if a == b {
                sb.windows.iter().for_each(|w| tallies[6].1.add(true, &rf.compare(w)));
                continue;
            }
            if let Some(e) = &sb.end {
                tallies[0].1.add(same, &rf.compare(e));
            }
            sb.windows.iter().for_each(|w| tallies[1].1.add(same, &rf.compare(w)));
            sb.live1.iter().for_each(|w| tallies[2].1.add(same, &rf.compare(w)));
            sb.live3.iter().for_each(|w| tallies[3].1.add(same, &rf.compare(w)));
            sb.live5.iter().for_each(|w| tallies[4].1.add(same, &rf.compare(w)));
            sb.dim.iter().for_each(|w| tallies[5].1.add(same, &rf.compare(w)));
        }
    }
    for (n, t) in &tallies {
        t.print(n);
    }
}
