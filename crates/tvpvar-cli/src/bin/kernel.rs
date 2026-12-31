use std::{
    hint::black_box,
    io::{Read, Write},
    time::Instant,
};
use tvpvar_core::{M, Responses};
fn main() {
    let threads: usize = std::env::args().nth(1).unwrap().parse().unwrap();
    let mut raw = Vec::new();
    std::io::stdin().read_to_end(&mut raw).unwrap();
    let v: Vec<_> = raw
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| f64::from_le_bytes(*b))
        .collect();
    const N: usize = 12;
    let inputs: Vec<_> = v
        .as_chunks::<{ N * (1 + 3 * N) }>()
        .0
        .iter()
        .map(|s| {
            let (b, a) = s.split_at(N * (1 + 2 * N));
            (
                M::from_column_slice(N, 1 + 2 * N, b),
                M::from_column_slice(N, N, a),
                Responses::new(N, 40),
            )
        })
        .collect();
    assert!(!inputs.is_empty());
    let mut inputs = inputs;
    let size = inputs.len().div_ceil(threads);
    for i in 0..11 {
        let now = Instant::now();
        std::thread::scope(|scope| {
            for batch in inputs.chunks_mut(size) {
                scope.spawn(move || {
                    for (b, a, r) in batch {
                        r.compute(black_box(b), a).unwrap();
                        black_box(&r);
                    }
                });
            }
        });
        let ns = now.elapsed().as_nanos();
        if i >= 2 {
            eprintln!("{ns}")
        }
    }
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    for (_, _, r) in inputs {
        for m in r.irf.iter().chain(&r.fevd) {
            for v in m.iter() {
                out.write_all(&v.to_le_bytes()).unwrap()
            }
        }
    }
    out.flush().unwrap();
}
