//! Solve the same non-eigenmode right hand side with CG and MGPCG.
use athena_impulse::linear::*;
use std::time::Instant;

fn main() {
    println!("side,unknowns,method,iterations,relative_residual,elapsed_ms");
    for n in [7, 15, 31, 63] {
        let grid = Poisson3::new(n).unwrap();
        let size = grid.dimension();
        let b: Vec<_> = (0..size).map(|i| 1.0 + ((i * 31) % 97) as f64 / 97.0).collect();
        for name in ["CG", "MGPCG"] {
            let mut x = vec![0.0; size];
            let start = Instant::now();
            let result = if name == "CG" {
                cg(&grid, &b, &mut x, Tolerance::default())
            } else {
                pcg(&grid, &mut Multigrid::new(grid).unwrap(), &b, &mut x, Tolerance::default())
            }
            .unwrap();
            let millis = start.elapsed().as_secs_f64() * 1000.0;
            assert!(result.converged);
            println!(
                "{n},{size},{name},{},{:.3e},{millis:.3}",
                result.iterations,
                result.residual / result.initial_residual
            );
        }
    }
}
