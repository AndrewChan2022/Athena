pub mod linear_solver;
pub mod multigrid;
pub mod sparse_matrix;
pub use linear_solver::*;
pub use multigrid::{Multigrid, Poisson3};
pub use sparse_matrix::{Csr, Jacobi};
