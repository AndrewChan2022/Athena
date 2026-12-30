use super::{Operator, Preconditioner, SolveError};

/// Square compressed sparse rows. Each row has strictly increasing columns.
#[derive(Clone, Debug)]
pub struct Csr {
    offsets: Vec<usize>,
    columns: Vec<usize>,
    values: Vec<f64>,
}

impl Csr {
    pub fn from_triplets(n: usize, mut entries: Vec<(usize, usize, f64)>) -> Result<Self, SolveError> {
        if n == 0 || n == usize::MAX {
            return Err(SolveError::Dimension);
        }
        if entries.iter().any(|&(i, j, x)| i >= n || j >= n || !x.is_finite()) {
            return Err(SolveError::InvalidEntry);
        }
        entries.sort_by_key(|&(i, j, _)| (i, j));
        let mut offsets = vec![0; n + 1];
        let mut columns = Vec::new();
        let mut values = Vec::new();
        let mut iter = entries.into_iter().peekable();
        while let Some((i, j, mut value)) = iter.next() {
            while let Some((_, _, add)) = iter.next_if(|(r, c, _)| *r == i && *c == j) {
                value += add;
            }
            if !value.is_finite() {
                return Err(SolveError::NonFinite);
            }
            if value != 0.0 {
                offsets[i + 1] += 1;
                columns.push(j);
                values.push(value);
            }
        }
        for i in 0..n {
            offsets[i + 1] += offsets[i];
        }
        Ok(Self {
            offsets,
            columns,
            values,
        })
    }

    pub fn arrays(&self) -> (&[usize], &[usize], &[f64]) {
        (&self.offsets, &self.columns, &self.values)
    }

    pub fn jacobi(&self) -> Result<Jacobi, SolveError> {
        let mut inverse = Vec::with_capacity(self.dimension());
        for i in 0..self.dimension() {
            let row = self.offsets[i]..self.offsets[i + 1];
            let index = self.columns[row.clone()]
                .binary_search(&i)
                .map_err(|_| SolveError::NonPositivePreconditioner)?;
            let value = self.values[row.start + index].recip();
            if !value.is_finite() || value <= 0.0 {
                return Err(SolveError::NonPositivePreconditioner);
            }
            inverse.push(value);
        }
        Ok(Jacobi {
            inverse,
        })
    }
}

impl Operator for Csr {
    fn dimension(&self) -> usize {
        self.offsets.len() - 1
    }

    fn apply(&self, input: &[f64], output: &mut [f64]) {
        assert_eq!(input.len(), self.dimension());
        assert_eq!(output.len(), self.dimension());
        for (i, out) in output.iter_mut().enumerate() {
            let mut sum = 0.0;
            for j in self.offsets[i]..self.offsets[i + 1] {
                sum += input[self.columns[j]] * self.values[j];
            }
            *out = sum;
        }
    }
}

pub struct Jacobi {
    inverse: Vec<f64>,
}

impl Preconditioner for Jacobi {
    fn apply_inverse(&mut self, residual: &[f64], output: &mut [f64]) {
        assert_eq!(residual.len(), self.inverse.len());
        assert_eq!(output.len(), self.inverse.len());
        for (i, x) in output.iter_mut().enumerate() {
            *x = residual[i] * self.inverse[i];
        }
    }
}
