//! Named, single-assignment frame resources. Compilation needs no GPU.
use anyhow::{Context, Result, ensure};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;

type Name = &'static str;

#[derive(Debug, Clone)]
pub struct Pass<P, D> {
    pub name: Name,
    pub op: P,
    pub inputs: Vec<Name>,
    pub outputs: Vec<(Name, D)>,
}

impl<P, D> Pass<P, D> {
    pub fn new(name: Name, op: P) -> Self {
        Self {
            name,
            op,
            inputs: Vec::new(),
            outputs: Vec::new(),
        }
    }

    pub fn read(mut self, name: Name) -> Self {
        self.inputs.push(name);
        self
    }

    pub fn write(mut self, name: Name, descriptor: D) -> Self {
        self.outputs.push((name, descriptor));
        self
    }
}

pub struct Graph<P, D> {
    passes: Vec<Pass<P, D>>,
    imports: BTreeSet<Name>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Lifetime {
    pub first: usize,
    pub last: usize,
    pub slot: usize,
}

#[derive(Debug, Clone)]
pub struct Plan<P, D> {
    pub passes: Vec<Pass<P, D>>,
    pub slots: Vec<D>,
    pub resources: BTreeMap<Name, Lifetime>,
}

impl<P, D> Plan<P, D> {
    /// Imports belong to the caller and have no transient slot.
    pub fn slot(&self, name: &str) -> Option<usize> {
        self.resources.get(name).map(|r| {
            r.slot
        })
    }

    pub fn describe(&self) -> String {
        let mut text = String::new();
        for (index, pass) in self.passes.iter().enumerate() {
            let _ = write!(text, "{index:02} {} ({}) ->", pass.name, pass.inputs.join(", "));
            for (name, _) in &pass.outputs {
                let _ = write!(text, " {name}@{}", self.resources[name].slot);
            }
            text.push('\n');
        }
        text
    }
}

impl<P, D> Default for Graph<P, D> {
    fn default() -> Self {
        Self {
            passes: Vec::new(),
            imports: BTreeSet::new(),
        }
    }
}

impl<P, D: Clone + Eq> Graph<P, D> {
    pub fn import(&mut self, name: Name) {
        self.imports.insert(name);
    }

    pub fn add(&mut self, pass: Pass<P, D>) {
        self.passes.push(pass);
    }

    /// Consume a declaration. Resolve producer edges, then allocate physical
    /// slots only for passes reachable from the requested exports.
    pub fn compile(self, exports: &[Name]) -> Result<Plan<P, D>> {
        ensure!(!exports.is_empty(), "no exported resources");
        let mut writers = BTreeMap::new();
        let mut names = BTreeSet::new();
        for (i, pass) in self.passes.iter().enumerate() {
            ensure!(names.insert(pass.name), "duplicate pass {}", pass.name);
            ensure!(!pass.outputs.is_empty(), "{} has no outputs", pass.name);
            for &(name, _) in &pass.outputs {
                ensure!(!self.imports.contains(name), "cannot overwrite import {name}");
                ensure!(writers.insert(name, i).is_none(), "multiple writers for {name}");
            }
        }
        let mut pending = Vec::new();
        for &key in exports {
            pending.push(*writers.get(key).with_context(|| {
                format!("missing export {key}")
            })?);
        }
        let mut live = BTreeSet::new();
        while let Some(i) = pending.pop() {
            if live.insert(i) {
                for &key in &self.passes[i].inputs {
                    if !self.imports.contains(key) {
                        pending.push(*writers.get(key).with_context(|| {
                            format!("{} needs missing resource {key}", self.passes[i].name)
                        })?);
                    }
                }
            }
        }
        let mut available = self.imports;
        let mut steps: Vec<_> = self.passes.into_iter().map(Some).collect();
        let mut order = Vec::new();
        let mut last = BTreeMap::new();
        while !live.is_empty() {
            let index = live
                .iter()
                .copied()
                .find(|&i| {
                    steps[i].as_ref().unwrap().inputs.iter().all(|key| {
                        available.contains(key)
                    })
                })
                .with_context(|| {
                    let first = *live.first().unwrap();
                    format!("dependency cycle near {}", steps[first].as_ref().unwrap().name)
                })?;
            live.remove(&index);
            let pass = steps[index].take().unwrap();
            for &key in &pass.inputs {
                last.insert(key, order.len());
            }
            for &(key, _) in &pass.outputs {
                available.insert(key);
                last.insert(key, order.len());
            }
            order.push(pass);
        }
        for &name in exports {
            last.insert(name, order.len());
        }
        let mut slots = Vec::new();
        let mut ends = Vec::new();
        let mut resources = BTreeMap::new();
        for (first, pass) in order.iter().enumerate() {
            for (key, desc) in &pass.outputs {
                // Strict inequality prevents aliasing an input and output of one pass.
                let slot = slots
                    .iter()
                    .enumerate()
                    .position(|(i, other)| {
                        other == desc && ends[i] < first
                    })
                    .unwrap_or_else(|| {
                        slots.push(desc.clone());
                        ends.push(0);
                        slots.len() - 1
                    });
                ends[slot] = last[key];
                resources.insert(
                    *key,
                    Lifetime {
                        first,
                        last: last[key],
                        slot,
                    },
                );
            }
        }
        Ok(Plan {
            passes: order,
            slots,
            resources,
        })
    }
}
