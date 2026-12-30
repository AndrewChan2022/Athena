//! Application-level checks use both the liquid solver and the shared tracking kernels.
use super::buffer;
use impulse_fields::compute::Kernel;
use athena::geometry::topology::{Sample, Topology};
use wgpu::{Buffer, BufferUsages, Device, util::DeviceExt};

#[cfg(test)]
impl super::Surface {
    fn tracks(&self) -> &Buffer {
        if self.key_tick == self.next_checkpoint.checked_sub(3) {
            self.topology.committed()
        } else {
            self.topology.candidate()
        }
    }
}

#[cfg(test)]
#[path = "topology_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "surface_probe.rs"]
mod surface_probe;
