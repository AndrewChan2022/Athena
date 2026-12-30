use super::*;
use wgpu::{Buffer, BufferDescriptor, BufferUsages, CommandEncoderDescriptor, Maintain, MapMode};

fn peak(cinema: &Cinema, source: &Buffer, channel: usize) -> f32 {
    let gpu = &cinema.gpu;
    let readback = gpu.device.create_buffer(&BufferDescriptor {
        label: None,
        size: source.size(),
        usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = gpu.device.create_command_encoder(&CommandEncoderDescriptor::default());
    encoder.copy_buffer_to_buffer(source, 0, &readback, 0, source.size());
    gpu.queue.submit([encoder.finish()]);
    let slice = readback.slice(..);
    slice.map_async(MapMode::Read, |r| {
        r.unwrap();
    });
    gpu.device.poll(Maintain::Wait);
    let mapped = slice.get_mapped_range();
    let mut max = 0_f32;
    for cell in bytemuck::cast_slice::<u8, [f32; 4]>(&mapped) {
        for &component in cell {
            assert!(component.is_finite());
        }
        max = max.max(cell[channel].abs());
    }
    max
}

#[test]
#[ignore = "requires a native wgpu adapter"]
fn gpu_fluid_spray_and_volume() -> Result<()> {
    let cinema = Cinema::open([320, 180])?;
    let gpu = &cinema.gpu;
    let mut water = Fields::new(&gpu.device);
    water.advance(&gpu.device, &gpu.queue, Field::Splash, 80);
    assert_eq!(peak(&cinema, water.current(), 0), 0.);
    assert!(cinema.spray(&water).is_empty());
    water.advance(&gpu.device, &gpu.queue, Field::Splash, 116);
    let crest = peak(&cinema, water.current(), 0);
    let drops = cinema.spray(&water);
    assert!(crest > 0.1 && crest < 1.95);
    assert!(drops.len() > 100);
    for drop in &drops {
        assert!(drop.is_finite() && drop.w > 0.);
    }
    water.advance(&gpu.device, &gpu.queue, Field::Splash, 360);
    let ripple = peak(&cinema, water.current(), 0);
    assert!(ripple < crest);
    assert!(cinema.spray(&water).is_empty());
    let mut fire = Fields::new(&gpu.device);
    fire.advance(&gpu.device, &gpu.queue, Field::Fire, 100);
    let lit = peak(&cinema, fire.current(), 1);
    assert!(lit > 0.5);
    assert_eq!(peak(&cinema, fire.current(), 0), 0.);
    fire.advance(&gpu.device, &gpu.queue, Field::Fire, 320);
    let heat = peak(&cinema, fire.current(), 1);
    let smoke = peak(&cinema, fire.current(), 0);
    assert!(heat < 0.1 && smoke > 0.25);
    eprintln!(
        "crest {crest:.4} ripple {ripple:.4} drops {} lit {lit:.4} heat {heat:.4} smoke {smoke:.4}",
        drops.len()
    );
    Ok(())
}

#[test]
fn scenes_produce_finite_bounded_geometry() {
    for id in 1..=7 {
        let mut shot = Shot::new(id);
        for i in [0, 24, 36, 52, 72, 95] {
            let (mut scene, camera) = shot.sample(i as f32 / 24., &[]);
            let nodes = scene.build();
            assert!(nodes.len() < 8192 && !nodes.is_empty());
            for &x in bytemuck::cast_slice::<_, f32>(&nodes) {
                assert!(x.is_finite());
            }
            assert!(camera.lens > 0.);
        }
    }
}
