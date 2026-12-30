//! A client using the public Athena API without Cinema, a GPU or a film project.
use anyhow::Result;
use glam::{Vec3, Vec4};
use athena::{
    cache::{self, Clip},
    camera::Camera,
    core::Timeline,
    dynamics::MotionSource,
    pipeline::frame_range,
    scene::Scene,
};

struct Split {
    times: Vec<f32>,
}

impl MotionSource for Split {
    fn evaluate(&mut self, t: f32, _: &[Vec4]) -> Result<(Scene, Camera)> {
        self.times.push(t);
        let mut scene = Scene::default();
        scene.ball(Vec3::X * t, 0.1, Vec4::ONE);
        if t >= 0.375 {
            scene.ball(Vec3::Y * t, 0.05, Vec4::ONE);
        }
        let camera = Camera {
            eye: Vec3::new(t, -2., 1.),
            target: Vec3::ZERO,
            lens: 1.,
            aperture: 0.,
            id: 47,
            time: t,
            light: Vec3::Z,
            power: 1.,
            floor: Vec4::ZERO,
        };
        Ok((scene, camera))
    }
}

#[test]
fn custom_schedule_preserves_event_and_interpolates_motion() -> Result<()> {
    let file = std::env::temp_dir().join(format!("athena-split-{}.bin", std::process::id()));
    let timeline = Timeline::new(4, 3, &[0.5, 0.375, 0.375])?;
    let mut split = Split {
        times: Vec::new(),
    };
    cache::bake(&file, 47, &timeline, &mut split)?;
    assert_eq!(split.times, [0., 0.25, 0.375, 0.5, 0.75]);
    let clip = Clip::load(&file, |id| {
        assert_eq!(id, 47);
        Ok(timeline)
    })?;
    assert!(Clip::load(&file, |_| {
        Timeline::new(4, 3, &[])
    }).is_err());
    std::fs::remove_file(file)?;
    assert_eq!(clip.sample(0.375)?.geometry.len(), 2);
    assert_eq!(clip.sample(0.374)?.geometry.len(), 1);
    let sample = clip.sample(0.125)?;
    assert_eq!(sample.geometry[0][0].x, 0.125);
    assert_eq!(sample.camera.eye[0], 0.125);
    assert_eq!(clip.sample(0.75)?.geometry[1][0].y, 0.75);
    assert!(clip.sample(0.76).is_err());
    assert!(clip.sample(-0.01).is_err());
    assert!(clip.sample(f64::NAN).is_err());
    Ok(())
}

#[test]
fn invalid_schedules_fail_before_sampling() {
    assert!(Timeline::new(0, 1, &[]).is_err());
    assert!(Timeline::new(12, 0, &[]).is_err());
    assert!(Timeline::new(12, 12, &[1.1]).is_err());
    assert!(Timeline::new(12, 12, &[f32::NAN]).is_err());
}

#[test]
fn frame_selection_is_bounded_and_half_open() -> Result<()> {
    assert_eq!(frame_range("all", 7)?, 0..7);
    assert_eq!(frame_range("6", 7)?, 6..7);
    assert_eq!(frame_range("1..4", 7)?, 1..4);
    for invalid in ["", "7", "2..2", "3..2", "1..8", "1..", "all..3"] {
        assert!(frame_range(invalid, 7).is_err());
    }
    Ok(())
}
