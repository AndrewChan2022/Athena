//! Reusable world-space lighting and display looks for live and cached shots.
use super::curve::{Curve, Look};
use anyhow::{Context, Result, bail, ensure};
use glam::{DVec3, Vec2, Vec3};
use athena_prism::raytracing::path::{Environment, Grade, Lighting, Rectangle};
use std::{env, path::Path};

#[derive(Clone, Copy, PartialEq)]
enum Rig {
    Original,
    Window,
    LowKey,
    Dawn,
    Panorama,
    Scrim,
    Kitchen(super::kitchen::Viewpoint),
}

pub(super) struct Studio {
    rig: Rig,
    sky: Option<Environment>,
    pub(super) kitchen: Option<super::kitchen::Kitchen>,
    pub(super) gain: f32,
    pub(super) fill: f32,
    pub(super) softness: f32,
}

fn number(key: &str, fallback: f32) -> Result<f32> {
    match env::var(key) {
        Ok(input) => {
            let value = input.parse::<f32>().with_context(|| {
                format!("invalid number in {key}")
            })?;
            ensure!(value.is_finite(), "non-finite value in {key}");
            Ok(value)
        }
        Err(env::VarError::NotPresent) => Ok(fallback),
        Err(error) => Err(error.into()),
    }
}

pub(super) fn softbox(target: DVec3, offset: Vec3, size: Vec2, power: Vec3) -> Rectangle {
    let normal = -offset.normalize();
    let tangent = Vec3::Z.cross(normal).normalize();
    Rectangle {
        center: target + offset.as_dvec3(),
        u: tangent * size.x,
        v: normal.cross(tangent) * size.y,
        radiance: power / (size.x * size.y),
    }
}

// A broad diffusion screen behind the subject. Apply it to the lighting
// distribution once so all reflected and transmitted paths see the same set.
fn scrim(dir: Vec3, radiance: Vec3) -> Vec3 {
    // A dark, warm interior seen through the film. Keep the horizontal
    // shelf and the warm tabletop visible through the clear center.
    let smooth = |v: f32| {
        let t = v.clamp(0., 1.);
        t * t * (3. - 2. * t)
    };
    let shade = if dir.y > 0.29 {
        super::interior::radiance(dir)
    } else {
        Vec3::ZERO
    };
    // Lower the ambient reflection while preserving the HDR directionality.
    // One continuous diffusion panel. The HDR supplies low-contrast fill.
    let mut incident = radiance * 0.073 / (1. + radiance.max_element() * 0.52);
    let axis = Vec3::new(-0.88, -0.51, 0.19).normalize();
    let right = Vec3::Z.cross(axis).normalize();
    let up = axis.cross(right);
    let w = dir.dot(axis);
    if w > 0.5 {
        let x = dir.dot(right) / w;
        let y = dir.dot(up) / w;
        let q = Vec2::new(x.abs() - 0.231, y.abs() - 0.332);
        let distance = q.max(Vec2::ZERO).length() + q.max_element().min(0.) - 0.056;
        let panel = smooth(0.5 - distance / 0.045);
        // Partial diffusion keeps the recognizable window grid in the
        // primary image without sharp subpixel black slits.
        let vertical = smooth((x.abs() - 0.004) / 0.012);
        let horizontal = smooth(((y.abs() - 0.136).abs() - 0.004) / 0.012);
        let transmittance = 0.035 + 0.965 * vertical * horizontal;
        // A soft lower sash shadow gives one continuous reflected image.
        let sky = Vec3::new(18., 20., 23.) + Vec3::new(3., 1., -1.5) * smooth(0.55 - 3. * y);
        incident += sky * (1. + 0.52 * y - 0.17 * x) * panel * transmittance;
    }
    let strip = (-180. * (dir.z - 0.53).powi(2) - 26. * (dir.x - 0.83).powi(2)).exp();
    incident += Vec3::new(1.15, 0.97, 0.78) * strip;
    // A broad skylight and a partial flag vary the light across the film.
    let flag = 1. - 0.63 * (-32. * (dir.x - 0.22 - 0.5 * dir.z).powi(2)).exp();
    let bounce = (-10. * (dir.z + 0.035 + 0.12 * dir.x).powi(2) - 1.45 * dir.x.powi(2)).exp();
    incident += Vec3::new(1.83, 1.83, 1.94) * bounce * flag;
    incident.lerp(shade, smooth((dir.y - 0.29) / 0.44))
}

impl Studio {
    pub(super) fn load() -> Result<Self> {
        let rig = match env::var("PRISM_RIG").as_deref() {
            Err(env::VarError::NotPresent) | Ok("original") => Rig::Original,
            Ok("window") => Rig::Window,
            Ok("twilight") => Rig::Dawn,
            Ok("low-key") => Rig::LowKey,
            Ok("scrim") => Rig::Scrim,
            Ok("tabletop") => Rig::Kitchen(super::kitchen::Viewpoint::Tabletop),
            Ok("kitchen") => Rig::Kitchen(super::kitchen::Viewpoint::Close),
            Ok("kitchen-wide") => Rig::Kitchen(super::kitchen::Viewpoint::Wide),
            Ok("kitchen-window") => Rig::Kitchen(super::kitchen::Viewpoint::Window),
            Ok("panorama") => Rig::Panorama,
            _ => bail!("expected PRISM_RIG=original, window, low-key, twilight, scrim, tabletop, kitchen, kitchen-wide, kitchen-window or panorama"),
        };
        let kitchen = if let Rig::Kitchen(view) = rig {
            Some(super::kitchen::Kitchen::new(view))
        } else {
            None
        };
        let sky = if rig == Rig::Dawn {
            Some(Environment::new([1, 1], vec![[1.; 3]])?.map_directions_at([768, 1024], super::dawn::sky)?)
        } else if kitchen.is_some() {
            None
        } else if let Some(path) = env::var_os("PRISM_HDR") {
            let hdr = Environment::load_hdr_oriented(
                Path::new(&path),
                number("PRISM_HDR_YAW", 0.)?,
                number("PRISM_HDR_EV", 0.)?,
            )?;
            if rig == Rig::Scrim {
                let room = hdr.map_directions_at([3072, 1536], scrim)?;
                Some(room.diffuse_film_echoes().film_variance())
            } else {
                Some(hdr)
            }
        } else {
            ensure!(!matches!(rig, Rig::Panorama | Rig::Scrim), "HDR rig requires PRISM_HDR");
            None
        };
        let gain = number("PRISM_KEY_EV", 0.)?.exp2();
        let fill = number("PRISM_FILL_EV", 0.)?.exp2();
        let softness = number("PRISM_SOFTNESS", 1.)?;
        ensure!(gain.is_finite() && fill.is_finite() && (0.1..=4.).contains(&softness), "invalid light controls");
        Ok(Self {
            rig,
            kitchen,
            sky,
            gain,
            fill,
            softness,
        })
    }

    pub(super) fn is_dawn(&self) -> bool {
        self.rig == Rig::Dawn
    }

    pub(super) fn is_tabletop(&self) -> bool {
        self.rig == Rig::Kitchen(super::kitchen::Viewpoint::Tabletop)
    }

    pub(super) fn replaces_backdrop(&self) -> bool {
        self.rig == Rig::Scrim || self.kitchen.is_some()
    }

    pub(super) fn illuminate(&self, lights: &mut Lighting, anchor: DVec3) -> Result<()> {
        if let Some(sky) = &self.sky {
            lights.environment = sky.clone();
        }
        if matches!(self.rig, Rig::Panorama | Rig::Scrim) {
            lights.lights.clear();
            return Ok(());
        }
        if self.is_dawn() {
            lights.lights = super::dawn::lights(self.gain, self.fill, self.softness);
            return Ok(());
        }
        if self.rig == Rig::Original {
            return Ok(());
        }
        let low = self.rig == Rig::LowKey;
        let (ambient, key, bounce, edge) = if low {
            ([0.012, 0.017, 0.03], 7.5, 2.4, 96.)
        } else {
            ([0.071, 0.065, 0.06], 112., 15., 86.)
        };
        if self.sky.is_none() {
            lights.environment = Environment::new([1, 1], vec![ambient])?;
        }
        lights.lights = vec![
            softbox(
                anchor,
                Vec3::new(-4.6, -1.35, 3.2),
                Vec2::new(1.65, 2.55) * self.softness,
                Vec3::new(1., 0.785, 0.54) * key * self.gain,
            ),
            softbox(
                anchor,
                Vec3::new(2.9, -3.7, 2.1),
                Vec2::new(3.6, 2.6),
                Vec3::new(0.65, 0.77, 1.) * bounce * self.fill,
            ),
            softbox(
                anchor,
                Vec3::new(7.25, 1.55, 3.25),
                Vec2::new(0.62, 2.1),
                Vec3::new(0.57, 0.74, 1.) * edge,
            ),
        ];
        Ok(())
    }
}

pub(super) fn grade(mode: &str) -> Result<Option<Look>> {
    let selection = env::var("PRISM_GRADE");
    let curve = match selection.as_deref() {
        Ok("hammer-daylight") => Some(HAMMER),
        Ok("pencil-daylight") => Some(PENCILS),
        Ok("twilight") => Some(DAWN),
        _ => None,
    };
    let mut grade = match selection.as_deref() {
        Err(env::VarError::NotPresent) | Ok("off") => {
            return Ok(None);
        }
        Ok("neutral") => Grade::default(),
        Ok("daylight" | "hammer-daylight" | "pencil-daylight") => Grade {
            exposure_ev: match selection.as_deref() {
                Ok("hammer-daylight") => 0.23,
                Ok("pencil-daylight") => 0.29,
                _ => 0.15,
            },
            balance: Vec3::new(1.015, 1., 0.96),
            contrast: 1.075,
            saturation: 0.94,
            shadow_tint: Vec3::new(0.89, 0.976, 1.075),
            highlight_tint: Vec3::new(1.045, 1.006, 0.92),
            diffusion: 0.045,
            vignette: 0.85,
        },
        Ok("twilight") => Grade {
            contrast: 0.975,
            saturation: 0.94,
            diffusion: 0.072,
            vignette: 0.52,
            ..Default::default()
        },
        Ok("ember") => Grade {
            exposure_ev: 0.3,
            contrast: 0.975,
            saturation: 0.92,
            shadow_tint: Vec3::new(0.93, 0.985, 1.06),
            highlight_tint: Vec3::new(1.08, 0.97, 0.83),
            diffusion: 0.18,
            vignette: 1.45,
            ..Default::default()
        },
        Ok("pearl") => Grade {
            contrast: 1.075,
            saturation: 0.78,
            diffusion: 0.019,
            vignette: 0.64,
            ..Default::default()
        },
        _ => bail!("expected PRISM_GRADE=off, neutral, daylight, hammer-daylight, pencil-daylight, twilight, ember or pearl"),
    };
    ensure!(mode != "raw", "grading requires a film sampling mode");
    grade.exposure_ev = number("PRISM_GRADE_EV", grade.exposure_ev)?;
    grade.saturation = number("PRISM_SATURATION", grade.saturation)?;
    grade.contrast = number("PRISM_CONTRAST", grade.contrast)?;
    grade.diffusion = number("PRISM_DIFFUSION", grade.diffusion)?;
    grade.vignette = number("PRISM_VIGNETTE", grade.vignette)?;
    grade.apply(&[Vec3::ZERO], [1, 1])?;
    Ok(Some(Look {
        grade,
        curve,
        glow: matches!(selection.as_deref(), Ok("twilight")),
    }))
}

#[test]
fn changing_softness_preserves_power_and_direction() {
    let anchor = DVec3::Z;
    let offset = Vec3::new(-4., -2., 3.);
    for factor in [0.3, 1., 2.] {
        let panel = softbox(anchor, offset, Vec2::new(2., 3.) * factor, Vec3::splat(21.));
        let normal = panel.u.cross(panel.v);
        assert!(normal.normalize().dot(-offset.normalize()) > 0.99999);
        assert!((normal.length() * panel.radiance.x - 21.).abs() < 1e-4);
    }
}

const HAMMER: Curve = Curve {
    knee: 0.095,
    strength: 11.,
    tail: 0.43,
    shadow_gain: 0.95,
};

const PENCILS: Curve = Curve {
    knee: 0.24,
    strength: 0.48,
    tail: 0.,
    shadow_gain: 0.49,
};

const DAWN: Curve = Curve {
    knee: 0.33,
    strength: 0.30,
    tail: 0.,
    shadow_gain: 1.12,
};

#[cfg(test)]
mod curve_tests {
    use super::*;
    use glam::Vec3;

    #[test]
    fn shadow_and_shoulder_are_continuous_and_preserve_hue() {
        for curve in [PENCILS, DAWN, HAMMER] {
            let mut previous = Vec3::ZERO;
            assert_eq!(curve.map(previous), previous);
            for i in 1..=4096 {
                let input = Vec3::new(1., 0.65, 0.17) * (i as f32 / 1024.).powi(2);
                let result = curve.map(input);
                assert!(result.is_finite() && result.cmpgt(previous).all());
                assert!(result.normalize().abs_diff_eq(input.normalize(), 1e-6));
                previous = result;
            }
            assert!(curve.map(Vec3::splat(0.09)).abs_diff_eq(Vec3::splat(0.09), 1e-6));
            for knot in [0.05, curve.knee] {
                let left = curve.map(Vec3::splat(knot - 1e-5));
                let right = curve.map(Vec3::splat(knot + 1e-5));
                assert!(left.abs_diff_eq(right, 0.00003));
            }
        }
    }

    #[test]
    fn hammer_keeps_specular_separation_above_diffuse_white() {
        fn map(v: f32) -> f32 {
            HAMMER.map(Vec3::splat(v)).x
        }
        assert!(map(0.24) < 0.21);
        assert!(map(2.) - map(1.) > 0.4);
    }
}
