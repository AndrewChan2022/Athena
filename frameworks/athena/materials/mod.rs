//! Shared optical finishes and texture projection for Athena clients.
pub mod assets;

use athena_prism::{Material, raytracing::path::Bsdf};

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum Finish {
    Ceramic,
    Wood,
    Wax,
    Metal,
    Egg,
}

/// Effective RGB transport rates in inverse scene units. The blue
/// channel decays fastest as light passes through the wax.
pub fn candle_wax() -> Bsdf {
    Bsdf::Diffusion {
        ior: 1.43,
        transport: [3.6, 8.2, 17.],
        transmission: 0.34,
    }
}

impl Finish {
    pub fn surface(self, base: Material, mapped: bool) -> (Material, Bsdf) {
        let mut paint = base;
        paint.metallic = 0.;
        let layer = |ior, anisotropy, clearcoat, coat_roughness| Bsdf::Layered {
            ior,
            anisotropy,
            rotation: 0.,
            clearcoat,
            coat_roughness,
        };
        let optics = match self {
            Self::Ceramic => {
                paint.roughness = 0.26;
                layer(1.48, 0., 0.83, 0.135)
            }
            Self::Wood => {
                paint.roughness = 0.46;
                if mapped {
                    layer(1.49, 0.21, 0.16, 0.32)
                } else {
                    Bsdf::FiguredWood {
                        spacing: 0.065,
                    }
                }
            }
            Self::Wax => {
                // Rates are in inverse scene units. Use a closed interface.
                paint.roughness = 0.32;
                Bsdf::Subsurface {
                    ior: 1.43,
                    scattering: 15.,
                    absorption: [0.36, 1.0, 3.4],
                }
            }
            Self::Metal => {
                paint.metallic = 1.;
                paint.roughness = 0.265;
                layer(1.5, 0.58, 0., 0.26)
            }
            Self::Egg => {
                paint.roughness = 0.47;
                layer(1.53, 0., 0.07, 0.4)
            }
        };
        (paint, optics)
    }
}
