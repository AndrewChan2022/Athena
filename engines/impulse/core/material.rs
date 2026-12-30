#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Material {
    pub restitution: f64,
    pub friction: f64,
}

impl Default for Material {
    fn default() -> Self {
        Self {
            restitution: 0.55,
            friction: 0.3,
        }
    }
}

impl Material {
    pub(crate) fn validate(self) {
        assert!((0.0..=1.0).contains(&self.restitution));
        assert!(self.friction.is_finite() && self.friction >= 0.0);
    }
}
