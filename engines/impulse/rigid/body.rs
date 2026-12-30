use crate::core::geometry::{pose, vec3};
use crate::{DQuat, DVec3, Material, Shape};
use glam::DMat3;
use parry3d_f64::{math::Pose, shape::SharedShape};
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Motion {
    Static,
    Kinematic,
    Dynamic,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RigidBody {
    pub center: DVec3,
    pub velocity: DVec3,
    pub rotation: DQuat,
    pub spin: DVec3,
    pub material: Material,
    pub ccd: bool,
    shape: Shape,
    motion: Motion,
    pub(crate) inv_mass: f64,
    local_com: DVec3,
    pub(crate) local_inv_inertia: DMat3,
    pub(crate) inv_inertia: DMat3,
    pub(crate) sleeping: bool,
    pub(crate) quiet: u32,
}

impl RigidBody {
    /// Compatibility constructor for Sphere::new.
    pub fn new(center: DVec3, radius: f64, mass: f64) -> Self {
        Self::dynamic(Shape::Ball(radius), center, mass)
    }

    pub fn dynamic(shape: Shape, center: DVec3, mass: f64) -> Self {
        assert!(mass.is_finite() && mass > 0.0);
        assert!(!matches!(shape, Shape::Mesh { .. }), "use a hull or compound for moving meshes");
        let mut body = Self::fixed(shape, center);
        body.motion = Motion::Dynamic;
        body.inv_mass = mass.recip();
        body
    }

    pub fn kinematic(shape: Shape, center: DVec3) -> Self {
        let mut body = Self::fixed(shape, center);
        body.motion = Motion::Kinematic;
        body
    }

    pub fn fixed(shape: Shape, center: DVec3) -> Self {
        Self {
            center,
            velocity: DVec3::ZERO,
            rotation: DQuat::IDENTITY,
            spin: DVec3::ZERO,
            material: Material::default(),
            ccd: false,
            shape,
            motion: Motion::Static,
            inv_mass: 0.0,
            local_com: DVec3::ZERO,
            local_inv_inertia: DMat3::ZERO,
            inv_inertia: DMat3::ZERO,
            sleeping: false,
            quiet: 0,
        }
    }

    pub fn with_surface(mut self, restitution: f64, friction: f64) -> Self {
        self.material = Material {
            restitution,
            friction,
        };
        self.material.validate();
        self
    }

    pub fn motion(&self) -> Motion {
        self.motion
    }

    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    pub fn radius(&self) -> f64 {
        let Shape::Ball(r) = self.shape else {
            panic!("radius is only available for spheres")
        };
        r
    }

    pub fn sleeping(&self) -> bool {
        self.sleeping
    }

    pub fn origin(&self) -> DVec3 {
        self.center - self.rotation * self.local_com
    }

    pub(crate) fn pose(&self) -> Pose {
        pose(self.origin(), self.rotation)
    }

    pub(crate) fn prepare(&mut self) -> SharedShape {
        self.material.validate();
        assert!(self.center.is_finite() && self.rotation.is_normalized());
        assert!(self.velocity.is_finite() && self.spin.is_finite());
        let collider = self.shape.build();
        if self.motion == Motion::Static {
            self.velocity = DVec3::ZERO;
            self.spin = DVec3::ZERO;
        }
        if self.motion == Motion::Dynamic {
            let mut mass = collider.mass_properties(1.0);
            assert!(mass.mass() > 0.0 && mass.mass().is_finite());
            mass.set_mass(self.inv_mass.recip(), true);
            self.local_com = vec3(mass.local_com);
            self.local_inv_inertia =
                DMat3::from_cols_array(&mass.reconstruct_inverse_inertia_matrix().to_cols_array());
            assert!(self.local_inv_inertia.determinant() > 0.0, "singular inertia");
            self.update_inertia();
        }
        collider
    }

    pub(crate) fn update_inertia(&mut self) {
        let r = DMat3::from_quat(self.rotation);
        self.inv_inertia = r * self.local_inv_inertia * r.transpose();
    }

    pub(crate) fn wake(&mut self) {
        self.quiet = 0;
        self.sleeping = false;
    }

    pub(crate) fn speed_at(&self, r: DVec3) -> DVec3 {
        self.velocity + self.spin.cross(r)
    }

    pub(crate) fn impulse(&mut self, r: DVec3, j: DVec3) {
        self.velocity += j * self.inv_mass;
        self.spin += self.inv_inertia * r.cross(j);
    }
}
