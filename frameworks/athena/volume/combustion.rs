//! Same-device thermal emission and conservative brick majorants.
use super::*;

pub struct Flame {
    min: DVec3,
    extent: [f32; 3],
    emission: [f32; 3],
    extinction: f32,
    aerosol: f32,
    reaction: [f32; 4],
    convert: Kernel,
    bounds: Kernel,
    proposal: Option<Kernel>,
    rate: Buffer,
    flow: Option<smoke::SmokeFlow>,
    fine: Option<aerosol::Aerosol>,
}

impl Flame {
    pub fn new(device: &Device) -> Result<Self> {
        Ok(Self {
            min: DVec3::new(-0.8, -0.8, 1.385),
            extent: [1.6, 1.6, 3.2],
            emission: [1.; 3],
            extinction: 1.,
            aerosol: 1.,
            reaction: [0., 1., 0., 1.],
            convert: Kernel::new(device, "combustion"),
            proposal: None,
            flow: None,
            fine: None,
            bounds: Kernel::new(device, "brick_rates"),
            rate: storage(device, 4, BufferUsages::COPY_SRC | BufferUsages::COPY_DST)?,
        })
    }

    /// Enable spatially varying smoke optics and direct sampling of flame radiance.
    pub fn thermal(device: &Device) -> Result<Self> {
        let mut flame = Self::resolved(device)?;
        flame.flow = Some(smoke::SmokeFlow::new(device)?);
        Ok(flame)
    }

    /// Native 128-cubed gas and optics, without auxiliary flow or tracer grids.
    pub fn resolved(device: &Device) -> Result<Self> {
        let mut flame = Self::new(device)?;
        flame.proposal = Some(Kernel::new(device, "emission_bounds"));
        Ok(flame)
    }

    /// Place a resolved gas grid in scene units. Emission and extinction
    /// are per unit length and must follow any change of length units.
    pub fn calibrate(
        &mut self,
        origin: DVec3,
        extent: [f32; 3],
        emission: [f32; 3],
        extinction: f32,
        aerosol: f32,
    ) -> Result<()> {
        ensure!(self.proposal.is_some() && self.flow.is_none(), "expected resolved optics");
        ensure!(origin.is_finite(), "invalid gas origin");
        // Zero emission allows a separate flame front to own all visible light.
        for value in emission {
            ensure!(value.is_finite() && value >= 0., "invalid emission");
        }
        for value in extent.into_iter().chain([extinction, aerosol]) {
            ensure!(value.is_finite() && value > 0., "invalid gas calibration");
        }
        self.min = origin;
        self.extent = extent;
        self.emission = emission;
        self.extinction = extinction;
        self.aerosol = aerosol;
        Ok(())
    }

    /// Fraction of thermal emission confined to active fuel oxidation and
    /// relative intensity of the blue chemiluminescence band.
    /// Tip height and induction length use scene units relative to grid minimum.
    pub fn reaction_response(&mut self, fraction: f32, blue: f32, tip: f32, length: f32) -> Result<()> {
        ensure!(self.proposal.is_some() && self.flow.is_none());
        ensure!(tip.is_finite() && length.is_finite() && length > 0.);
        ensure!((0.0..=1.0).contains(&fraction) && blue.is_finite() && blue >= 0.);
        self.reaction = [fraction, blue, tip, length];
        Ok(())
    }

    pub fn advance_smoke(
        &mut self,
        device: &Device,
        encoder: &mut CommandEncoder,
        gas: &Buffer,
        tick: u32,
    ) -> Result<()> {
        if let Some(flow) = &mut self.flow {
            flow.advance(device, encoder, gas, tick)?;
        }
        Ok(())
    }

    /// Run once after each coupled gas step, including the warm-up.
    pub fn advance_aerosol(
        &mut self,
        device: &Device,
        encoder: &mut CommandEncoder,
        gas: &Buffer,
        wick: &Buffer,
        center: [f32; 3],
        tick: u32,
    ) -> Result<()> {
        ensure!(self.flow.is_some(), "fine aerosol requires thermal gas");
        if self.fine.is_none() {
            self.fine = Some(aerosol::Aerosol::new(device)?);
        }
        self.fine.as_mut().unwrap().advance(device, encoder, gas, wick, center, tick)
    }

    pub fn encode(
        &self,
        device: &Device,
        encoder: &mut CommandEncoder,
        previous: &Buffer,
        source: &Buffer,
        fraction: f32,
    ) -> Result<ResidentVolume> {
        self.encode_with_reaction(device, encoder, previous, source, fraction, None)
    }

    pub fn encode_with_reaction(
        &self,
        device: &Device,
        encoder: &mut CommandEncoder,
        previous: &Buffer,
        source: &Buffer,
        fraction: f32,
        reaction: Option<&Buffer>,
    ) -> Result<ResidentVolume> {
        let resolved = self.proposal.is_some() && self.flow.is_none();
        let cells = if resolved {
            128_u64.pow(3)
        } else {
            CELLS
        };
        if let Some(rates) = reaction {
            validate(rates, cells * 8)?;
        }
        validate(previous, cells * 32)?;
        validate(source, cells * 32)?;
        ensure!((0.0..=1.0).contains(&fraction), "invalid gas interpolation fraction");
        let thermal = self.proposal.is_some();
        let optics = device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("gas optical units"),
            contents: bytemuck::cast_slice(&[
                self.extent[0], self.extent[1], self.extent[2], self.extinction,
                self.emission[0], self.emission[1], self.emission[2], self.aerosol,
                self.reaction[0], self.reaction[1], self.reaction[2], self.reaction[3],
            ]),
            usage: BufferUsages::UNIFORM,
        });
        let blend = device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("gas time"),
            contents: bytemuck::cast_slice(&[
                fraction.to_bits(),
                u32::from(thermal),
                u32::from(reaction.is_some()),
                u32::from(self.fine.is_some()) | (u32::from(resolved) << 1),
            ]),
            usage: BufferUsages::UNIFORM,
        });
        let side = if thermal {
            128_u32
        } else {
            64
        };
        let count = u64::from(side).pow(3);
        let bricks = count / 512;
        let extension = if thermal {
            count + 1
        } else {
            0
        };
        let buffer = storage(
            device,
            (count + 1 + bricks + extension) * 16,
            BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
        )?;
        encoder.clear_buffer(&self.rate, 0, None);
        let (old_map, new_map) = match &self.flow {
            Some(flow) => flow.pair(),
            None => (previous, source),
        };
        let (prior, aerosol) = match &self.fine {
            Some(fine) => fine.pair(),
            None => (previous, source),
        };
        self.convert.run(
            device,
            encoder,
            count as u32,
            &[
                (0, source),
                (1, previous),
                (3, &buffer),
                (6, &blend),
                (7, old_map),
                (8, new_map),
                (9, reaction.unwrap_or(source)),
                (10, prior),
                (11, aerosol),
                (12, &optics),
            ],
        )?;
        self.bounds.run(device, encoder, bricks as u32, &[(3, &buffer), (5, &self.rate)])?;
        if let Some(proposal) = &self.proposal {
            proposal.run(device, encoder, 1, &[(3, &buffer), (12, &optics)])?;
        }
        encoder.copy_buffer_to_buffer(&self.rate, 0, &buffer, count * 16, 4);
        Ok(ResidentVolume {
            min: self.min,
            max: self.min + DVec3::from_array(self.extent.map(f64::from)),
            size: [side; 3],
            albedo: [0.75, 0.8, 0.88],
            buffer,
        })
    }
}
