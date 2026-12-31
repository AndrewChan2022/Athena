# Materials in the offline path tracer

Build with the `rt` feature and use a native Vulkan ray-query device. These settings apply to the offline path tracer. See the [material example](../examples/material_finish.rs).

## Choosing a surface

Put optical overrides in `Lighting::materials` by `NodeId`. A shutter callback returns the overrides for that instant. The scene supplies the base color, metallic fraction and perceptual roughness. Keep opacity at one on dielectric interfaces. Use closed shells with consistent outward winding for interior media.

| Model | Controls |
|---|---|
| `Bsdf::Layered` | Base dielectric IOR, signed anisotropy from −1 to 1, rotation in radians, clearcoat coverage from 0 to 1 and coat roughness from 0.04 to 1. The clearcoat has IOR 1.5. |
| `Bsdf::Subsurface` | Interface IOR, scalar isotropic scattering rate and RGB absorption coefficients, all rates per scene length unit. Zero scattering recovers a smooth absorbing medium. |
| `Bsdf::RoughGlass` | Interface IOR and RGB absorption. Surface roughness controls GGX reflection and transmission. Use `Glass` or `Medium` for a truly smooth boundary. |
| `Bsdf::Boundary` | Dielectric volume with explicit overlap priority, index of refraction, RGB absorption, isotropic scattering and optional rough interface. |
| `Bsdf::Emitter` | Linear RGB surface radiance. A bound color map multiplies this radiance by the tinted surface color. Use white vertex and material colors for an untinted image. |

The clearcoat and base share a normal. Increasing U defines the tangent when the parameterization is nonsingular. With no UVs the renderer uses a local basis. For a brushed part, bind UVs even if `MaterialMaps` is empty.

## Overlapping glass, liquid and air

Give each solid a separate scene node. For a thick glass, model the outside and the inside wall as one closed mesh. Extend the liquid slightly into the wall and base so there is no numerical air gap. Assign glass a higher priority than liquid. An air bubble inside the liquid can have a higher priority still.

```rust
lighting.materials.insert(glass, Bsdf::Boundary {
    ior: 1.47,
    absorption: [0.14, 0.035, 0.02],
    scattering: 0.,
    rough: false,
    priority: 20,
});
lighting.materials.insert(liquid, Bsdf::Boundary {
    ior: 1.333,
    absorption: [2.45, 0.36, 0.16],
    scattering: 0.,
    rough: false,
    priority: 10,
});
```

The highest priority determines the current IOR, absorption and scattering. A tie favors the most recently entered volume. Existing `Glass`, `Medium`, `RoughGlass` and `Subsurface` have priority zero. At a visible transition, the intersected surface supplies the normal and roughness. A buried boundary changes membership without scattering the ray. Reflection preserves the incident medium. Transmission crosses into the next one.

Use at most 32 simultaneously occupied volumes. Start camera and light rays in air. Avoid exactly coincident faces and keep distinct interfaces farther apart than the ray origin offset of 0.000008 times the camera radius. Overlap priority selects one homogeneous dielectric at a point. Independent, additively mixed 3D density grids are outside this model.

Run `cargo run --release --locked --features rt --example optical_boundaries -- target/optical-boundaries.png 256` from `engines/prism` to reproduce the [two-vessel study](../examples/optical_boundaries.rs).

## Import and displacement

`UvMesh::load_obj` accepts Wavefront OBJ positions, texture coordinates, polygon faces, optional normals and relative indices. It triangulates faces and flips V to the image's top-down convention. It returns one mesh and one per-corner UV list. Assign material maps separately. This loader does not import MTL files or infer missing UVs.

`UvMesh::displace(&height, levels, scale, zero)` returns a new mesh and matching UVs. The grayscale height image repeats. Offset along the vertex normal is `scale * (height / 255 - zero)` in object units. Each level replaces one triangle with four. Subdivision stops at the requested level, with an upper bound of two million triangles per call. Supply consistent normals and heights at shared seams. The function rebuilds bounds and normals but does not repair overlapping surfaces or cracks caused by inconsistent input. Add the returned mesh to the scene before binding its new UVs.

## Texture lifetime

- Load RGB pigment with `TextureEncoding::Srgb`. Use `Linear` for data and HDR radiance. `TextureSet::insert_hdr` accepts finite, nonnegative RGBA32F pixels up to 65504. Alpha is stored but does not cut holes in geometry.
- `TextureSet::bind` expects one UV per triangle corner. Row zero is V = 0. Preserve corner order for a static binding. Normal maps use tangent-space +Y. Roughness and metallic maps take their red channel. Height maps supply a signed-scale shading perturbation.
- Upload with `PathTracer::set_textures`. Reusing an image handle shares a single mip chain across nodes. `update_texture` accepts a same-size floating point replacement in the original encoding. It updates the active GPU snapshot, invalidates the accumulation and refreshes affected material identities. It leaves the source set alone. Replacing the whole set restores its source images.
- For a dynamic triangle list, call `bind_stream` and place U in the low half and V in the high half of the resident corner's color word. Both are IEEE binary16. Supply finite UVs and keep the final word for object IDs. A triangle carries its coordinates through topology changes. Update the epoch when correspondence changes. Use the ordinary binding for instanced prototypes. The transported oak format already owns that word and remains a separate choice.
- Textured light sampling supports ordinary emitter meshes. Use `Bsdf::VertexEmitter` to multiply radiance by the linear surface color for both sampled illumination and direct hits. A resident vertex emitter must preserve the CPU prototype triangle positions, count and order because the light tree uses those bounds. Only update the RGBA8 color attributes. Keep the node material white to encode the entire modulation in vertex colors. Instanced and deforming resident lights remain unsupported.

Texture evaluation filters in linear light with up to eight taps along the major footprint axis. Secondary rays carry an approximate cone diameter and spread. Texture images currently repeat. A same-size edit regenerates one full mip pyramid. A different size or a changed binding layout requires a fresh snapshot.

## Sampling limits

Subsurface paths use exponential free flights and isotropic scattering inside a nested medium. Raise the bounce budget for thick objects and check convergence. Rough dielectric direct lighting and continuation share a GGX density. The unresolved masked fraction uses a cosine-weighted return into the incident hemisphere. This is an energy compensation approximation. Exact microgeometry multiple scattering, spectral measurements and general caustic solvers are outside this implementation.
