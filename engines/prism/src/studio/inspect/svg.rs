//! Standalone SVG with pass dependencies from the compiled plan and embedded GPU previews.
use anyhow::Result;
use base64::{Engine, engine::general_purpose::STANDARD};
use athena_prism::{Mode, capture::Inspection, gpu::schedule::Stage};
use image::{ImageFormat, RgbImage};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Write,
    io::Cursor,
};

const TOP: usize = 136;
const STEP: usize = 184;
type Images = BTreeMap<&'static str, RgbImage>;

fn escape(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
}

fn caption(stage: Stage, mode: Mode) -> [&'static str; 3] {
    use Stage::*;
    match stage {
        Forward => [
            "Forward PBR",
            "One shading result per covered primitive.",
            "Each 2×2 tile shows four hardware samples.",
        ],
        MultiGhosts => [
            "Per-sample transparency",
            "Opaque depth rejects hidden samples.",
            "Each tile preserves four weights and reveals.",
        ],
        ForwardResolve | FullResolve | SelectiveResolve => [
            "4× MSAA resolve",
            "Blend transparency and tone-map samples.",
            "Average display light before the line pass.",
        ],
        Shadow => [
            "Depth from the key light",
            "Near surfaces are bright. The lighting pass",
            "compares nine shadow samples per pixel.",
        ],
        Occlusion | MultiOcclusion => [
            "Screen-space ambient visibility",
            "Dark pixels receive less indirect light.",
            "The preview amplifies occlusion 4×.",
        ],
        Lighting if mode == Mode::Studio => [
            "Linear scene color",
            "The studio combines GGX direct light and IBL.",
            "This HDR preview uses a separate display curve.",
        ],
        Lighting => [
            "Surface inspection",
            "This view uses the normal buffer and bypasses",
            "the studio lighting calculation.",
        ],
        Ghosts => [
            "Weighted transparency",
            "The first image divides tint by weight.",
            "The second shows background visibility.",
        ],
        Composite => [
            "Composite",
            "Revealage mixes opaque and ghost colors.",
            "The opaque depth stays unchanged.",
        ],
        Finish if mode == Mode::Scalar => [
            "Quantitative display",
            "Palette colors bypass lighting, tone mapping",
            "and FXAA. Edge and selection overlays remain.",
        ],
        Finish => [
            "Display color",
            "Apply the view’s display transform, visible",
            "edges and the selection outline.",
        ],
        Strokes => [
            "Stroke coverage",
            "Red marks visible segments. Green marks",
            "occluded dashes when enabled.",
        ],
        Ink => [
            "Engineering lines",
            "Overlay the strongest coverage once,",
            "without changing field samples or IDs.",
        ],
        Resolve => [
            "Four samples per pixel",
            "Average four high-resolution colors in linear",
            "light, then encode the result for display.",
        ],
        Fxaa => [
            "Edge smoothing",
            "The second image shows 8× the maximum",
            "absolute RGB change from display to output.",
        ],
        _ => ["", "", ""],
    }
}

fn thumbnail(img: &RgbImage) -> Result<String> {
    let factor = (320.0 / img.width() as f64).min(222.0 / img.height() as f64);
    let width = (factor * img.width() as f64).round().max(1.) as u32;
    let height = (factor * img.height() as f64).round().max(1.) as u32;
    let thumb = image::imageops::thumbnail(img, width, height);
    let mut png = Cursor::new(Vec::new());
    thumb.write_to(&mut png, ImageFormat::Png)?;
    Ok(STANDARD.encode(png.into_inner()))
}

fn links(svg: &mut String, data: &Inspection) -> Result<()> {
    let colors = ["#8565a2", "#097c84", "#3272a7", "#8e6726", "#4d7993", "#097c84"];
    for (to, pass) in data.plan.passes.iter().enumerate() {
        let mut sources = BTreeSet::new();
        for key in &pass.inputs {
            sources.insert(data.plan.resources[key].first);
        }
        for (index, from) in sources.into_iter().enumerate() {
            // Fan out related dependencies from each producer and merge by consumer.
            let start = TOP + from * STEP + 117;
            let end = TOP + to * STEP + 31 + index * 13;
            let lane = 25 + 13 * from;
            let color = colors[from % colors.len()];
            writeln!(
                svg,
                r##"<path d="M140 {start} H{} q-9 0 -9 9 V{} q0 9 9 9 H133" fill="none" stroke="{color}" stroke-width="2.4"/><path d="M129 {} l10 5 -10 5Z" fill="{color}"/><circle cx="140" cy="{start}" r="4" fill="{color}"/>"##,
                lane + 9,
                end - 9,
                end - 5
            )?;
        }
    }
    Ok(())
}

fn tile(svg: &mut String, data: &Inspection, images: &Images, name: &str, x: usize) -> Result<()> {
    let image = &images[name];
    let uri = thumbnail(image)?;
    let (label, detail) = if name == "delta" {
        ("Δ FXAA", "derived · 8×".to_string())
    } else {
        let slot = data.plan.resources[name].slot;
        let desc = data.plan.slots[slot];
        let prefix = if desc.samples == 4 {
            "4× "
        } else {
            ""
        };
        (name, format!("{prefix}{:?} · S{slot}", desc.format))
    };
    writeln!(
        svg,
        r##"<g transform="translate({x} 0)">
        <rect width="158" height="111" rx="5" fill="#dfe7f0"/>
        <image width="158" height="111" preserveAspectRatio="xMidYMid meet" xlink:href="data:image/png;base64,{uri}"/>
        <text y="134" class="key">{label}</text>
        <text y="153" class="meta">{detail}</text>
    </g>"##
    )?;
    Ok(())
}

pub fn draw(data: &Inspection, images: &Images, title: &str, mode: Mode) -> Result<String> {
    let count = data.plan.passes.len();
    let height = TOP + count * STEP + 44;
    let [w, h] = data.plan.slots[data.plan.resources["output"].slot].size;
    let title = escape(title);
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="1340" height="{height}" viewBox="0 0 1340 {height}">
    <title>Prism render graph · {title}</title>
    <desc>Arrows connect producing and consuming passes. Each row shows the actual output attachments at the end of that pass.</desc>
    <defs>
        <marker id="tip" viewBox="0 0 10 10" refX="5" refY="5" markerWidth="5" markerHeight="5" orient="auto">
            <path d="M0 0 L10 5 L0 10Z" fill="#25848b"/>
        </marker>
    </defs>
    <style>
        text {{ font-family: 'Segoe UI', Arial, sans-serif; fill: #172f46; }}
        .key {{ font-size: 18px; font-weight: 600; }}
        .meta {{ font: 13px Consolas, monospace; fill: #4b657d; }}
        .over {{ font-size: 14px; font-weight: 700; letter-spacing: 2px; fill: #73e3d0; }}
        .pass {{ font-size: 22px; font-weight: 600; fill: #fff; }}
        .input {{ font: 15px Consolas, monospace; fill: #c3d8ec; }}
        .body {{ font-size: 17px; fill: #486379; }}
    </style>
    <rect width="1340" height="{height}" fill="#f5f8fb"/>
    <rect width="1340" height="106" fill="#101d2f"/>
    <path d="M38 72 L64 25 L64 62Z" fill="#67e9ce"/><path d="M64 25 L90 72 L64 62Z" fill="#439dff"/><path d="M38 72 L64 62 L90 72Z" fill="#386fba"/>
    <text x="119" y="36" class="over">PRISM   /   FRAME INSPECTION</text>
    <text x="117" y="77" style="font-size:32px; font-weight:600; fill:white">{title}</text>
    <text x="1300" y="42" class="over" text-anchor="end">{w} × {h}  /  {count} PASSES</text>
    <text x="1300" y="73" text-anchor="end" class="input">{} attachments  ·  {} physical slots</text>"##,
        data.plan.resources.len(),
        data.plan.slots.len()
    );
    links(&mut svg, data)?;
    for (i, pass) in data.plan.passes.iter().enumerate() {
        let y = TOP + i * STEP;
        let name = escape(pass.name);
        writeln!(
            svg,
            r##"<g transform="translate(0 {y})">
            <rect x="140" width="306" height="156" rx="12" fill="#19334d"/>
            <text x="162" y="30" class="over">PASS {:02}</text>
            <text x="162" y="64" class="pass">{name}</text>
            <path d="M162 81 H424" stroke="#426078"/>
            <path d="M446 57 H469" stroke="#25848b" stroke-width="2.4" marker-end="url(#tip)"/>"##,
            i + 1
        )?;
        if pass.inputs.is_empty() {
            svg.push_str(r#"<text class="input" x="162" y="112">opaque geometry</text>"#);
        }
        for (line, keys) in pass.inputs.chunks(3).enumerate() {
            writeln!(
                svg,
                r#"<text class="input" x="162" y="{}" style="font-size:12px">{}</text>"#,
                105 + line * 20,
                escape(&keys.join(" · "))
            )?;
        }
        let mut x = 483;
        for (key, _) in &pass.outputs {
            tile(&mut svg, data, images, key, x)?;
            x += 171;
        }
        if pass.op == Stage::Fxaa {
            tile(&mut svg, data, images, "delta", x)?;
            x += 171;
        }
        if pass.outputs.len() <= 2 {
            let [title, a, b] = caption(pass.op, mode);
            writeln!(
                svg,
                r#"<g transform="translate({} 0)">
                <text y="47" class="key">{title}</text>
                <text y="78" class="body">{a}</text>
                <text y="102" class="body">{b}</text>
            </g>"#,
                x + 22
            )?;
        }
        svg.push_str(r##"<path d="M140 170 H1300" stroke="#d8e2eb"/></g>"##);
    }
    writeln!(
        svg,
        r#"<text x="140" y="{}" class="body">Arrows show pass dependencies. S numbers identify texture slots. A repeated number means the renderer reused that slot.</text></svg>"#,
        height - 20
    )?;
    Ok(svg)
}
