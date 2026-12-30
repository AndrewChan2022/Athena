//! Export one real frame with a portable SVG, visual previews and native-format samples.
mod preview;
mod svg;

use super::demo::Model;
use anyhow::Result;
use athena_prism::{Renderer, capture::Headless};
use std::collections::BTreeMap;
use std::fmt::Write;
use std::{fs, path::Path};

pub fn export(
    gpu: &Headless,
    renderer: &Renderer,
    model: &Model,
    title: &str,
    size: [u32; 2],
    directory: &Path,
) -> Result<()> {
    let data = gpu.inspect(renderer, &model.scene, &model.view, size)?;
    fs::create_dir_all(directory)?;
    let mut previews = BTreeMap::new();
    let mut table = String::from("pass\tname\tformat\twidth\theight\tslot\n");
    for pass in &data.plan.passes {
        for &(key, desc) in &pass.outputs {
            let [w, h] = desc.capture_size();
            let slot = data.plan.resources[key].slot;
            writeln!(table, "{}\t{key}\t{:?}\t{w}\t{h}\t{slot}", pass.name, desc.format)?;
            let image = preview::image(&data, key, model.view.mode)?;
            image.save(directory.join(format!("{key}.png")))?;
            fs::write(directory.join(format!("{key}.bin")), &data.buffers[key])?;
            previews.insert(key, image);
        }
    }
    if let Some(before) = previews.get("display") {
        let delta = preview::difference(before, previews.get("surface").unwrap_or(&previews["output"]));
        delta.save(directory.join("delta.png"))?;
        previews.insert("delta", delta);
    }
    let mut objects = String::from("object\tnode\tname\n");
    for (index, &id) in data.objects.iter().enumerate() {
        let name = model.scene.node(id).name.replace(['\t', '\n', '\r'], " ");
        writeln!(objects, "{}\t{}\t{name}", index + 1, id.0)?;
    }
    fs::write(directory.join("objects.tsv"), objects)?;
    fs::write(directory.join("buffers.tsv"), table)?;
    let chart = svg::draw(&data, &previews, title, model.view.mode)?;
    fs::write(directory.join("frame.svg"), chart)?;
    println!("{}", data.plan.describe());
    println!("Wrote {} GPU attachments to {}", data.buffers.len(), directory.display());
    Ok(())
}
