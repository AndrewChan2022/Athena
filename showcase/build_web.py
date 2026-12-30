"""Build the Prism WebGPU example from the workspace checkout."""

from pathlib import Path
import shutil
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile


SHOWCASE = Path(__file__).resolve().parent
ROOT = SHOWCASE.parent
TARGET = ROOT / "target"
TRIPLE = "wasm32-unknown-unknown"


def compile_browser():
    subprocess.run(
        [
            "cargo", "build", "--locked", "--release", "-p", "athena-prism",
            "--lib", "--no-default-features", "--features", "browser",
            "--target", TRIPLE, "--target-dir", str(TARGET),
        ],
        cwd=ROOT,
        check=True,
    )
    return TARGET / TRIPLE / "release" / "athena_prism.wasm"


def publish_site(binary):
    site = TARGET / "site"
    posters = site / "posters"
    posters.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "wasm-bindgen", "--target", "web", "--no-typescript",
            "--out-dir", str(site / "pkg"), "--out-name", "prism", str(binary),
        ],
        check=True,
    )
    for asset in (SHOWCASE / "web").iterdir():
        if asset.suffix in {".html", ".js", ".css", ".svg"}:
            shutil.copyfile(asset, site / asset.name)
    shutil.copyfile(ROOT / "LICENSE", site / "LICENSE.txt")
    gallery = SHOWCASE / "images"
    shutil.copyfile(gallery / "catalog.js", site / "catalog.js")
    for image in gallery.glob("*.png"):
        shutil.copyfile(image, posters / image.name)

    study = site / "tealight"
    study.mkdir(exist_ok=True)
    for name in ("index.html", "study.js", "tealight.wgsl", "style.css"):
        shutil.copyfile(SHOWCASE / "tealight" / name, study / name)
    shutil.copytree(SHOWCASE / "tealight" / "reference", study / "reference", dirs_exist_ok=True)
    for name in ("flame", "smoke"):
        shutil.copyfile(SHOWCASE / "tealight" / f"{name}.png", study / f"{name}.png")
    for name in ("film.html", "teaser.mp4", "lit.png", "after.png"):
        shutil.copyfile(SHOWCASE / "tealight" / name, study / name)
    make_download(site, "tealight", study, ["index.html", "study.js", "tealight.wgsl", "style.css",
        "flame.png", "smoke.png", "reference/flame.png", "reference/smoke.png"])
    make_download(site, "prism", site, ["starter.html", "pkg/prism.js", "pkg/prism_bg.wasm"])


def make_download(site, name, source, files):
    with ZipFile(site / f"{name}.zip", "w", compression=ZIP_DEFLATED) as archive:
        for filename in files:
            archive.write(source / filename, filename)
        archive.write(ROOT / "LICENSE", "LICENSE.txt")
        archive.write(ROOT / "THIRD_PARTY.md", "THIRD_PARTY.md")


if __name__ == "__main__":
    publish_site(compile_browser())
