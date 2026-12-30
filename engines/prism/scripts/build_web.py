"""Build the Prism WebGPU example from the workspace checkout."""

from pathlib import Path
import shutil
import subprocess


PRISM = Path(__file__).resolve().parents[1]
ROOT = PRISM.parents[1]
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
    for filename in ("index.html", "app.js", "studio.css", "recipes.js", "starter.html"):
        shutil.copyfile(PRISM / "web" / filename, site / filename)
    shutil.copyfile(ROOT / "LICENSE", site / "LICENSE.txt")
    gallery = PRISM / "showcase" / "images"
    shutil.copyfile(gallery / "catalog.js", site / "catalog.js")
    for image in gallery.glob("*.png"):
        shutil.copyfile(image, posters / image.name)


if __name__ == "__main__":
    publish_site(compile_browser())
