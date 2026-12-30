# After the flame

[**Play the native teaser and compare stills**](https://andrewchan2022.github.io/Athena/tealight/film.html) · [MP4](teaser.mp4) · [Rust scene](../../apps/cinema/projects/morning/tealight.rs) · [Interactive WebGPU version](#interactive-webgpu-study)

| Prism RT · lit | Prism RT · after extinction |
|---|---|
| [![Lit tea light](lit.png)](lit.png) | [![Smoke drifting from the wick](after.png)](after.png) |
| Camera · frame 360 | Camera · frame 480 |
| [![Filmed flame](reference/flame.png)](reference/flame.png) | [![Filmed smoke](reference/smoke.png)](reference/smoke.png) |

The first pair comes from the native renderer. The second pair comes from [Giles Laurent’s recording](#reproduce-the-filmed-frames). The scene uses the two camera frames to set visual targets. No part of the Rust render loads photographs, video frames or the browser shader.

## Render the shot

Start at the repository root with Rust, Cargo and a Vulkan GPU supporting ray queries. The native scene runs a 128³ simulation even at preview resolution. For a quick test, use a small frame and 64 samples per pixel.

~~~sh
cargo run --locked --release -p athena-cinema --features rt --bin cinema -- study tealight 0 480 64 target/preview halton 120 3.2 auto
~~~

Open `target/preview/tealight-000.png`. Change `0` to `95` to see the smoke. To produce the gallery stills and all 96 frames of the silent teaser, use the same binary at the settings below. On Windows the executable is `target/release/cinema.exe`.

~~~sh
target/release/cinema study tealight 0 1280 2048 target/stills halton 120 3.2 auto
target/release/cinema study tealight 95 1280 2048 target/stills halton 120 3.2 auto
target/release/cinema study tealight all 1280 512 target/movie halton 120 3.2 auto
ffmpeg -framerate 24 -i target/movie/tealight-%03d.png -an -vf "scale=out_color_matrix=bt709:out_range=tv" -c:v libx264 -crf 13 -preset slow -pix_fmt yuv420p -colorspace bt709 -color_primaries bt709 -color_trc bt709 -movflags +faststart target/teaser.mp4
~~~

The last four arguments select Halton sampling with spatial filtering, a 120° shutter, f/3.2 and focus at the camera target. An interval such as `62..74` renders the transition only. The solver advances from its warm-up state to the first requested frame. Rendering a range avoids recomputing that history for every image.

## How the shot works

1. **Simulate the burn.** [Impulse](../../engines/impulse/compute/gpu/src/combustion/candle.rs) couples a 47 × 47 × 8 wax enthalpy grid and a finite wick to a 128³ gas grid. [Cinema](../../apps/cinema/projects/morning/burner.rs) advances the coupled state at 192 steps per second with 144 warm-up steps. The wax surface visible in this shot is a fixed meniscus. The simulated wax drives heat and vapor release.
2. **Blow out the flame.** In [`draught`](../../apps/cinema/projects/morning/tealight.rs) a localized puff crosses the wick. The [gas pass](../../engines/impulse/gas/combustion.wgsl) reduces the flammable fraction with distance above the wick. The [wick pass](../../engines/impulse/gas/wax.wgsl) cools the wick and vents residual condensate. Adjust the gust center to move the transition or the jet radius to change the wake. The two ember tips use a separate exponential light decay.
3. **Turn the simulated fields into light.** [Athena](../../frameworks/athena/volume/combustion.rs) places the grid on the wick and interpolates GPU buffers at shutter times. The [conversion shader](../../frameworks/athena/rendering/rt/convert.wgsl) filters the hot reaction front, separates thermal light from blue emission and assigns absorption and scattering to the cooler plume. The mixing length, color gains and induction distance are calibrated approximations.
4. **Light the set.** The [scene](../../apps/cinema/projects/morning/tealight.rs) builds a rippled aluminum sleeve, crimp, wax, charred cotton, reflective tabletop and surface marks. Area lights illuminate the foreground. The distant highlights use analytic disks prefiltered for a clipped lens pupil. Change `sky` for the arrangement of the lights and `studio` for the reflections on the cup.
5. **Expose the film.** [Prism RT](../../engines/prism/src/raytracing/path) traces a thin lens and the participating medium with a ten-bounce budget and 16 shutter samples at the production settings. Common sample seeds stabilize static objects. [Lens diffusion](../../apps/cinema/projects/morning/tealight/optics.rs) spreads a bounded amount of bright light before display mapping. Use `halton-raw` to inspect the underlying render.

## Check the timing

With Python, NumPy and FFmpeg installed, run the [measurement script](../../apps/cinema/validation/tealight.py). Omit `--camera candle.webm` to check the generated clip alone.

~~~sh
python apps/cinema/validation/tealight.py target/teaser.mp4 --camera candle.webm
cargo test --release --locked -p athena-cinema --features rt --bin cinema tealight -- --include-ignored --test-threads=1
~~~

The script measures a fixed region above the wick at 768 × 432. It counts pixels whose brightest channel exceeds 165 on the 8-bit scale. The first frame with fewer than 85 such pixels marks extinction. It also reports vertical gaps in the flame, bright frames after extinction and variation in a quiet background patch. These checks cannot establish photographic realism. Compare the smoke folds, reflected highlights and wick against the two filmed stills.

In the published MP4, the first dark frame is 68 at 2.833 s. In the recording it is frame 444, 2.803 s after frame 360. The difference is 31 ms, less than a single 24 fps frame. The encoded shot has no detected vertical gaps or re-ignition. The shapes of the smoke curls and the reflection below the cup remain visibly different. The camera stills span 4.004 seconds, while movie frame 95 is sampled at 3.958 seconds.

## Interactive WebGPU study

[Burning](https://andrewchan2022.github.io/Athena/tealight/index.html#flame) · [Extinguished](https://andrewchan2022.github.io/Athena/tealight/index.html#smoke) · [Download the standalone example](https://andrewchan2022.github.io/Athena/tealight.zip)

Choose **Blow out** or **Relight**. Vary **Draft** to stretch the plume. Pause to inspect a fold. **Show filmed reference** switches the display to a still from the camera.

### Run locally

From this directory or the unzipped example, run `python -m http.server 8000 --bind 127.0.0.1` and open [localhost](http://127.0.0.1:8000/). This standalone example only needs a WebGPU browser. Browsers without WebGPU show stills captured from the shader.

- [index.html](index.html) provides the playback and reference controls.
- [study.js](study.js) creates a WebGPU pipeline, sends four uniform values and draws one fullscreen triangle. The reference images are HTML elements, never GPU inputs.
- [tealight.wgsl](tealight.wgsl) models a brushed cylindrical sleeve and reflected light, an emissive flame profile and defocused apertures. The smoke pass integrates 24 samples along the viewing direction through a warped density sheet. Change `width` in `plume` to vary dispersion.
- [style.css](style.css) sets the responsive layout.

This example approximates the appearance in real time. For the separate native combustion simulation see [Impulse gas](../../engines/impulse/gas), [Cinema field evaluation](../../apps/cinema/projects/morning/fields.rs) and [the native candle commands](../README.md#flame-and-smoke).

## Reproduce the filmed frames

The photographic images are from [Lighting and blowing of a candle (normal speed)](https://commons.wikimedia.org/wiki/File:028_Lighting_and_blowing_of_a_candle_%28normal_speed%29_Video_by_Giles_Laurent.webm) by **Giles Laurent**, licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). These are stills scaled from 3840 × 2160 to 768 × 432. They retain CC BY-SA 4.0. The project software uses [MITNC-1.0](../../LICENSE).

Save the original WebM from the linked file page as `candle.webm`. The zero-based frame indices are 360 and 480 at 30000/1001 fps. These FFmpeg commands extract them without audio.

~~~sh
ffmpeg -i candle.webm -an -vf "select=eq(n\,360),scale=768:432,format=rgb24" -frames:v 1 filmed-flame.png
ffmpeg -i candle.webm -an -vf "select=eq(n\,480),scale=768:432,format=rgb24" -frames:v 1 filmed-smoke.png
~~~

The [Phase 37D comparison script](../../apps/cinema/validation/candle_extinction.py) measures a shorter window around extinction in this same recording.
