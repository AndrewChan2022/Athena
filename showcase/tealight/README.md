# Tea light · WebGPU

[Burning](https://andrewchan2022.github.io/Athena/tealight/index.html#flame) · [Extinguished](https://andrewchan2022.github.io/Athena/tealight/index.html#smoke) · [Download the standalone example](https://andrewchan2022.github.io/Athena/tealight.zip)

Choose **Blow out** or **Relight**. Vary **Draft** to stretch the plume. Pause to inspect a fold. **Show filmed reference** switches the display to a still from the camera.

| | Lit | Smoke |
|---|---|---|
| WebGPU render | ![Procedural flame](flame.png) | ![Procedural smoke](smoke.png) |
| Filmed reference | ![Filmed flame](reference/flame.png) | ![Filmed smoke](reference/smoke.png) |

## Run locally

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
