# Third-party materials

## Filmed candle references

The [lit](showcase/tealight/reference/flame.png) and [extinguished](showcase/tealight/reference/smoke.png) reference stills are frames 360 and 480 from [Lighting and blowing of a candle (normal speed)](https://commons.wikimedia.org/wiki/File:028_Lighting_and_blowing_of_a_candle_%28normal_speed%29_Video_by_Giles_Laurent.webm) by Giles Laurent. They were extracted and scaled from 3840 × 2160 to 768 × 432. Both are distributed under [Creative Commons Attribution-ShareAlike 4.0 International](https://creativecommons.org/licenses/by-sa/4.0/), separately from the project software. See the [extraction commands](showcase/tealight/README.md#reproduce-the-filmed-frames).

## Spectral data for soap films

[The D65 data table](engines/prism/data/d65.in) is an adaptation of two datasets published by the International Commission on Illumination (CIE).

- [CIE 1931 colour-matching functions, 2 degree observer](https://doi.org/10.25039/CIE.DS.xvudnb9b)
- [CIE standard illuminant D65](https://doi.org/10.25039/CIE.DS.hjfjmt59)

The table retains its [Creative Commons Attribution-ShareAlike 4.0 International license](https://creativecommons.org/licenses/by-sa/4.0/). The repository’s [MITNC-1.0 license](LICENSE) covers the original software. It does not replace the data license.

The adaptation samples 380 to 780 nm at 5 nm intervals, weights the XYZ functions by D65, converts the result to linear sRGB and normalizes each channel. The last column stores the reciprocal wavelength in inverse nanometers. Athena packages the 81 rows in a separate include file with the attribution attached.

To reproduce the table, obtain the original CSV files from the dataset pages. Place `CIE_xyz_1931_2deg.csv` and `CIE_std_illum_D65.csv` in the same directory. Run the [generator](engines/prism/scripts/reference/film_weights.py) from the workspace root.

~~~sh
python engines/prism/scripts/reference/film_weights.py path/to/csv
~~~

The generator checks the input digests and writes the data to standard output. Use `--reference` for the denser integration used in optical tests.

## Dependencies and assets

The [Cargo lockfile](Cargo.lock) records resolved package versions. Each dependency retains its own license. Cargo, optional Python tools and external programs such as FFmpeg fetch or use those dependencies separately.

The [studio material generator](apps/cinema/production/studio_assets.py) creates the procedural texture maps and board mesh. The bundled gallery images are rendered examples. Original production footage, third-party comparison footage, local model collections and build tools are not bundled.
