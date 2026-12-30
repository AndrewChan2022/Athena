//! Optional external Intel Open Image Denoise RT filter, using linear PFM files.
use super::Film;
use anyhow::{Context, Result, ensure};
use glam::Vec3;
use std::{
    fs::{self, File},
    io::{BufRead, BufReader, BufWriter, Read, Write},
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        for name in ["hdr.pfm", "albedo.pfm", "normal.pfm", "out.pfm"] {
            let _ = fs::remove_file(self.0.join(name));
        }
        let _ = fs::remove_dir(&self.0);
    }
}

fn read_pfm(path: &Path, [w, h]: [u32; 2]) -> Result<Vec<Vec3>> {
    let mut file = BufReader::new(File::open(path)?);
    let mut header = String::new();
    for _ in 0..3 {
        file.read_line(&mut header)?;
    }
    let mut tokens = header.split_whitespace();
    ensure!(
        tokens.next() == Some("PF")
            && tokens.next() == Some(&w.to_string())
            && tokens.next() == Some(&h.to_string()),
        "invalid OIDN image size"
    );
    let scale = tokens.next().context("missing PFM scale")?.parse::<f32>()?;
    ensure!(scale == -1., "expected little-endian linear PFM");
    let mut out = vec![Vec3::ZERO; w as usize * h as usize];
    for row in out.chunks_mut(w as usize).rev() {
        for pixel in row {
            let mut rgb = [0.; 3];
            for c in &mut rgb {
                let mut bytes = [0; 4];
                file.read_exact(&mut bytes)?;
                *c = f32::from_le_bytes(bytes);
            }
            *pixel = Vec3::from(rgb);
            ensure!(pixel.is_finite(), "non-finite OIDN result");
        }
    }
    Ok(out)
}

impl Film {
    /// Explicit executable path. No runtime package or global configuration is required.
    pub fn oidn(&self, executable: &Path) -> Result<Vec<Vec3>> {
        static SERIAL: AtomicUsize = AtomicUsize::new(0);
        let sequence = SERIAL.fetch_add(1, Ordering::Relaxed);
        let name = format!("prism-oidn-{}-{sequence}", std::process::id());
        let path = std::env::temp_dir().join(name);
        fs::create_dir(&path)?;
        let scratch = Scratch(path);
        let [w, h] = self.size();
        for channel in ["hdr", "albedo", "normal"] {
            let file = File::create(scratch.0.join(format!("{channel}.pfm")))?;
            let mut output = BufWriter::new(file);
            writeln!(output, "PF\n{w} {h}\n-1.0")?;
            for row in self.pixels.chunks(w as usize).rev() {
                for pixel in row {
                    let rgb = match channel {
                        "hdr" => pixel.beauty,
                        "albedo" => pixel.albedo,
                        _ => pixel.normal,
                    };
                    for value in rgb.to_array() {
                        output.write_all(&value.to_le_bytes())?;
                    }
                }
            }
            output.flush()?;
        }
        let result = Command::new(executable.canonicalize().context("locate oidnDenoise")?)
            .current_dir(&scratch.0)
            .args([
                "--hdr",
                "hdr.pfm",
                "--alb",
                "albedo.pfm",
                "--nrm",
                "normal.pfm",
                "--clean_aux",
                "-o",
                "out.pfm",
            ])
            .output()?;
        ensure!(result.status.success(), "OIDN failed {}", String::from_utf8_lossy(&result.stderr));
        read_pfm(&scratch.0.join("out.pfm"), self.size())
    }
}
