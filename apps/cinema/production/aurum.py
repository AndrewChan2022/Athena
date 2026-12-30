"""Assemble the original Aurum short from the Impulse and Prism frame sequence."""
import argparse
import os
import struct
from pathlib import Path

from production.assemble import ENCODE, ffmpeg, title
from production.score import RATE, Score


SHOTS = ("bounce", "spill", "break")
CHAPTERS = ("Aurum", "Rebound", "Liquid gold", "The mosaic", "Impulse and Prism")
SECONDS = 16


def soundtrack(path):
    music = Score()
    music.track = music.track[:SECONDS * RATE].copy()
    for i, root in enumerate((146.832, 110.0, 130.813, 97.999)):
        start = i * 4.0
        music.swell(start, [root, root * 1.5, root * 2.005], 0.019)
        for j, ratio in enumerate((2, 3, 4, 4.5, 3, 2.5, 3, 4)):
            offset = 0.5 * j + 0.07
            music.note(start + offset, root * ratio, 0.062, 0.52, (-1) ** j * 0.33)
    music.glide(2.18, 540, 132, 0.94, 0.05, -0.22)
    music.note(3.12, 92, 0.34, 0.21)
    music.glide(3.15, 123, 394, 1.08, 0.085, 0.22)
    music.air(3.1, 0.42, (105, 620), 0.074, sharp=True)
    music.air(6.78, 1.85, (220, 1980), 0.081)
    music.note(7.04, 130, 0.28, 0.31)
    for _ in range(50):
        start = music.rng.uniform(7.43, 9.89)
        pitch = music.rng.uniform(480, 1420)
        music.glide(start, pitch, 1.58 * pitch, 0.083, 0.032, music.rng.uniform(-0.87, 0.87))
    music.note(10.3, 70, 0.37, 0.28)
    music.air(10.3, 0.58, (630, 6400), 0.127, sharp=True)
    for _ in range(64):
        start = 10.32 + music.rng.random() ** 1.7 * 3.45
        pitch = music.rng.choice([587.33, 880.0, 1174.66, 1320.0, 1760.0])
        music.note(start, pitch, 0.031, 0.14, music.rng.uniform(-0.91, 0.91))
    music.note(14.1, 293.66, 0.13, 0.7)
    music.save(path)


def check_frames(folder):
    for shot in SHOTS:
        for frame in range(96):
            path = folder / f"{shot}-{frame:03}.png"
            with path.open("rb") as stream:
                header = stream.read(24)
            if header[:8] != b"\x89PNG\r\n\x1a\n" or struct.unpack(">II", header[16:24]) != (1920, 1080):
                raise ValueError(f"Expected a 1920 x 1080 PNG at {path}")


def assemble(exe, frames, output, fonts):
    check_frames(frames)
    work = frames / "edit"
    work.mkdir(exist_ok=True)
    clips = output / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    title(exe, work / "open.mp4", "Aurum", "I M P U L S E     /     0 2", fonts)
    title(exe, work / "end.mp4", "Impulse  ×  Prism", "T H E    W E I G H T    O F    G O L D", fonts)
    files = [work / "open.mp4"]
    for index, shot in enumerate(SHOTS, start=1):
        clip = clips / f"{index:02}-{shot}.mp4"
        filters = "fade=in:0:6,fade=out:89:7"
        ffmpeg(exe, "-framerate", "24", "-i", frames / f"{shot}-%03d.png",
               "-frames:v", "96", "-vf", filters, *ENCODE, clip)
        files.append(clip)
    files.append(work / "end.mp4")
    listing = work / "clips.txt"
    lines = []
    for clip in files:
        escaped = clip.resolve().as_posix().replace("'", "'\\''")
        lines.append(f"file '{escaped}'")
    listing.write_text("\n".join(lines) + "\n", encoding="utf8")
    metadata = [";FFMETADATA1", "title=Aurum", "artist=Impulse / Prism"]
    start = 0
    for chapter, duration in zip(CHAPTERS, (2, 4, 4, 4, 2), strict=True):
        end = start + duration
        metadata.extend(["[CHAPTER]", "TIMEBASE=1/1000", f"START={start * 1000}",
                         f"END={end * 1000}", f"title={chapter}"])
        start = end
    info = work / "chapters.txt"
    info.write_text("\n".join(metadata) + "\n", encoding="utf8")
    soundtrack(work / "score.wav")
    ffmpeg(exe, "-f", "concat", "-safe", "0", "-i", listing, "-i", work / "score.wav",
           "-f", "ffmetadata", "-i", info, "-map", "0:v", "-map", "1:a",
           "-map_metadata", "2", "-map_chapters", "2", "-c:v", "copy", "-c:a", "aac",
           "-b:a", "256k", "-movflags", "+faststart", output / "Aurum.mp4")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--frames", type=Path, default=Path("target/aurum"))
    parser.add_argument("--output", type=Path, default=Path("../../runs/Impulse/Aurum"))
    parser.add_argument("--fonts", type=Path, default=Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts")
    options = parser.parse_args()
    assemble(options.ffmpeg, options.frames, options.output, options.fonts)
