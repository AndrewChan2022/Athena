"""Assemble the seven raster or path-traced shots, score and chaptered short."""
import argparse
import os
from pathlib import Path
import subprocess


SHOTS = ("impact", "hammer", "pencils", "splash", "bubbles", "candle", "dawn")
CHAPTERS = ("Opening", "First impact", "The unbreakable egg", "Pencils for breakfast",
            "Wood in motion", "Soap films", "Last light", "Daybreak", "End titles")
ENCODE = ["-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "fast",
          "-crf", "15", "-movflags", "+faststart", "-video_track_timescale", "24000"]


def ffmpeg(exe, *args):
    subprocess.run([exe, "-nostdin", "-hide_banner", "-loglevel", "error", "-y", *args], check=True)


def title(exe, path, heading, line, fonts, size, encode=ENCODE):
    def font_path(name):
        return str((fonts / name).resolve().as_posix()).replace(":", r"\:")

    title_font = font_path("BASKVILL.TTF")
    body_font = font_path("segoeui.ttf")
    filters = [
        "drawbox=x=890:y=380:w=140:h=3:color=0xE6B26D:t=fill",
        f"drawtext=fontfile='{title_font}':text='{heading}':fontsize=127:"
        "fontcolor=0xF9EDD5:x=(w-tw)/2:y=451",
        f"drawtext=fontfile='{body_font}':text='{line}':fontsize=28:"
        "fontcolor=0xE6B26D:x=(w-tw)/2:y=650",
        "fade=in:0:9",
        "fade=out:38:10",
    ]
    filters.extend([f"scale={size}:flags=lanczos", "setsar=1"])
    ffmpeg(exe, "-f", "lavfi", "-i", "color=c=0x0B1C22:s=1920x1080:r=24:d=2",
           "-vf", ",".join(filters), *encode, path)


def playlist(work, reel):
    listing = work / "playlist.txt"
    entries = []
    for clip in reel:
        escaped = clip.resolve().as_posix().replace("'", "'\\''")
        entries.append(f"file '{escaped}'")
    listing.write_text("\n".join(entries) + "\n", encoding="utf8")
    info = work / "chapters.txt"
    metadata = [";FFMETADATA1", "title=An Unlikely Morning", "artist=Impulse / Prism"]
    start = 0
    for i, name in enumerate(CHAPTERS):
        end = start + (2 if i in (0, 8) else 4)
        metadata.extend(["[CHAPTER]", "TIMEBASE=1/1000", f"START={start*1000}",
                         f"END={end*1000}", f"title={name}"])
        start = end
    info.write_text("\n".join(metadata) + "\n", encoding="utf8")
    return listing, info


def assemble(exe, frames, output, fonts, prism=False):
    output.mkdir(exist_ok=True, parents=True)
    clips = output / "clips"
    clips.mkdir(exist_ok=True)
    work = frames / "prism-assembly" if prism else frames.parent / "assembly"
    size = "960:540" if prism else "1920:1080"
    sources = {}
    if prism:
        cache = Path(__file__).resolve().parents[1] / "target/path-film/film"
        sources = dict.fromkeys(SHOTS, frames / "studies/film")
        sources.update(impact=frames / "prism-film", hammer=cache, pencils=cache,
                       dawn=frames / "prism-film")
    work.mkdir(exist_ok=True)
    title(exe, work / "open.mp4", "An Unlikely Morning", "I M P U L S E     /     0 1", fonts, size)
    title(exe, work / "end.mp4", "Impulse  ×  Prism", "P H Y S I C S     /     L I G H T", fonts, size)
    reel = [work / "open.mp4"]
    for index, name in enumerate(SHOTS, start=1):
        clip = clips / f"{index:02}-{name}.mp4"
        source = sources.get(name, frames)
        for frame in range(96):
            if not (source / f"{name}-{frame:03}.png").is_file():
                raise FileNotFoundError(f"Missing {name} frame {frame}")
        ffmpeg(exe, "-framerate", "24", "-i", source / f"{name}-%03d.png",
               "-frames:v", "96", "-vf", f"scale={size}:flags=lanczos,setsar=1", *ENCODE, clip)
        reel.append(clip)
    reel.append(work / "end.mp4")
    listing, info = playlist(work, reel)
    from production.score import compose

    compose(work / "score.wav")
    movie = "An-Unlikely-Morning-RT.mp4" if prism else "An-Unlikely-Morning.mp4"
    ffmpeg(exe, "-f", "concat", "-safe", "0", "-i", listing, "-i", work / "score.wav",
           "-f", "ffmetadata", "-i", info, "-map", "0:v", "-map", "1:a", "-map_metadata", "2",
           "-map_chapters", "2", "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-movflags",
           "+faststart", output / movie)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--frames", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--fonts", type=Path, default=Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts")
    parser.add_argument("--prism", action="store_true",
                        help="Read path-traced shots with --frames pointing to renderer/target")
    options = parser.parse_args()
    frames = options.frames or Path("../../target" if options.prism else "target/master")
    output = options.output or Path("../../runs/Impulse/Prism" if options.prism else "../../runs/Impulse")
    assemble(options.ffmpeg, frames, output, options.fonts, options.prism)
