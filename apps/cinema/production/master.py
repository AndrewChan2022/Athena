"""Encode and check a silent, chaptered review copy from verified 1080p frames."""
from fractions import Fraction
import json
from pathlib import Path
import subprocess
import tempfile

from production.assemble import CHAPTERS, ENCODE, SHOTS, ffmpeg, playlist, title


def decode_frames(root, exe, shots, first, end, suffixes):
    """Read the full compressed pixel payload through a separate decoder."""
    for shot in shots:
        for suffix in suffixes:
            ffmpeg(exe, "-xerror", "-start_number", str(first), "-i",
                   root / "frames" / f"{shot}-%03d.{suffix}", "-frames:v",
                   str(end - first), "-f", "null", "-")
        print(f"Decoded {shot} {first}..{end}", flush=True)


def validate(exe, probe, movie):
    result = subprocess.check_output([
        probe, "-v", "error", "-count_frames", "-show_streams", "-show_chapters",
        "-of", "json", movie,
    ])
    metadata = json.loads(result)
    streams = [item for item in metadata["streams"] if item["codec_type"] == "video"]
    if len(streams) != 1:
        raise ValueError("Expected a single video track")
    video = streams[0]
    actual = (video["width"], video["height"], Fraction(video["avg_frame_rate"]),
              int(video["nb_read_frames"]), video["codec_name"], video["pix_fmt"])
    if actual != (1920, 1080, 24, 768, "h264", "yuv420p"):
        raise ValueError(f"Unexpected encoded video {actual}")
    positions = [(float(item["start_time"]), float(item["end_time"]), item["tags"]["title"])
                 for item in metadata["chapters"]]
    cuts = [0, 2, 6, 10, 14, 18, 22, 26, 30, 32]
    if positions != list(zip(cuts, cuts[1:], CHAPTERS)):
        raise ValueError(f"Unexpected chapters {positions}")
    ffmpeg(exe, "-xerror", "-i", movie, "-map", "0:v:0", "-f", "null", "-")


def encode(root, exe, probe, fonts):
    for name in ("BASKVILL.TTF", "segoeui.ttf"):
        if not (fonts / name).is_file():
            raise FileNotFoundError(fonts / name)
    # The PNGs have sRGB display transfer and Rec.709 primaries. Convert only
    # the RGB to YCbCr matrix, leaving the display curve unchanged.
    settings = [*ENCODE, "-colorspace", "bt709", "-color_primaries", "bt709",
                "-color_trc", "iec61966-2-1", "-color_range", "tv"]
    movie = root / "An-Unlikely-Morning-RT-1080p.mp4"
    with tempfile.TemporaryDirectory(dir=root, prefix="encode-") as folder:
        work = Path(folder)
        opening = work / "open.mp4"
        closing = work / "end.mp4"
        title(exe, opening, "An Unlikely Morning", "I M P U L S E     /     0 1",
              fonts, "1920:1080", settings)
        title(exe, closing, "Impulse  ×  Prism", "P H Y S I C S     /     L I G H T",
              fonts, "1920:1080", settings)
        reel = [opening]
        for shot in SHOTS:
            clip = work / f"{shot}.mp4"
            ffmpeg(exe, "-framerate", "24", "-start_number", "0", "-i",
                   root / "frames" / f"{shot}-%03d.png", "-frames:v", "96",
                   "-vf", "scale=iw:ih:out_color_matrix=bt709:out_range=tv,setsar=1",
                   *settings, clip)
            reel.append(clip)
        reel.append(closing)
        listing, info = playlist(work, reel)
        pending = work / movie.name
        ffmpeg(exe, "-f", "concat", "-safe", "0", "-i", listing, "-f", "ffmetadata",
               "-i", info, "-map", "0:v", "-map_metadata", "1", "-map_chapters", "1",
               "-c:v", "copy", "-movflags", "+faststart", pending)
        validate(exe, probe, pending)
        pending.replace(movie)
    print(f"Decoded 768 frames and verified all nine chapters in {movie}")
