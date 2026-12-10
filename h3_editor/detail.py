"""Find where a video loses fine detail, from its pixels alone. The same file always gives the same numbers.

A picture that was made small and enlarged (a draft take left in a cut of finals, a low-resolution import) fills the
frame but has nothing in its finest pixels. This measures that, a few times a second, at the file's own size:

  fine    how sharp the sharpest edges of the picture are: how far a pixel sits from the middle of its neighbours
          two pixels away, against the same measure nine pixels away, for the pixels that stand out most. A smooth
          slope gives nothing at either distance, so only real edges count. In a 1080p film cut from generated
          takes, a full-size final gave about 0.45 and a draft enlarged three times about 0.18. Because it is a
          ratio, a dark or low-contrast shot does not read as soft.

A stretch is reported as a drop when its fine detail stays under DROP times the level of the whole file (the median of
its samples) for at least MIN seconds. That finds the part that is softer than the rest; a file that is soft from start
to end has no drops, only a low level. Samples with almost nothing in them (a plain card, a fade)
are skipped: there is no detail to lose.

The editor uses the same measure on a timeline: clip_fine() gives one number for the part of a take a clip shows, at
the size of the cut, and soft_clips() says which clips sit well under the rest of the cut.
GET /h3take/api/project/{name}/detail returns them.

A shot made of a take and its extensions can also drift: on some models every extension comes out a little harsher
than the frames it carried on from, with more shine and deeper lines on a face, and after two or three the shot no
longer looks like where it began. texture() measures that harshness (how far a pixel sits from its nearest neighbours,
on a small copy of the picture), clip_texture() gives it for the part of a take a clip shows, and drifting() compares
every extension with the take its shot started from. In tests a model that holds a shot stayed within 5% over three
takes, and one that drifts reached 7% on the first extension and 13 to 19% on the second.

Usage: python detail.py film.mp4            prints each drop with its time, and the level of the file
       python detail.py --series film.mp4   also prints every sample
       python detail.py --json film.mp4
Needs ffmpeg, ffprobe and numpy.
"""
import json
import subprocess
import sys

import numpy as np

RATE = 2            # samples a second
DROP = 0.5          # a drop is under this part of the file's level
MIN = 1.0           # for at least this long, in seconds
EMPTY = 0.02        # weaker edges than this (0..1 luma) is a picture with nothing to measure
DRIFT = 0.10        # an extension has drifted when its texture is this much above or below its shot's first take
LUMA_DRIFT = 0.12   # or when its mean brightness moves this much from its shot's first take
LUMA_FLOOR = 0.04   # denominator floor so near-black shots do not divide by zero
BURN_DRIFT = 0.08   # or when crushed-black pixels (<5% luma) rise by this share of the frame
TEXTURE_WIDTH = 480 # the width texture is measured at, so the number does not depend on the size of the cut


def plain(args):
    return args


def bend(y, n):
    """How far the pixels that stand out most sit from the middle of their neighbours n pixels away, across and down.

    The 99th percentile, not the mean: a face is mostly smooth skin, and what tells a sharp one from a soft one is
    its few real edges (lashes, hair, the rim of an earring). Every second pixel is enough to find them.
    """
    across = np.abs(2 * y[:, n:-n] - y[:, :-2 * n] - y[:, 2 * n:])[::2, ::2]
    down = np.abs(2 * y[n:-n, :] - y[:-2 * n, :] - y[2 * n:, :])[::2, ::2]
    return float(np.percentile(across, 99) + np.percentile(down, 99))


def fine(y):
    """The fine-detail ratio of one luma frame (0..1 floats), or None when the frame holds nothing to measure."""
    wide = bend(y, 9)
    if wide < EMPTY:
        return None
    return bend(y, 2) / wide


def size(path, command=plain):
    out = subprocess.run(command(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                                  "-of", "csv=p=0", str(path)]), capture_output=True, text=True, check=True).stdout.strip()
    w, h = (int(x) for x in out.split(",")[:2])
    return w, h


def series(path, command=plain, rate=RATE):
    """[(seconds, fine or None)] for the whole file, rate samples a second."""
    w, h = size(path, command)
    proc = subprocess.Popen(command(["ffmpeg", "-v", "error", "-i", str(path), "-an", "-vf", "fps=%s,format=gray" % rate,
                                     "-f", "rawvideo", "-pix_fmt", "gray", "-"]), stdout=subprocess.PIPE)
    out, k = [], 0
    while True:
        raw = proc.stdout.read(w * h)
        if len(raw) < w * h:
            break
        y = np.frombuffer(raw, dtype=np.uint8).reshape(h, w).astype(np.float32) / 255.0
        out.append((k / float(rate), fine(y)))
        k += 1
    proc.wait()
    return out


def drops(samples, drop=DROP, least=MIN):
    """The level of the file and the stretches under it: {"level", "drops": [{"from", "to", "fine", "part"}]}."""
    values = sorted(v for _, v in samples if v is not None)
    if not values:
        return {"level": None, "drops": []}
    level = float(np.median(values))
    step = samples[1][0] - samples[0][0] if len(samples) > 1 else 1.0
    found, run = [], []

    def close():
        if run and run[-1][0] + step - run[0][0] >= least:
            mean = float(np.mean([v for _, v in run]))
            found.append({"from": round(run[0][0], 2), "to": round(run[-1][0] + step, 2), "fine": round(mean, 3), "part": round(mean / level, 3)})
        run.clear()

    for t, v in samples:
        if v is None:
            continue                      # an empty picture neither starts nor ends a drop
        if v < drop * level:
            run.append((t, v))
        else:
            close()
    close()
    return {"level": round(level, 3), "drops": found}


def clip_fine(path, first, last, width, height, command=plain, most=6, fps=24):
    """The fine detail of frames first..last of a file as it looks at width x height: the median of up to most samples.

    The picture is scaled to the size of the cut first, so a small take is measured as the viewer will see it, enlarged.
    None when there is nothing to measure.
    """
    first, last = max(0, int(first)), max(int(first) + 1, int(last))
    seconds = (last - first) / float(fps)
    count = max(1, min(int(most), int(seconds * 2)))
    width, height = int(width), int(height)
    raw = subprocess.run(command(["ffmpeg", "-v", "error", "-ss", "%.4f" % (first / float(fps)), "-t", "%.4f" % seconds, "-i", str(path), "-an",
                                  "-vf", "fps=%.5f,scale=%d:%d:flags=bicubic,format=gray" % (count / seconds, width, height),
                                  "-frames:v", str(count), "-f", "rawvideo", "-pix_fmt", "gray", "-"]), capture_output=True, check=True).stdout
    frames = np.frombuffer(raw[:len(raw) - len(raw) % (width * height)], dtype=np.uint8).reshape(-1, height, width)
    values = [v for v in (fine(frame.astype(np.float32) / 255.0) for frame in frames) if v is not None]
    return float(np.median(values)) if values else None


def texture(y):
    """How harsh one luma frame (0..1 floats) is: the mean distance of a pixel from the middle of its 3 by 3 block."""
    padded = np.pad(y, 1, mode="edge")
    block = sum(padded[dy:dy + y.shape[0], dx:dx + y.shape[1]] for dy in range(3) for dx in range(3)) / 9.0
    return float(np.abs(y - block).mean())


def luma(y):
    """Mean luma of one frame (0..1 floats)."""
    return float(y.mean())


def shadows(y, cutoff=0.05):
    """Share of pixels in crushed shadows (below cutoff luma), which rises as a chain burns dark."""
    return float((y < cutoff).mean())


def clip_look(path, first, last, command=plain, most=8, fps=24):
    """Texture, mean brightness, and crushed-shadow share of frames first..last at TEXTURE_WIDTH."""
    first, last = max(0, int(first)), max(int(first) + 1, int(last))
    seconds = (last - first) / float(fps)
    count = max(1, min(int(most), int(seconds * 2)))
    w, h = size(path, command)
    width = TEXTURE_WIDTH
    height = max(2, int(round(h * width / float(w) / 2)) * 2)
    raw = subprocess.run(command(["ffmpeg", "-v", "error", "-ss", "%.4f" % (first / float(fps)), "-t", "%.4f" % seconds, "-i", str(path), "-an",
                                  "-vf", "fps=%.5f,scale=%d:%d:flags=area,format=gray" % (count / seconds, width, height),
                                  "-frames:v", str(count), "-f", "rawvideo", "-pix_fmt", "gray", "-"]), capture_output=True, check=True).stdout
    frames = np.frombuffer(raw[:len(raw) - len(raw) % (width * height)], dtype=np.uint8).reshape(-1, height, width)
    if not len(frames):
        return None
    floats = [frame.astype(np.float32) / 255.0 for frame in frames]
    return {
        "texture": float(np.median([texture(frame) for frame in floats])),
        "luma": float(np.median([luma(frame) for frame in floats])),
        "shadows": float(np.median([shadows(frame) for frame in floats])),
    }


def clip_texture(path, first, last, command=plain, most=8, fps=24):
    """The texture of frames first..last of a file, on a copy TEXTURE_WIDTH wide: the median of up to most samples."""
    look = clip_look(path, first, last, command=command, most=most, fps=fps)
    return None if look is None else look["texture"]


def drifting(rows, limit=DRIFT, luma_limit=LUMA_DRIFT, burn_limit=BURN_DRIFT):
    """Which extensions have drifted from where their shot began.

    rows is [(id, root id or None, value)], where value is either a texture float or a clip_look() dict
    {"texture", "luma", "shadows"} (or None). root is the id of the row the shot started from, None for a
    row that extends nothing. Returns {id: {"root", "change", "drifted", ...}} for rows that extend one.
    """
    known = {key: value for key, _, value in rows}
    found = {}
    for key, root, value in rows:
        if root is None or root == key:
            continue
        start = known.get(root)
        if not value or not start:
            continue
        if isinstance(value, dict) and isinstance(start, dict):
            tex, start_tex = value.get("texture"), start.get("texture")
            if not tex or not start_tex:
                continue
            change = tex / start_tex - 1.0
            entry = {"root": root, "change": round(change, 3)}
            drifted = abs(change) >= limit
            lum, start_lum = value.get("luma"), start.get("luma")
            if lum is not None and start_lum is not None:
                luma_change = (lum - start_lum) / max(float(start_lum), LUMA_FLOOR)
                entry["luma_change"] = round(luma_change, 3)
                if abs(luma_change) >= luma_limit:
                    drifted = True
            sh, start_sh = value.get("shadows"), start.get("shadows")
            if sh is not None and start_sh is not None:
                burn_change = float(sh) - float(start_sh)
                entry["burn_change"] = round(burn_change, 3)
                if burn_change >= burn_limit:
                    drifted = True
            entry["drifted"] = drifted
            found[key] = entry
        else:
            change = value / start - 1.0
            found[key] = {"root": root, "change": round(change, 3), "drifted": abs(change) >= limit}
    return found


def soft_clips(rows, drop=DROP):
    """Which clips of a cut are soft. rows is [(id, fine or None, frames)]; the level is the median over the cut's frames.

    Returns {"level", "clips": [{"id", "fine", "part", "soft"}]}. A clip with nothing to measure is never soft.
    """
    known = sorted((value, max(1, int(frames))) for _, value, frames in rows if value is not None)
    level = None
    if known:
        half, seen = sum(frames for _, frames in known) / 2.0, 0
        for value, frames in known:
            seen += frames
            if seen >= half:
                level = value
                break
    clips = []
    for key, value, _ in rows:
        part = None if value is None or not level else value / level
        clips.append({"id": key, "fine": None if value is None else round(value, 3), "part": None if part is None else round(part, 3),
                      "soft": part is not None and part < drop})
    return {"level": None if level is None else round(level, 3), "clips": clips}


def clock(t):
    return "%d:%04.1f" % (int(t) // 60, t - 60 * (int(t) // 60))


def main(argv):
    args = [a for a in argv if not a.startswith("--")]
    if len(args) != 1:
        print(__doc__)
        return 2
    samples = series(args[0])
    found = drops(samples)
    if "--json" in argv:
        print(json.dumps(dict(found, series=[[t, None if v is None else round(v, 3)] for t, v in samples]) if "--series" in argv else found))
        return 0
    if "--series" in argv:
        for t, v in samples:
            print("%s  %s" % (clock(t), "-" if v is None else "%.3f" % v))
    if found["level"] is None:
        print("nothing to measure in this file")
        return 0
    print("level %.3f, %d samples" % (found["level"], len(samples)))
    for d in found["drops"]:
        print("drop  %s to %s  fine %.3f  (%d%% of the level)" % (clock(d["from"]), clock(d["to"]), d["fine"], round(100 * d["part"])))
    if not found["drops"]:
        print("no drops")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
