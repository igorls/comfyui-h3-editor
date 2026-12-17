#!/usr/bin/env python3
"""Drive the H3 Editor over HTTP. Python standard library only.

    python h3.py check
    python h3.py create "Morning teaser"
    python h3.py ops Morning_teaser shots.json
    python h3.py wait Morning_teaser
    python h3.py summary Morning_teaser
    python h3.py look Morning_teaser <clip id>
    python h3.py notes Morning_teaser

The editor lives in the user's ComfyUI. Set H3_EDITOR_URL, or pass --url, when it is
not at http://127.0.0.1:8188. Run any command with -h for its options.
"""

import argparse
import json
import mimetypes
import os
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

URL = os.environ.get("H3_EDITOR_URL", "http://127.0.0.1:8188").rstrip("/")


class Refused(Exception):
    pass


def request(method, path, body=None, timeout=120, raw=False, headers=None):
    data = None
    headers = dict(headers or {})
    if body is not None and not hasattr(body, "read"):
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    elif body is not None:
        data = body
    req = urllib.request.Request(URL + path, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            payload = response.read()
    except urllib.error.HTTPError as error:
        text = error.read().decode("utf-8", errors="replace")
        try:
            reason = json.loads(text)
        except ValueError:
            reason = {"error": text.strip()[:600] or error.reason}
        if not isinstance(reason, dict):
            reason = {"error": str(reason)}
        raise Refused(reason.get("error") or json.dumps(reason, ensure_ascii=False))
    except urllib.error.URLError as error:
        raise Refused("cannot reach the H3 Editor at %s: %s. Is the user's ComfyUI running?" % (URL, error.reason))
    return payload if raw else json.loads(payload or b"null")


def api(method, path, body=None, timeout=120):
    return request(method, "/h3take/api" + path, body, timeout)


def project_path(name):
    return "/project/" + urllib.parse.quote(name, safe="")


def download(file, subfolder, target):
    query = urllib.parse.urlencode({"filename": file, "subfolder": subfolder or "", "type": "output"})
    data = request("GET", "/view?" + query, raw=True, timeout=600)
    os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
    with open(target, "wb") as f:
        f.write(data)
    return os.path.abspath(target)


def upload(path, file_path, fields):
    """Multipart upload streamed from a temporary file, so large recordings are fine."""
    boundary = uuid.uuid4().hex
    kind = mimetypes.guess_type(file_path)[0] or "application/octet-stream"
    with tempfile.TemporaryFile() as body:
        for name, value in fields.items():
            if value is None:
                continue
            body.write(("--%s\r\nContent-Disposition: form-data; name=\"%s\"\r\n\r\n%s\r\n" % (boundary, name, value)).encode("utf-8"))
        body.write(("--%s\r\nContent-Disposition: form-data; name=\"file\"; filename=\"%s\"\r\nContent-Type: %s\r\n\r\n"
                    % (boundary, os.path.basename(file_path), kind)).encode("utf-8"))
        with open(file_path, "rb") as source:
            shutil.copyfileobj(source, body, 1 << 20)
        body.write(("\r\n--%s--\r\n" % boundary).encode("utf-8"))
        length = body.tell()
        body.seek(0)
        return json.loads(request("POST", "/h3take/api" + path, body, timeout=1800, raw=True, headers={
            "Content-Type": "multipart/form-data; boundary=%s" % boundary, "Content-Length": str(length)}))


def show(value):
    print(json.dumps(value, indent=1, ensure_ascii=False))


def text_summary(s):
    lines = ["%s  revision %s  %s  %s  %s (%s frames at %s fps)" % (
        s["name"], s["revision"], s.get("format", "16:9"), s.get("language", "English"), s["length"], s["frames"], s["fps"])]
    lines.append("Style: " + (s.get("style") or "none"))
    if s.get("audio_crossfade"):
        lines.append("Audio crossfade: %d frames (project default on hard cuts)" % s["audio_crossfade"])
    if s["cast"]:
        lines.append("Cast:")
        for p in s["cast"]:
            has = [k for k in ("picture", "voice") if p.get(k)]
            lines.append("  %-10s %-18s %s%s" % (p["id"], p["name"], " and ".join(has) or "nothing",
                                                 (". " + p["description"]) if p.get("description") else ""))
    if s.get("bins"):
        lines.append("Bins: " + ", ".join("%s %s (%s clips)" % (b["id"], b["name"], b["clips"]) for b in s["bins"]))
    lines.append("Timeline:")
    if not s["timeline"]:
        lines.append("  empty")
    states = {c["id"]: c for c in s["clips"]}
    for t in s["timeline"]:
        clip = states.get(t["clip"], {})
        extra = []
        if t.get("speed"):
            extra.append("speed %s" % t["speed"])
        if t.get("transition"):
            extra.append("%s %s frames" % (t["transition"]["type"], t["transition"]["frames"]))
        if t.get("audio_crossfade") is not None:
            extra.append("audio_crossfade %s frames" % t["audio_crossfade"])
        lines.append("  %s  frames %4s-%-4s  item %-10s clip %-10s %-22s %-14s in %s out %s%s" % (
            t["at"], t["start"], t["end"], t["item"], t["clip"], t["name"][:22], clip.get("state", "?"),
            t["in"], t["out"], ("  " + ", ".join(extra)) if extra else ""))
    for g in s["gaps"]:
        lines.append("  gap at frames %s-%s, black in the export" % (g["start"], g["end"]))
    for sound in s.get("sounds", []):
        line = "  sound %s  %s  frames %s-%s  volume %g" % (
            sound["sound"], sound["name"], sound["start"], sound["end"], sound["gain"])
        if sound.get("fade_in") or sound.get("fade_out"):
            line += "  fades %s in / %s out (frames)" % (sound.get("fade_in", 0), sound.get("fade_out", 0))
        if sound.get("gain_points"):
            line += "  curve (source frame, level): " + ", ".join(
                "%d/%g" % (p["frame"], p["gain"]) for p in sound["gain_points"])
        lines.append(line)
    placed = {t["clip"] for t in s["timeline"]}
    loose = [c for c in s["clips"] if c["id"] not in placed]
    if loose:
        lines.append("Clips not on the timeline:")
        for c in loose:
            lines.append("  clip %-10s %-22s %s" % (c["id"], c["name"][:22], c["state"]))
    for c in s["clips"]:
        if c.get("error"):
            lines.append("Failed: %s %s: %s" % (c["id"], c["name"], c["error"]))
        if c["state"] == "source changed":
            lines.append("Source changed: %s %s joins a clip that moved or changed. Render it again." % (c["id"], c["name"]))
    waiting = [n for n in s.get("notes") or [] if n["status"] == "open"]
    if waiting:
        lines.append("Open notes (python h3.py notes <project> shows each one's picture):")
        for n in waiting:
            lines.append("  %-10s %s  clip %-10s %-22s %s%s" % (
                n["note"], n["at"] or "off the timeline", n["clip"], n["name"][:22], n["text"][:90],
                "  (on an earlier take)" if n.get("earlier_take") else ""))
    if s["rendering"]:
        lines.append("Rendering: " + ", ".join("%s (%s)" % (r["clip"], r["quality"]) for r in s["rendering"]))
    return "\n".join(lines)


def read_ops(source):
    raw = sys.stdin.read() if source == "-" else open(source, encoding="utf-8").read()
    data = json.loads(raw)
    return data if isinstance(data, dict) else {"ops": data}


def find_clip(project, clip_id):
    for clip in project["clips"]:
        if clip["id"] == clip_id:
            return clip
    raise Refused("no clip %s in %s" % (clip_id, project.get("name")))


def active_take(clip):
    takes = clip.get("takes") or []
    return next((t for t in takes if t["id"] == clip.get("active")), takes[-1] if takes else None)


def main():
    global URL
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", help="ComfyUI address. Default %s" % URL)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("check", help="Is the editor reachable? Lists the projects.")
    sub.add_parser("projects", help="List projects by folder name.")
    p = sub.add_parser("create", help="Create a project, or open it if it exists. Prints its folder name.")
    p.add_argument("name")
    p = sub.add_parser("summary", help="The cut in brief: cast, timeline with timecodes and ids, gaps, failures.")
    p.add_argument("project")
    p.add_argument("--json", action="store_true", help="The raw summary as JSON.")
    p = sub.add_parser("ops", help="Apply a batch of operations from a JSON file, or - for stdin.")
    p.add_argument("project")
    p.add_argument("file")
    p = sub.add_parser("render", help="Render one clip. Drafts unless --final.")
    p.add_argument("project")
    p.add_argument("clips", nargs="+")
    p.add_argument("--final", action="store_true")
    p.add_argument("--upscale", action="store_true", help="Enlarge each clip's final two times (a new take), instead of rendering.")
    p.add_argument("--seed", type=int)
    p.add_argument("--detail", type=float, help="With --upscale and RelayVSR: how much of the detail the upscaler adds is kept, 0 to 1. Default 0.5.")
    p.add_argument("--upscaler", choices=["relayvsr", "seedvr2", "vosr2"], help="With --upscale: which upscaler. VOSR2 is experimental and must be chosen explicitly. Default: first installed video upscaler.")
    p = sub.add_parser("cuts", help="A score from 0 to 100 for every cut between two rendered clips, worst first.")
    p.add_argument("project")
    p.add_argument("--json", action="store_true", help="The raw scores as JSON.")
    p = sub.add_parser("detail", help="How sharp each clip on the timeline is at the cut's size, which are soft next to the rest, and which extensions have drifted from their shot's first take.")
    p.add_argument("project")
    p.add_argument("--json", action="store_true", help="The raw numbers as JSON.")
    p = sub.add_parser("rate", help="Rate a range of the cut against a rubric with Gemini (needs the user's key set in the editor).")
    p.add_argument("project")
    p.add_argument("--from", dest="first", type=int, default=0, help="First timeline frame of the range.")
    p.add_argument("--to", dest="last", type=int, default=None, help="Frame the range stops before. Default: the end of the cut.")
    p.add_argument("--json", action="store_true", help="The raw rating as JSON.")
    p = sub.add_parser("wait", help="Wait until nothing is rendering, then print the summary.")
    p.add_argument("project")
    p.add_argument("--timeout", type=float, default=1800, help="Seconds. Default 1800.")
    p = sub.add_parser("import", help="Import a video or a picture as footage on the timeline.")
    p.add_argument("project")
    p.add_argument("path")
    p.add_argument("--name")
    p.add_argument("--seconds", type=float, help="How long a picture lasts. Default 4.")
    p.add_argument("--fit", choices=("contain", "cover"), help="contain keeps the whole picture (default), cover fills the frame.")
    p.add_argument("--from", dest="start_seconds", type=float, help="Start this many seconds into the video.")
    p.add_argument("--to", dest="end_seconds", type=float, help="Stop at this many seconds into the video.")
    p.add_argument("--at", type=int, help="Timeline frame to place it at. Default: the end.")
    p.add_argument("--no-place", action="store_true", help="Keep it in the bin only.")
    p = sub.add_parser("asset", help="Upload a picture or a sound. Prints the asset to use in ops.")
    p.add_argument("project")
    p.add_argument("path")
    p = sub.add_parser("voice-from", help="Take up to 30 s of sound, as a voice asset, from a timeline item or a clip.")
    p.add_argument("project")
    p.add_argument("source", help="A timeline item id (the part on the timeline) or a clip id (its active take from the start).")
    p = sub.add_parser("grab-frame", help="Save one frame of a timeline item as a picture asset, e.g. for a first frame.")
    p.add_argument("project")
    p.add_argument("item")
    p.add_argument("--at", type=int, help="Timeline frame. Default: the item's last frame.")
    p.add_argument("--out", help="Also download it here.")
    p = sub.add_parser("look", help="Download a sheet of frames from a clip's active take, to look at. No clip: every clip on the timeline.")
    p.add_argument("project")
    p.add_argument("clip", nargs="?")
    p.add_argument("--detail", action="store_true", help="4 large frames instead of 12 small ones: for faces, lettering, hands.")
    p.add_argument("--first", type=int, help="First frame of the take to show.")
    p.add_argument("--last", type=int, help="Stop before this frame of the take.")
    p.add_argument("--count", type=int, help="How many frames, 1 to 24.")
    p.add_argument("--out", help="Folder. Default: h3-look/<project> in the system's temporary folder.")
    p = sub.add_parser("notes", help="The notes a reviewer pinned to frames: each one's text, where it is, and its picture with the drawing on it.")
    p.add_argument("project")
    p.add_argument("--all", action="store_true", help="Resolved notes too.")
    p.add_argument("--out", help="Folder for the pictures. Default: h3-notes/<project> in the system's temporary folder.")
    p = sub.add_parser("export", help="Join the timeline into one video in ComfyUI's output folder.")
    p.add_argument("project")
    p.add_argument("--from", dest="first", type=int, help="First timeline frame to export, inclusive.")
    p.add_argument("--to", dest="last", type=int, help="Stop before this timeline frame. Give both ends for a range.")
    p.add_argument("--format", choices=["mp4", "webm-alpha"], default="mp4", help="Media format. Defaults to MP4.")
    p.add_argument("--matte", choices=["flat", "light"], help="WebM alpha key. Defaults to flat; light keys glow on black.")
    p.add_argument("--out", help="Also download it here.")
    p = sub.add_parser("pack", help="Download a project as one zip, to open on another machine with unpack or in the editor.")
    p.add_argument("project")
    p.add_argument("--keep", choices=["all", "cut", "text"], default="cut",
                   help="all: every take and export. cut (default): the takes the timeline shows, footage, pictures and sounds. text: no renders.")
    p.add_argument("--out", help="Where to save it. Default: <project>.h3project.zip here.")
    p.add_argument("--sizes", action="store_true", help="Only print how big the zip is at each level.")
    p = sub.add_parser("unpack", help="Open a project zip as a new project. Prints its folder name.")
    p.add_argument("zip")
    p = sub.add_parser("history", help="Revisions, newest first.")
    p.add_argument("project")
    p = sub.add_parser("restore", help="Go back to a revision. Takes rendered since are kept.")
    p.add_argument("project")
    p.add_argument("revision", type=int)
    args = parser.parse_args()
    if args.url:
        URL = args.url.rstrip("/")

    c = args.command
    if c in ("check", "projects"):
        found = api("GET", "/projects")
        projects = found["projects"]
        if c == "check":
            print("H3 Editor %s answers at %s." % (found.get("release", "(an older release)"), URL))
        print("Projects: " + (", ".join(projects) if projects else "none yet"))
    elif c == "create":
        made = api("POST", "/projects", {"name": args.name})
        print(made["folder"])
    elif c == "cuts":
        found = api("GET", project_path(args.project) + "/cuts")
        if args.json:
            print(json.dumps(found, indent=1, ensure_ascii=False))
        else:
            for cut in sorted(found["cuts"], key=lambda x: 101 if x["score"] is None else x["score"]):
                print("%4s  %-12s at frame %-6d %s > %s  %s" % ("-" if cut["score"] is None else cut["score"], cut["kind"], cut["at"],
                                                              cut["before"], cut["after"], "; ".join(cut["notes"])))
                moved = cut.get("movement")
                if moved and moved["notes"]:
                    print("%4s  %-12s at frame %-6d %s > %s  %s" % ("-" if moved["score"] is None else moved["score"], "move: " + moved["kind"], cut["at"],
                                                                  cut["before"], cut["after"], "; ".join(moved["notes"])))
                parts = cut.get("parts")
                if parts and parts["notes"]:
                    print("%4s  %-12s at frame %-6d %s > %s  %s" % ("-" if parts["score"] is None else parts["score"], "parts: " + parts["kind"], cut["at"],
                                                                  cut["before"], cut["after"], "; ".join(parts["notes"])))
                heard = cut.get("sound")
                if heard and heard["kind"] not in ("continuous", "silent"):
                    print("%4s  %-12s at frame %-6d %s > %s  %s" % (heard["score"], "sound: " + heard["kind"], cut["at"], cut["before"], cut["after"],
                                                                  "; ".join(heard["notes"])))
            for cut in found.get("effects") or []:
                print("%4s  %-12s at frame %-6d %s of VFX clip %s  %s" % ("-" if cut["score"] is None else cut["score"], cut["kind"], cut["at"],
                                                                         "into the start" if cut["edge"] == "start" else "out of the end",
                                                                         cut["effect"], "; ".join(cut["notes"])))
            for row in found.get("inside") or []:
                span = " for %d frames" % row["length"] if row.get("length") else ""
                print("%4s  %-14s at frame %-6d inside %s, frame %d of its take%s  %s" % (row["score"], "inside: " + row["kind"], row["at"], row["item"],
                                                                                        row["frame"], span, "; ".join(row["notes"])))
            for row in found.get("sound_inside") or []:
                print("%4s  %-14s at frame %-6d inside %s, frame %d of its take  %s" % (row["score"], "sound: " + row["kind"], row["at"], row["item"],
                                                                                        row["frame"], "; ".join(row["notes"])))
            for row in found.get("lips") or []:
                print("%4s  %-14s at frame %-6d %s  offset %+d frames, confidence %.1f  %s" % (
                    row["score"], "lips: " + row["kind"], row["at"], row["item"], row["offset"], row["conf"], "; ".join(row["notes"])))
            if found.get("lips_missing"):
                print("   -  lips: not measured; needs %s in models/syncnet" % " and ".join(found["lips_missing"]))
            for row in found.get("scene") or []:
                if row["kind"] != "holds":
                    print("%4s  %-14s at frame %-6d %s  %d%% of the background changed%s  %s" % (
                        row["score"], "place: " + row["kind"], row["at"], row["item"], round(row["share"] * 100),
                        " since its shot began" if row.get("since_shot") else "", "; ".join(row["notes"])))
            if found.get("scene_missing"):
                print("   -  place: not measured; needs %s in models/matting" % " and ".join(found["scene_missing"]))
            elif found.get("scene_off"):
                print("   -  place: not measured; %s" % found["scene_off"])
            for row in found.get("arrivals") or []:
                if row["kind"] != "arrives":
                    print("%4s  %-14s at frame %-6d %s  %s" % (row["score"], "arrival", row["at"], row["item"], "; ".join(row["notes"])))
            for row in found.get("continuity") or []:
                fix = (" | Fix: " + row["fix"]) if row.get("fix") else ""
                print("%4s  %-14s at frame %-6d %s%s" % (row["score"], "cont: " + row["kind"], row.get("at", 0), "; ".join(row.get("notes") or []), fix))
            print("worst: %s" % found["worst"])
    elif c == "detail":
        found = api("GET", project_path(args.project) + "/detail")
        if args.json:
            print(json.dumps(found, indent=1, ensure_ascii=False))
        else:
            for row in found["clips"]:
                drift = row.get("drift")
                print("%-5s %-10s at frame %-6d fine %s  %s%s" % (
                    "DRIFT" if drift and drift["drifted"] else "SOFT" if row["soft"] else "", row["item"], row["at"],
                    "-" if row["fine"] is None else "%.3f" % row["fine"],
                    "" if row["part"] is None else "%d%% of the cut's level" % round(100 * row["part"]),
                    "" if not drift else "  | %+d%% texture against %s, where its shot began" % (round(100 * drift["change"]), drift["root"])))
            print("level: %s at %s" % (found["level"], "x".join(str(n) for n in found["size"] or [])))
    elif c == "rate":
        body = {"from": args.first}
        if args.last is not None:
            body["to"] = args.last
        made = api("POST", project_path(args.project) + "/rate", body)["rating"]
        if args.json:
            print(json.dumps(made, indent=1, ensure_ascii=False))
        else:
            for row in made["rows"]:
                if row.get("error"):
                    print("   -   %-24s %s" % (row["title"], row["error"]))
                else:
                    if row["of"] == 1:      # a check: how likely its good end is
                        print(" %3d%%  %-26s %s" % (round(100 * row["part"]), row["title"], row["level"]))
                    else:
                        sure = "" if row.get("confidence") is None else " (%d%% sure)" % round(100 * row["confidence"])
                        print("%3.1f/%d  %-26s %s%s" % (row["score"], row["of"], row["title"], row["level"], sure))
    elif c == "summary":
        s = api("GET", project_path(args.project) + "/summary")
        print(json.dumps(s, indent=1, ensure_ascii=False) if args.json else text_summary(s))
    elif c == "ops":
        result = api("POST", project_path(args.project) + "/ops", read_ops(args.file), timeout=600)
        show(result["results"])
        print(text_summary(result["summary"]))
    elif c == "render":
        ops = [{"op": "render", "clip": clip, "quality": "upscale" if args.upscale else "final" if args.final else "draft"} for clip in args.clips]
        if args.seed is not None:
            for op in ops:
                op["seed"] = args.seed
        if args.detail is not None:
            for op in ops:
                op["detail"] = args.detail
        if args.upscaler:
            for op in ops:
                op["upscaler"] = args.upscaler
        show(api("POST", project_path(args.project) + "/ops", {"ops": ops}, timeout=600)["results"])
    elif c == "wait":
        deadline = time.monotonic() + args.timeout
        while True:
            left = max(1, min(1800, deadline - time.monotonic()))
            s = api("GET", project_path(args.project) + "/wait?timeout=%d" % left, timeout=left + 60)
            if not s["timed_out"] or time.monotonic() >= deadline:
                break
        if s["timed_out"]:
            print("Still rendering after %d s." % args.timeout)
        print(text_summary(s))
    elif c == "import":
        fields = {"name": args.name, "seconds": args.seconds, "fit": args.fit, "start_seconds": args.start_seconds,
                  "end_seconds": args.end_seconds, "start": args.at, "place": "false" if args.no_place else None}
        made = upload(project_path(args.project) + "/import", args.path, fields)
        print("clip %s, item %s, %s frames" % (made["clip"], made["item"], made["frames"]))
    elif c == "asset":
        show(upload(project_path(args.project) + "/asset", args.path, {}))
    elif c == "voice-from":
        project = api("GET", project_path(args.project))
        item = next((i for i in project["timeline"] if i["id"] == args.source), None)
        clip = find_clip(project, item["clip"] if item else args.source)
        take = active_take(clip)
        if not take:
            raise Refused("%s has no render yet" % clip["name"])
        first, last = (item["in"], item["out"]) if item else (0, take["frames"])
        show(api("POST", project_path(args.project) + "/grab_sound",
                 {"file": take["file"], "subfolder": take["subfolder"], "first": first, "last": last}))
    elif c == "grab-frame":
        project = api("GET", project_path(args.project))
        item = next((i for i in project["timeline"] if i["id"] == args.item), None)
        if not item:
            raise Refused("no timeline item %s" % args.item)
        take = active_take(find_clip(project, item["clip"]))
        if not take:
            raise Refused("that clip has no render yet")
        speed = item.get("speed") or 1
        length = max(1, round((item["out"] - item["in"]) / speed))
        at = item["start"] + length - 1 if args.at is None else args.at
        frame = min(take["frames"] - 1, max(0, round(item["in"] + (at - item["start"]) * speed)))
        asset = api("POST", project_path(args.project) + "/grab", {"file": take["file"], "subfolder": take["subfolder"], "frame": frame})
        show(asset)
        if args.out:
            print(download(asset["file"], asset["subfolder"], args.out))
    elif c == "look":
        project = api("GET", project_path(args.project))
        out = args.out or os.path.join(tempfile.gettempdir(), "h3-look", args.project)
        if args.clip:
            clips = [find_clip(project, args.clip)]
        else:
            order = [i["clip"] for i in sorted(project["timeline"], key=lambda i: i["start"])]
            clips = [find_clip(project, c_id) for c_id in dict.fromkeys(order)]
        for clip in clips:
            take = active_take(clip)
            if not take:
                print("%s %s: no render yet" % (clip["id"], clip["name"]))
                continue
            request_body = {"filename": take["file"], "subfolder": take["subfolder"], "frames": take["frames"],
                            "first": args.first, "last": args.last,
                            "count": args.count or (4 if args.detail else 12), "tile_width": 960 if args.detail else 384}
            made = api("POST", "/sheet", request_body)
            target = os.path.join(out, made["sheet"].replace(".sheet", "_sheet"))
            print(download(made["sheet"], take["subfolder"], target))
            print("  %s %s, take %s of %s, %s, %s frames. Frames in reading order: %s" % (
                clip["id"], clip["name"], clip["takes"].index(take) + 1, len(clip["takes"]), take.get("quality"),
                take["frames"], ", ".join(str(n) for n in made["picked"])))
            if args.clip:
                print("  video: %s/view?%s" % (URL, urllib.parse.urlencode({"filename": take["file"], "subfolder": take["subfolder"], "type": "output"})))
    elif c == "notes":
        found = api("GET", project_path(args.project) + "/summary").get("notes") or []
        rows = [n for n in found if args.all or n["status"] == "open"]
        if not rows:
            print("No open notes." if not args.all else "No notes.")
        out = args.out or os.path.join(tempfile.gettempdir(), "h3-notes", args.project)
        project = api("GET", project_path(args.project)) if rows else None
        for n in rows:
            span = ("frames %s to %s" % (n["range"]["from"], n["range"]["to"])) if n.get("range") else "frame %s" % n["frame"]
            print("%s  %s  %s %s, take %s, %s of the take; on the timeline at %s%s" % (
                n["note"], n["status"], n["clip"], n["name"], n["take"], span, n["at"] or "nothing (that frame is not in the cut)",
                ". Written on an earlier take than the clip shows now" if n.get("earlier_take") else ""))
            print("  " + n["text"].replace("\n", "\n  "))
            print("  Points at " + n["where"] + (", by " + n["author"] if n.get("author") else ""))
            if n.get("resolution"):
                print("  Resolved: " + n["resolution"])
            still = n.get("still")
            if not still:
                # A note an agent wrote has no picture: the frame itself, without a drawing.
                take = next((t for c in project["clips"] if c["id"] == n["clip"] for t in c.get("takes") or [] if t["id"] == n["take"]), None)
                if take:
                    still = api("POST", project_path(args.project) + "/grab", {"file": take["file"], "subfolder": take["subfolder"], "frame": n["frame"]})
            if still:
                # The id comes from the project file, so only its plain characters name the picture.
                name = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in str(n["note"]))[:64] or "note"
                print("  " + download(still["file"], still.get("subfolder"), os.path.join(out, name + ".png")))
    elif c == "export":
        if (args.first is None) != (args.last is None):
            raise SystemExit("A range needs both --from and --to (exclusive).")
        if args.matte and args.format != "webm-alpha":
            raise SystemExit("An alpha matte needs --format webm-alpha.")
        body = {} if args.first is None else {"range": {"from": args.first, "to": args.last}}
        if args.format != "mp4":
            body["format"] = args.format
            if args.matte:
                body["matte"] = args.matte
        made = api("POST", project_path(args.project) + "/export", body, timeout=1800)
        print("Exported to ComfyUI's output folder: %s/%s" % (made["subfolder"], made["filename"]))
        if args.out:
            print(download(made["filename"], made["subfolder"], args.out))
    elif c == "pack":
        if args.sizes:
            found = api("GET", project_path(args.project) + "/archive")
            for keep in ("all", "cut", "text"):
                level = found["levels"][keep]
                print("%-5s %8.1f MB  %d files%s" % (keep, level["bytes"] / 1e6, level["files"],
                                                     "  (%d it uses are in another project)" % level["outside"] if level["outside"] else ""))
        else:
            target = os.path.abspath(args.out or args.project + ".h3project.zip")
            # Streamed to the file as it comes: a project can be gigabytes.
            req = urllib.request.Request(URL + "/h3take/api" + project_path(args.project) + "/archive?keep=" + args.keep)
            try:
                with urllib.request.urlopen(req, timeout=3600) as response, open(target, "wb") as f:
                    shutil.copyfileobj(response, f, 1 << 20)
            except urllib.error.HTTPError as error:
                raise SystemExit("Refused: %s" % error.read().decode("utf-8", errors="replace")[:400])
            print("%s (%.1f MB)" % (target, os.path.getsize(target) / 1e6))
    elif c == "unpack":
        size = os.path.getsize(args.zip)
        with open(args.zip, "rb") as body:
            made = request("POST", "/h3take/api/projects/open", body, timeout=3600,
                           headers={"Content-Type": "application/zip", "Content-Length": str(size)})
        print(made["folder"])
        if made.get("missing_loras"):
            print("Not on this machine: " + ", ".join(made["missing_loras"]))
        if made.get("patches_off"):
            print("Model patches switched off, for the user to switch on: " + ", ".join(made["patches_off"]))
        if made.get("outside"):
            print("Files it used from other projects, not in the zip: %d" % len(made["outside"]))
    elif c == "history":
        for r in api("GET", project_path(args.project) + "/history")["revisions"]:
            print("%5s  %s  %-8s %s clips, %s frames" % (r["revision"], time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(r["time"])),
                                                       r["source"], r["clips"], r["frames"]))
    elif c == "restore":
        made = api("POST", project_path(args.project) + "/restore", {"revision": args.revision})
        print("Restored as revision %s." % made["revision"])
        print(text_summary(made["summary"]))


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        main()
    except Refused as error:
        print("Refused: %s" % error, file=sys.stderr)
        sys.exit(1)
