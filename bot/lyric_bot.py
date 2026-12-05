#!/usr/bin/env python3
"""
Lyric Bot - turns a song file (lyrics + timing) into a vertical 9:16 lyric
video and sends it to your TikTok drafts/inbox, where you add the sound from
TikTok's library and tap Post.

Commands
  python lyric_bot.py render songs/jingle_bells.json     # make one video
  python lyric_bot.py run                                # render + upload every new song
  python lyric_bot.py run --no-upload                    # render only
  python lyric_bot.py upload out/jingle_bells.mp4        # upload an existing video
  python lyric_bot.py auth                               # one-time TikTok login
  python lyric_bot.py status <publish_id>                # check an upload

Needs: Python 3.9+, ffmpeg on PATH, and `pip install pillow numpy requests`.
Only use lyrics that are public domain or that you own.
"""
import argparse
import json
import math
import os
import random
import secrets
import subprocess
import sys
import time
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent
FONTS_DIR = ROOT / "fonts"
OUT_DIR = ROOT / "out"
SONGS_DIR = ROOT / "songs"
CONFIG_PATH = ROOT / "config.json"
STATE_PATH = ROOT / "state.json"

W, H, FPS = 1080, 1920, 30
BG_W, BG_H = 540, 960          # background is drawn at half size, then upscaled
LOOP = 8.0                     # seconds; background loops seamlessly

# ASS colours are &HAABBGGRR (alpha 00 = solid)
THEMES = {
    "festive": dict(top=(128, 14, 28), bottom=(8, 58, 34), particles="snow",
                    sung="&H0037C8FF", unsung="&H00FFFFFF", outline="&H00140608",
                    nxt="&H70FFFFFF", title="&H0037C8FF"),
    "minimal": dict(top=(16, 16, 18), bottom=(28, 28, 32), particles=None,
                    sung="&H00FFFFFF", unsung="&H00707070", outline="&H00000000",
                    nxt="&H90FFFFFF", title="&H00FFFFFF"),
    "bold":    dict(top=(92, 24, 168), bottom=(255, 64, 129), particles="bokeh",
                    sung="&H0000E6FF", unsung="&H00FFFFFF", outline="&H00401020",
                    nxt="&H70FFFFFF", title="&H0000E6FF"),
}
FONT_NAME = "Poppins"


# --------------------------------------------------------------------------- #
# Background
# --------------------------------------------------------------------------- #
def gradient(top, bottom):
    t = np.linspace(0, 1, BG_H)[:, None, None]
    img = (1 - t) * np.array(top) + t * np.array(bottom)
    img = np.repeat(img, BG_W, axis=1)
    # soft vignette
    yy, xx = np.mgrid[0:BG_H, 0:BG_W]
    d = np.sqrt(((xx - BG_W / 2) / (BG_W * 0.75)) ** 2 + ((yy - BG_H / 2) / (BG_H * 0.75)) ** 2)
    img *= np.clip(1.15 - 0.45 * d, 0.55, 1.0)[..., None]
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def make_particles(kind, rng):
    if kind == "snow":
        return [dict(x=rng.uniform(0, BG_W), y=rng.uniform(0, BG_H + 20),
                     r=rng.choice([1, 1, 1.5, 2, 2.5, 3]), amp=rng.uniform(4, 18),
                     ph=rng.uniform(0, 2 * math.pi), alpha=rng.randint(120, 230))
                for _ in range(170)]
    if kind == "bokeh":
        return [dict(x=rng.uniform(0, BG_W), y=rng.uniform(0, BG_H + 160),
                     r=rng.uniform(18, 60), amp=rng.uniform(6, 20),
                     ph=rng.uniform(0, 2 * math.pi), alpha=rng.randint(25, 60))
                for _ in range(26)]
    return []


def draw_frame(base, kind, parts, t):
    if not kind:
        return base
    layer = Image.new("RGBA", (BG_W, BG_H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    phase = 2 * math.pi * t / LOOP
    for p in parts:
        if kind == "snow":
            span = BG_H + 20
            cycles = 1 if p["r"] < 2 else 2          # bigger flakes fall faster
            y = (p["y"] + cycles * span * t / LOOP) % span - 10
            x = p["x"] + p["amp"] * math.sin(phase + p["ph"])
        else:  # bokeh drifts upward
            span = BG_H + 160
            y = (p["y"] - span * t / LOOP) % span - 80
            x = p["x"] + p["amp"] * math.sin(phase + p["ph"])
        r = p["r"]
        d.ellipse((x - r, y - r, x + r, y + r), fill=(255, 255, 255, p["alpha"]))
    if kind == "bokeh":
        layer = layer.filter(ImageFilter.GaussianBlur(6))
    out = base.convert("RGBA")
    out.alpha_composite(layer)
    return out.convert("RGB")


def render_background(theme, path):
    th = THEMES[theme]
    rng = random.Random(theme)
    base = gradient(th["top"], th["bottom"])
    parts = make_particles(th["particles"], rng)
    frames = int(LOOP * FPS) if th["particles"] else 1
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{BG_W}x{BG_H}", "-r", str(FPS), "-i", "-",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p", str(path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(frames):
        proc.stdin.write(draw_frame(base, th["particles"], parts, i / FPS).tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg failed while rendering the background")


# --------------------------------------------------------------------------- #
# Lyrics -> ASS subtitles
# --------------------------------------------------------------------------- #
def ts(sec):
    sec = max(0.0, sec)
    h = int(sec // 3600)
    m = int(sec % 3600 // 60)
    s = sec % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def esc(text):
    return text.replace("\\", "\\\\").replace("{", "(").replace("}", ")")


def build_timeline(song):
    """Returns [(start, end, text)], plus total video length."""
    intro = float(song.get("intro_seconds", 2.5))
    default = float(song.get("seconds_per_line", 2.5))
    lines = song["lines"]
    starts = song.get("start_times")              # optional exact cue times
    out = []
    t = intro
    for i, ln in enumerate(lines):
        text = ln if isinstance(ln, str) else ln["text"]
        dur = default if isinstance(ln, str) else float(ln.get("seconds", default))
        start = float(starts[i]) if starts else t
        end = float(starts[i + 1]) if starts and i + 1 < len(starts) else start + dur
        out.append((start, end, text))
        t = end
    total = out[-1][1] + float(song.get("outro_seconds", 2.0))
    return out, total


def karaoke(text, dur):
    """Word-by-word highlight (\\kf) spread over ~85% of the line."""
    words = text.split()
    weights = [len(w) + 2 for w in words]
    budget = dur * 85  # centiseconds
    parts = []
    for w, wt in zip(words, weights):
        cs = max(8, int(budget * wt / sum(weights)))
        parts.append(f"{{\\kf{cs}}}{esc(w)}")
    return " ".join(parts)


def build_ass(song, theme, path):
    th = THEMES[theme]
    timeline, total = build_timeline(song)
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {W}
PlayResY: {H}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Lyric,{FONT_NAME},118,{th['sung']},{th['unsung']},{th['outline']},&H80000000,-1,0,0,0,100,100,0,0,1,5,3,5,90,90,0,1
Style: Next,{FONT_NAME},66,{th['nxt']},{th['nxt']},{th['outline']},&H80000000,-1,0,0,0,100,100,0,0,1,3,0,8,110,110,0,1
Style: Title,{FONT_NAME},140,{th['title']},{th['title']},{th['outline']},&H80000000,-1,0,0,0,100,100,0,0,1,6,4,5,80,80,0,1
Style: Sub,{FONT_NAME},60,&H00FFFFFF,&H00FFFFFF,{th['outline']},&H80000000,-1,0,0,0,100,100,2,0,1,3,0,5,80,80,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    ev = []
    first = timeline[0][0]
    if first > 0.6:
        ev.append(f"Dialogue: 0,{ts(0)},{ts(first)},Title,,0,0,0,,"
                  f"{{\\pos(540,880)\\fad(250,250)\\fscx80\\fscy80\\t(0,300,\\fscx100\\fscy100)}}{esc(song['title'])}")
        sub = song.get("subtitle", "sing along")
        ev.append(f"Dialogue: 0,{ts(0.3)},{ts(first)},Sub,,0,0,0,,"
                  f"{{\\pos(540,1040)\\fad(300,250)}}{esc(sub)}")
    for i, (start, end, text) in enumerate(timeline):
        dur = end - start
        ev.append(f"Dialogue: 1,{ts(start)},{ts(end)},Lyric,,0,0,0,,"
                  f"{{\\pos(540,900)\\fad(110,110)\\fscx86\\fscy86\\t(0,170,\\fscx100\\fscy100)}}"
                  f"{karaoke(text, dur)}")
        if i + 1 < len(timeline):
            ev.append(f"Dialogue: 0,{ts(start)},{ts(end)},Next,,0,0,0,,"
                      f"{{\\pos(540,1170)\\fad(160,110)}}{esc(timeline[i + 1][2])}")
    outro = song.get("outro_text")
    last_end = timeline[-1][1]
    if outro:
        ev.append(f"Dialogue: 0,{ts(last_end)},{ts(total)},Title,,0,0,0,,"
                  f"{{\\pos(540,900)\\fad(250,300)}}{esc(outro)}")
    Path(path).write_text(header + "\n".join(ev) + "\n", encoding="utf-8")
    return total


# --------------------------------------------------------------------------- #
# Render
# --------------------------------------------------------------------------- #
def render(song_path, out_dir=OUT_DIR):
    song_path = Path(song_path)
    song = json.loads(song_path.read_text(encoding="utf-8"))
    sid = song.get("id", song_path.stem)
    theme = song.get("theme", "festive")
    if theme not in THEMES:
        raise SystemExit(f"Unknown theme '{theme}'. Choose: {', '.join(THEMES)}")
    out_dir = Path(out_dir)
    work = out_dir / "_work"
    work.mkdir(parents=True, exist_ok=True)

    bg = work / f"bg_{theme}.mp4"
    if not bg.exists():
        print(f"  drawing {theme} background…")
        render_background(theme, bg)

    ass = work / f"{sid}.ass"
    total = build_ass(song, theme, ass)
    out = out_dir / f"{sid}.mp4"

    audio = song.get("audio")  # optional: bake in your own royalty-free track
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-stream_loop", "-1", "-i", str(bg)]
    if audio:
        cmd += ["-i", str((song_path.parent / audio).resolve())]
    else:
        cmd += ["-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo"]  # silent track
    ass_arg = str(ass).replace("\\", "/").replace(":", "\\:")
    fonts_arg = str(FONTS_DIR).replace("\\", "/").replace(":", "\\:")
    vf = f"scale={W}:{H}:flags=bicubic,ass='{ass_arg}':fontsdir='{fonts_arg}',format=yuv420p"
    cmd += ["-t", f"{total:.2f}", "-vf", vf, "-r", str(FPS),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-c:a", "aac", "-b:a", "128k", "-shortest", "-movflags", "+faststart", str(out)]
    subprocess.run(cmd, check=True)

    if song.get("caption"):
        (out_dir / f"{sid}_caption.txt").write_text(song["caption"] + "\n", encoding="utf-8")
    print(f"  ✓ {out}  ({total:.1f}s)")
    return out


# --------------------------------------------------------------------------- #
# TikTok (Content Posting API -> creator's inbox / drafts)
# --------------------------------------------------------------------------- #
API = "https://open.tiktokapis.com/v2"
AUTH_URL = "https://www.tiktok.com/v2/auth/authorize/"
MB = 1024 * 1024


def load_json(path, default):
    return json.loads(Path(path).read_text()) if Path(path).exists() else default


def save_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2))


ENV_KEYS = (("client_key", "TIKTOK_CLIENT_KEY"), ("client_secret", "TIKTOK_CLIENT_SECRET"),
            ("redirect_uri", "TIKTOK_REDIRECT_URI"))


def cfg():
    """Settings from config.json, overridden by environment variables (GitHub Secrets)."""
    c = load_json(CONFIG_PATH, {})
    for key, env in ENV_KEYS:
        if os.environ.get(env):
            c[key] = os.environ[env]
    if not c.get("client_key") or not c.get("client_secret"):
        raise SystemExit("Missing TikTok app keys: set TIKTOK_CLIENT_KEY / TIKTOK_CLIENT_SECRET "
                         "(GitHub Secrets) or fill in config.json.")
    return c


def save_cfg(c):
    # never write keys that came from the environment back to disk
    keep = {k: v for k, v in c.items()
            if not any(k == key and os.environ.get(env) for key, env in ENV_KEYS)}
    save_json(CONFIG_PATH, keep)


def token_request(data):
    import requests
    r = requests.post(f"{API}/oauth/token/", data=data, timeout=30,
                      headers={"Content-Type": "application/x-www-form-urlencoded"})
    j = r.json()
    if "access_token" not in j:
        raise SystemExit(f"TikTok token error: {j}")
    c = cfg()
    c.update(access_token=j["access_token"], refresh_token=j.get("refresh_token", c.get("refresh_token")),
             expires_at=time.time() + int(j.get("expires_in", 86400)) - 120)
    save_cfg(c)
    return c["access_token"]


def access_token():
    c = cfg()
    if c.get("access_token") and time.time() < c.get("expires_at", 0):
        return c["access_token"]
    if not c.get("refresh_token"):
        raise SystemExit("Not logged in to TikTok yet. Run: python lyric_bot.py auth")
    return token_request(dict(client_key=c["client_key"], client_secret=c["client_secret"],
                              grant_type="refresh_token", refresh_token=c["refresh_token"]))


def cmd_auth(code=None):
    c = cfg()
    if not code:
        q = dict(client_key=c["client_key"], scope="user.info.basic,video.upload",
                 response_type="code", redirect_uri=c["redirect_uri"], state=secrets.token_urlsafe(12))
        print("1) Open this link, log in, and approve:\n")
        print(AUTH_URL + "?" + urllib.parse.urlencode(q))
        print("\n2) You'll land on your redirect URL. Copy the `code=` value from the address bar, then run:")
        print("   python lyric_bot.py auth --code PASTE_CODE_HERE")
        return
    code = urllib.parse.unquote(code)
    token_request(dict(client_key=c["client_key"], client_secret=c["client_secret"], code=code,
                       grant_type="authorization_code", redirect_uri=c["redirect_uri"]))
    print("✓ Logged in to TikTok. Login saved.")


def upload_to_inbox(video_path):
    import requests
    token = access_token()
    size = os.path.getsize(video_path)
    if size <= 5 * MB:
        chunk, count = size, 1
    else:
        chunk = 10 * MB
        count = size // chunk          # last chunk absorbs the remainder
    r = requests.post(f"{API}/post/publish/inbox/video/init/", timeout=30,
                      headers={"Authorization": f"Bearer {token}",
                               "Content-Type": "application/json; charset=UTF-8"},
                      json={"source_info": {"source": "FILE_UPLOAD", "video_size": size,
                                            "chunk_size": chunk, "total_chunk_count": count}})
    j = r.json()
    if j.get("error", {}).get("code") != "ok":
        raise RuntimeError(f"TikTok init failed: {j.get('error')}")
    upload_url, publish_id = j["data"]["upload_url"], j["data"]["publish_id"]

    with open(video_path, "rb") as f:
        for i in range(count):
            first = i * chunk
            last = size - 1 if i == count - 1 else first + chunk - 1
            f.seek(first)
            body = f.read(last - first + 1)
            for attempt in range(4):
                p = requests.put(upload_url, data=body, timeout=300, headers={
                    "Content-Type": "video/mp4", "Content-Length": str(len(body)),
                    "Content-Range": f"bytes {first}-{last}/{size}"})
                if p.status_code in (200, 201, 206):
                    break
                if p.status_code < 500 or attempt == 3:
                    raise RuntimeError(f"Chunk {i + 1}/{count} failed: HTTP {p.status_code} {p.text[:200]}")
                time.sleep(2 ** attempt)
    return publish_id


def cmd_status(publish_id):
    import requests
    r = requests.post(f"{API}/post/publish/status/fetch/", timeout=30,
                      headers={"Authorization": f"Bearer {access_token()}",
                               "Content-Type": "application/json; charset=UTF-8"},
                      json={"publish_id": publish_id})
    print(json.dumps(r.json(), indent=2))


# --------------------------------------------------------------------------- #
# Batch run
# --------------------------------------------------------------------------- #
def cmd_run(songs_dir, upload=True, max_uploads=5):
    state = load_json(STATE_PATH, {})
    songs = sorted(Path(songs_dir).glob("*.json"))
    done = 0
    for sp in songs:
        sid = json.loads(sp.read_text(encoding="utf-8")).get("id", sp.stem)
        entry = state.get(sid, {})
        if upload and entry.get("publish_id"):
            continue
        if not upload and entry.get("video"):
            continue
        if upload and done >= max_uploads:
            print(f"Reached {max_uploads} uploads for this run (TikTok allows ~5 pending drafts per 24h).")
            break
        print(f"▶ {sid}")
        video = render(sp)
        entry.update(video=str(video), rendered_at=datetime.now(timezone.utc).isoformat())
        if upload:
            entry["publish_id"] = upload_to_inbox(video)
            entry["uploaded_at"] = datetime.now(timezone.utc).isoformat()
            print(f"  ✓ sent to TikTok inbox (publish_id {entry['publish_id']})")
            done += 1
        state[sid] = entry
        save_json(STATE_PATH, state)
    print("Done." if songs else f"No songs found in {songs_dir}")


def main():
    ap = argparse.ArgumentParser(description="Lyric videos -> TikTok drafts")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("render"); p.add_argument("song"); p.add_argument("--out", default=str(OUT_DIR))
    p = sub.add_parser("upload"); p.add_argument("video")
    p = sub.add_parser("run"); p.add_argument("--songs", default=str(SONGS_DIR))
    p.add_argument("--no-upload", action="store_true"); p.add_argument("--max", type=int, default=5)
    p = sub.add_parser("auth"); p.add_argument("--code")
    p = sub.add_parser("status"); p.add_argument("publish_id")
    a = ap.parse_args()

    if a.cmd == "render":
        render(a.song, a.out)
    elif a.cmd == "upload":
        print("publish_id:", upload_to_inbox(a.video))
    elif a.cmd == "run":
        cmd_run(a.songs, upload=not a.no_upload, max_uploads=a.max)
    elif a.cmd == "auth":
        cmd_auth(a.code)
    elif a.cmd == "status":
        cmd_status(a.publish_id)


if __name__ == "__main__":
    main()
