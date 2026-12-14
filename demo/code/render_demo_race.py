import argparse, json, math
from pathlib import Path

import imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FPS = 30
W, H = 1920, 1080
WP_PER_DECISION = 4
DRIVE_S_PER_SEG = 0.4
SHOW_TRAJ_HEAD = True
AR_COLOR = (235, 90, 70)
SP_COLOR = (60, 200, 120)
FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
_FC = {}

def F(size, bold=False):
    k = (size, bold)
    if k not in _FC:
        try:
            _FC[k] = ImageFont.truetype(FONT_BOLD if bold else FONT_PATH, size)
        except OSError:
            _FC[k] = ImageFont.load_default()
    return _FC[k]

class Runner:

    def __init__(self, latencies_s, n_wp):
        self.n_dec = len(latencies_s)
        self.n_wp = n_wp
        self.sched = []
        for i, lat in enumerate(latencies_s):
            self.sched.append(("think", max(lat, 0.02), i))
            self.sched.append(("drive", DRIVE_S_PER_SEG, i))
        self.total = sum(d for _, d, _ in self.sched)

    def state(self, t):
        if t >= self.total:
            return True, "done", 1.0, self.n_dec - 1, self.n_wp - 1, 0.0, 1.0
        acc = 0.0
        for phase, dur, di in self.sched:
            if t < acc + dur:
                frac = (t - acc) / dur
                if phase == "think":
                    return False, "think", frac, di, di * WP_PER_DECISION, t - acc, dur
                return False, "drive", frac, di, di * WP_PER_DECISION + frac * WP_PER_DECISION, 0.0, dur
            acc += dur
        return True, "done", 1.0, self.n_dec - 1, self.n_wp - 1, 0.0, 1.0

def ego_pose(course, k):
    k = max(0, min(len(course) - 1, k))
    p = course[k]
    j = min(len(course) - 1, k + 3)
    i = max(0, k - 3)
    d = course[j] - course[i]
    yaw = math.atan2(d[1], d[0]) if np.hypot(d[0], d[1]) > 1e-3 else 0.0
    return p, yaw

def pred_in_course_frame(pred_xyz, course, k):
    p, yaw = ego_pose(course, k)
    c, s = math.cos(yaw), math.sin(yaw)
    out = []
    for x, y, _ in pred_xyz:
        out.append((p[0] + c * x - s * y, p[1] + s * x + c * y))
    return np.array(out)

def draw_bev(d, px, py, size, course, wp, color, decisions_done, pred=None):
    bw = bh = size
    d.rounded_rectangle([px, py, px + bw, py + bh], radius=8, fill=(14, 14, 19), outline=(120, 120, 130), width=2)
    xs, ys = course[:, 0], course[:, 1]
    span = max(max(12.0, float(xs.max()) * 1.12), max(12.0, float(np.abs(ys).max()) * 2.6))
    if pred is not None and len(pred):
        span = max(span, float(np.abs(pred[:, 1]).max()) * 2.6, float(pred[:, 0].max()) * 1.12)

    def to_px(x, y):
        return (px + bw / 2 - y / span * bw * 1.5, py + bh - 12 - x / span * (bh - 24))

    pts = [to_px(a, b) for a, b in zip(xs, ys)]
    d.line(pts, fill=(150, 150, 160), width=3)
    n_dec = len(course) // WP_PER_DECISION
    for i in range(n_dec):
        mx, my = pts[i * WP_PER_DECISION]
        d.ellipse([mx - 3, my - 3, mx + 3, my + 3], fill=color if i < decisions_done else (90, 90, 100))
    k = max(0, min(len(pts) - 1, int(wp)))
    d.line(pts[: k + 1] or pts[:1], fill=color, width=5)
    if pred is not None and len(pred):
        pp = [to_px(a, b) for a, b in pred]
        for i in range(0, len(pp) - 2, 2):
            d.line(pp[i:i + 2], fill=(255, 215, 80), width=3)
    cx, cy = pts[k]
    d.ellipse([cx - 8, cy - 8, cx + 8, cy + 8], fill=color, outline=(255, 255, 255), width=2)
    d.text((px + 8, py + 4), "grey GT path · yellow predicted", font=F(max(10, size // 16)), fill=(200, 200, 210))

def wrap(d, text, font, width):
    words, lines, cur = text.split(), [], ""
    for w_ in words:
        t2 = (cur + " " + w_).strip()
        if d.textlength(t2, font=font) > width:
            lines.append(cur); cur = w_
        else:
            cur = t2
    lines.append(cur)
    return lines

def draw_panel(img, x, y, pw, ph, title, subtitle, color, frames, course, recs, mode, st, elapsed, compact):
    finished, phase, frac, di, wp, think_s, think_total = st
    d = ImageDraw.Draw(img)
    n_wp = len(frames)
    cam = frames[min(n_wp - 1, int(wp))]
    if finished:
        cam = cam.point(lambda v: int(v * 0.5))
    img.paste(cam, (x, y))
    d.rectangle([x, y, x + pw, y + ph], outline=color, width=4)
    ts = 22 if compact else 30
    d.text((x + 6, y - ts - 12), title, font=F(ts, bold=True), fill=color)
    if subtitle:
        tw = d.textlength(title, font=F(ts, bold=True))
        d.text((x + 6 + tw + 18, y - ts - 8), subtitle, font=F(ts - 6), fill=(190, 190, 200))
    rec = recs[min(di, len(recs) - 1)]
    pred = None
    if rec.get("pred_xyz") and phase != "think":
        pred = pred_in_course_frame(rec["pred_xyz"], course, di * WP_PER_DECISION)
    bev = 150 if compact else 198
    draw_bev(d, x + pw - bev - 12, y + 12, bev, course, wp, color, di + (1 if phase != "think" else 0), pred)

    box_y = y + ph + 10
    box_h = 112 if compact else 190
    d.rounded_rectangle([x, box_y, x + pw, box_y + box_h], radius=10, fill=(24, 24, 30), outline=color, width=2)
    fs_head = 18 if compact else 26
    fs_txt = 17 if compact else 24
    fs_coc = 19 if compact else 28
    n_dec = len(recs)
    if finished:
        d.text((x + 40, y + ph // 2 - 60), "COURSE FINISHED", font=F(40 if compact else 56, bold=True), fill=color)
        d.text((x + 40, y + ph // 2 + 10), f"total time  {elapsed:5.2f} s", font=F(30 if compact else 42, bold=True),
               fill=(245, 245, 245))
        d.text((x + 14, box_y + 12), f"{n_dec}/{n_dec} decisions — done", font=F(fs_head, bold=True), fill=color)
        return
    reason_ms = rec["ar_reason_ms"] if mode == "ar" else rec["sp_reason_ms"]
    e2e_ms = rec["e2e_ar_ms"] if mode == "ar" else rec["e2e_sp_ms"]
    coc = rec["coc_ar"] if mode == "ar" else rec["coc_sp"]
    if phase == "think":
        d.text((x + 14, box_y + 10), f"decision {di + 1}/{n_dec} — REASONING", font=F(fs_head, bold=True),
               fill=(250, 200, 90))
        fr = min(1.0, think_s / think_total)
        bar_y = box_y + (34 if compact else 50)
        d.rectangle([x + 14, bar_y, x + 14 + int((pw - 28) * fr), bar_y + (8 if compact else 12)], fill=color)
        d.rectangle([x + 14, bar_y, x + pw - 14, bar_y + (8 if compact else 12)], outline=(90, 90, 100), width=1)
        n_words = len(coc.split())
        if mode == "ar":
            vis = int(fr * n_words)
        else:
            n_it = max(1, int(rec.get("n_iters", 1)))
            vis = int(min(1.0, math.floor(fr * n_it + 1e-9) / n_it) * n_words)
        text = " ".join(coc.split()[:vis])
        stat = f"{think_s*1000:4.0f} / {e2e_ms:4.0f} ms   (reasoning {reason_ms:.0f} ms)"
    else:
        drv = "4 waypoints" if WP_PER_DECISION == 4 else f"{DRIVE_S_PER_SEG:.1f} s"
        d.text((x + 14, box_y + 10), f"decision {di + 1}/{n_dec} done — DRIVING {drv}",
               font=F(fs_head, bold=True), fill=color)
        text = coc
        if mode == "ar" and SHOW_TRAJ_HEAD:
            stat = f"e2e {e2e_ms:.0f} ms = prefill {rec['prefill_ms']:.0f} + reasoning {reason_ms:.0f} + traj {rec.get('diffusion_ms', 0):.0f}"
        elif mode == "ar":
            stat = f"e2e {e2e_ms:.0f} ms = prefill {rec['prefill_ms']:.0f} + reasoning {reason_ms:.0f}"
        else:
            stat = (f"e2e {e2e_ms:.0f} ms · reason {reason_ms:.0f} ms · acc {rec['avg_accept']:.1f} "
                    f"· {rec['speedup_reason']:.1f}× reason · {rec['speedup_e2e']:.2f}× e2e")
    d.text((x + 14, box_y + (46 if compact else 68)), stat, font=F(fs_txt), fill=(220, 220, 225))
    lines = wrap(d, text, F(fs_coc), pw - 40)
    y0 = box_y + (68 if compact else 112)
    for i, ln in enumerate(lines[: (2 if compact else 2)]):
        d.text((x + 16, y0 + (21 if compact else 34) * i), ln, font=F(fs_coc), fill=(235, 235, 235))

def summary(recs):
    m = lambda k: float(np.mean([r[k] for r in recs]))
    s = {k: m(k) for k in ("prefill_ms", "ar_reason_ms", "sp_reason_ms", "diffusion_ms", "e2e_ar_ms", "e2e_sp_ms", "avg_accept")}
    s["reason_x"] = s["ar_reason_ms"] / max(s["sp_reason_ms"], 1e-6)
    s["e2e_x"] = s["e2e_ar_ms"] / max(s["e2e_sp_ms"], 1e-6)
    return s

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack_dir", required=True, help="scene dir with f000.jpg.. and meta.json")
    ap.add_argument("--run", action="append", required=True, help="'GPU label=decisions.json'")
    ap.add_argument("--target_name", default="Alpamayo-R1")
    ap.add_argument("--ours_name", default="Ours (speculative)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--spec_only", action="store_true")
    ap.add_argument("--max_decisions", type=int, default=None)
    ap.add_argument("--quality", type=int, default=8)
    args = ap.parse_args()

    pack = Path(args.pack_dir)
    meta = json.load(open(pack / "meta.json"))
    course = np.array(meta["xyz"])
    global WP_PER_DECISION, DRIVE_S_PER_SEG, SHOW_TRAJ_HEAD
    WP_PER_DECISION = int(meta.get("frames_per_decision", 4))
    DRIVE_S_PER_SEG = WP_PER_DECISION / float(meta.get("fps", 10))
    SHOW_TRAJ_HEAD = meta.get("target", "r1") in ("r1", "r15", None)
    runs = []
    for r in args.run:
        label, path = r.split("=", 1)
        dec = json.load(open(path))
        recs = [dec[k] for k in sorted(dec, key=int) if "error" not in dec[k]]
        if args.max_decisions:
            recs = recs[: args.max_decisions]
        runs.append((label, recs))
    n_dec = min(len(r) for _, r in runs)
    fdir0 = pack / "frames" if (pack / "frames").exists() else pack
    n_frames = len(list(fdir0.glob("f[0-9][0-9][0-9].jpg")))
    n_dec = min(n_dec, n_frames // WP_PER_DECISION)
    runs = [(l, r[:n_dec]) for l, r in runs]
    n_wp = n_dec * WP_PER_DECISION
    course = course[:n_wp]

    if len(runs) == 1 and not args.spec_only:
        pw, ph = 880, 495
        cells = [(40, 96, "ar", 0), (1000, 96, "sp", 0)]
        compact = False
    else:
        ncol = len(runs)
        modes = ["sp"] if args.spec_only else ["ar", "sp"]
        gap = 30
        top = 118
        box = 10 + 112 + 50
        pw = (W - gap * (ncol + 1)) // ncol
        ph_max = (H - top - 40 - box * len(modes)) // len(modes)
        ph = min(int(pw * 9 / 16), ph_max)
        pw = int(ph * 16 / 9)
        gap = (W - pw * ncol) // (ncol + 1)
        row_h = ph + box
        cells = [(gap + c * (pw + gap), top + r * row_h, modes[r], c) for r in range(len(modes)) for c in range(ncol)]
        compact = True
    fdir = pack / "frames" if (pack / "frames").exists() else pack
    frames = [Image.open(fdir / f"f{i:03d}.jpg").convert("RGB").resize((pw, ph)) for i in range(n_wp)]

    runners = {}
    for ci, (label, recs) in enumerate(runs):
        runners[("ar", ci)] = Runner([r["e2e_ar_ms"] / 1000 for r in recs], n_wp)
        runners[("sp", ci)] = Runner([r["e2e_sp_ms"] / 1000 for r in recs], n_wp)
    active = [(m, c) for (_, _, m, c) in cells]
    end_t = max(runners[k].total for k in active) + 1.2
    sums = {ci: summary(recs) for ci, (_, recs) in enumerate(runs)}

    writer = imageio.get_writer(args.out, fps=FPS, quality=args.quality, macro_block_size=8)
    n_written = 0
    gpu_list = ", ".join(l for l, _ in runs)
    for _ in range(int(2.5 * FPS)):
        img = Image.new("RGB", (W, H), (10, 10, 14))
        d = ImageDraw.Draw(img)
        d.text((120, 300), f"{args.target_name}: autoregressive reasoning vs speculative decoding ({args.ours_name})",
               font=F(38, bold=True), fill=(240, 240, 245))
        d.text((120, 380), f"Hardware: {gpu_list}", font=F(34, bold=True), fill=(120, 190, 255))
        d.text((120, 460), f"Same real driving scene, same policy loop: reason, drive 4 waypoints (0.4 s), repeat — "
               f"{n_dec} decisions over {n_wp/10:.1f} s.", font=F(28), fill=(200, 200, 210))
        yy = 530
        for ci, (label, _) in enumerate(runs):
            s = sums[ci]
            d.text((120, yy), f"{label}: reasoning {s['ar_reason_ms']:.0f} → {s['sp_reason_ms']:.0f} ms "
                   f"({s['reason_x']:.1f}×), end-to-end {s['e2e_ar_ms']:.0f} → {s['e2e_sp_ms']:.0f} ms ({s['e2e_x']:.2f}×), "
                   f"accepted {s['avg_accept']:.1f} draft tokens per step", font=F(26, bold=True), fill=(240, 240, 130))
            yy += 44
        d.text((120, yy + 20), "All latencies are measured on the stated GPU, batch 1, bf16, per decision.",
               font=F(24), fill=(170, 170, 180))
        writer.append_data(np.asarray(img)); n_written += 1

    for fi in range(int(end_t * FPS)):
        t = fi / FPS
        img = Image.new("RGB", (W, H), (10, 10, 14))
        d = ImageDraw.Draw(img)
        d.text((40, 14), f"{args.target_name} — the faster the reasoning, the sooner the drive completes",
               font=F(30, bold=True), fill=(240, 240, 245))
        for (x, y, mode, ci) in cells:
            label, recs = runs[ci]
            rn = runners[(mode, ci)]
            st = rn.state(t)
            if mode == "ar":
                title, color, sub = f"{args.target_name} (autoregressive)", AR_COLOR, label
            else:
                title, color, sub = args.ours_name, SP_COLOR, label
            draw_panel(img, x, y, pw, ph, title, sub, color, frames, course, recs, mode, st, min(t, rn.total), compact)
        d.text((40, H - 50), f"wall clock  {t:5.2f} s", font=F(28, bold=True), fill=(230, 230, 235))
        fin = [(runs[c][0], runners[(m, c)].total) for (m, c) in active if runners[(m, c)].state(t)[0]]
        if fin and len(fin) < len(active):
            lbl = ", ".join(f"{l}" for l, _ in fin[:2])
            d.text((420, H - 48), f"finished: {lbl} — others still driving", font=F(24, bold=True), fill=(240, 240, 130))
        writer.append_data(np.asarray(img)); n_written += 1

    for _ in range(int(4.0 * FPS)):
        img = Image.new("RGB", (W, H), (10, 10, 14))
        d = ImageDraw.Draw(img)
        d.text((120, 200), f"{args.target_name}: same {n_dec} decisions, same scene", font=F(40, bold=True), fill=(240, 240, 245))
        yy = 290
        for ci, (label, _) in enumerate(runs):
            s = sums[ci]
            ar_t, sp_t = runners[("ar", ci)].total, runners[("sp", ci)].total
            d.text((120, yy), label, font=F(34, bold=True), fill=(120, 190, 255)); yy += 46
            d.text((160, yy), f"{args.target_name} autoregressive : course done in {ar_t:5.2f} s   "
                   f"(reasoning {s['ar_reason_ms']:.0f} ms, e2e {s['e2e_ar_ms']:.0f} ms per decision)", font=F(27), fill=AR_COLOR); yy += 38
            d.text((160, yy), f"{args.ours_name}            : course done in {sp_t:5.2f} s   "
                   f"(reasoning {s['sp_reason_ms']:.0f} ms, e2e {s['e2e_sp_ms']:.0f} ms per decision)", font=F(27), fill=SP_COLOR); yy += 38
            d.text((160, yy), f"reasoning {s['reason_x']:.1f}× faster, end-to-end {s['e2e_x']:.2f}× faster, "
                   f"{ar_t - sp_t:4.1f} s saved, {s['avg_accept']:.1f} draft tokens accepted per step",
                   font=F(27, bold=True), fill=(240, 240, 130)); yy += 60
        writer.append_data(np.asarray(img)); n_written += 1
    writer.close()
    print(f"WROTE {args.out} ({n_written} frames, {n_written/FPS:.1f} s) " +
          " ".join(f"[{l}: ar {runners[('ar', i)].total:.1f}s sp {runners[('sp', i)].total:.1f}s]" for i, (l, _) in enumerate(runs)))

if __name__ == "__main__":
    main()
