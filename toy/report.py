"""Learning page for one run: .venv/bin/python toy/report.py E0  ->  toy/runs/E0/report.html (self-contained)."""
import base64
import csv
import html
import json
import os
import sys

import cv2
import numpy as np

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, R)
from toy import shapes  # noqa: E402
from utils import voxel_renderer  # noqa: E402

PAD = 8
rend = voxel_renderer(256)


def uri(img, scale=1):
    if scale != 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    return "data:image/png;base64," + base64.b64encode(cv2.imencode(".png", img)[1]).decode()


def view(v):
    c = np.zeros((256,) * 3, np.float32)
    o = [(256 - s) // 2 for s in v.shape]
    c[tuple(slice(a, a + s) for a, s in zip(o, v.shape))] = v
    return rend.render_img(c, 0.4, 0)[78:178, 78:178]


def section(v):
    """Vertical cut through the middle: y up, dark = solid."""
    s = np.clip(np.asarray(v[:, :, v.shape[2] // 2], np.float32), 0, 1)
    return (255 - 215 * s.T[::-1]).astype(np.uint8)


def heat(a, lo, hi):
    """One-hue blue ramp, light = low."""
    t = np.clip((a.T[::-1] - lo) / max(hi - lo, 1e-9), 0, 1)[..., None]
    rgb = np.array([204, 227, 253]) * (1 - t) + np.array([14, 61, 126]) * t
    return rgb[..., ::-1].astype(np.uint8)


def chart(cid, title, note, x, series, ymax, dots, fmt):
    """Line chart: one axis, crosshair and tooltip, labels at the line ends."""
    W, H, L, T, B, RR = 640, 230, 44, 10, 28, 116
    X = lambda v: L + (W - L - RR) * v / max(x)
    Y = lambda v: T + (H - T - B) * (1 - min(v, ymax) / ymax)
    p = []
    for k in range(5):
        v = ymax * k / 4
        p.append('<line class="grid" x1="%d" x2="%d" y1="%.1f" y2="%.1f"/><text x="%d" y="%.1f" text-anchor="end">%s</text>'
                 % (L, W - RR, Y(v), Y(v), L - 6, Y(v) + 4, "%g" % v))
    for v in np.linspace(0, max(x), 5):
        p.append('<text x="%.1f" y="%d" text-anchor="middle">%d</text>' % (X(v), H - 8, v))
    ends = sorted([[Y(s[1][-1]), i] for i, s in enumerate(series)])
    for a, b in zip(ends, ends[1:]):
        b[0] = max(b[0], a[0] + 15)
    endy = {i: y for y, i in ends}
    for i, (name, ys) in enumerate(series):
        p.append('<polyline class="s%d" points="%s"/>' % (i + 1, " ".join("%.1f,%.1f" % (X(a), Y(b)) for a, b in zip(x, ys))))
        if dots:
            p += ['<circle class="d%d" cx="%.1f" cy="%.1f" r="4"/>' % (i + 1, X(a), Y(b)) for a, b in zip(x, ys)]
        p.append('<text class="lab" x="%d" y="%.1f">%s</text>' % (W - RR + 8, endy[i] + 4, name))
    leg = "".join('<span><i class="b%d"></i>%s</span>' % (i + 1, s[0]) for i, s in enumerate(series)) if len(series) > 1 else ""
    data = json.dumps(dict(x=[float(v) for v in x], s=[[n, [round(float(v), 4) for v in ys]] for n, ys in series],
                           L=L, R=W - RR, W=W, fmt=fmt))
    return ('<figure><figcaption><b>%s</b><br>%s</figcaption><div class="leg">%s</div><div class="plot" data-c=\'%s\'>'
            '<svg viewBox="0 0 %d %d" role="img" aria-label="%s">%s<line class="cross" y1="%d" y2="%d"/></svg>'
            '<div class="tip"></div></div></figure>') % (title, note, leg, html.escape(data), W, H, title, "".join(p), T, H - B)


def main(name, words):
    D = os.path.join(R, "toy", "runs", name)
    cfg = json.load(open(D + "/experiment.json"))
    probe = list(csv.DictReader(open(D + "/probe.csv")))
    loss = list(csv.DictReader(open(D + "/losses.csv")))
    its = sorted({int(r["iteration"]) for r in probe})
    g = cfg["groove"]
    body = []
    for pn, size in cfg["probes"].items():
        rows = {int(r["iteration"]): r for r in probe if r["probe"] == pn}
        size = tuple(size)
        want, inp = shapes.grooved(size, **g), shapes.plain(size)
        cells = [("Input", inp, inp.astype(float), "")]
        for it in its:
            raw = np.load(D + "/snap_%05d_%s.npz" % (it, pn))["raw"].astype(np.float32)
            v = raw[PAD:-PAD, PAD:-PAD, PAD:-PAD]
            cells.append(("Iter. %d" % it, raw > 0.4, v, "score %.2f" % float(rows[it]["groove_score"])))
        cells.append(("Target", want, want.astype(float), ""))
        body.append("<h3>%s box, %s voxels</h3><div class='strip'>%s</div>" % (
            {"trained": "Trained", "taller": "Never-seen taller"}.get(pn, pn), " × ".join(map(str, size)),
            "".join("<div><b>%s</b><img alt='3D view' src='%s'><img alt='section' src='%s'><span>%s</span></div>" % (
                t, uri(view(np.asarray(a, np.float32))), uri(section(b), 3), s) for t, a, b, s in cells)))
    px = its
    score = chart("score", "Groove score", "1 = every groove voxel empty and every ridge voxel solid. 0 = no groove pattern.",
                  px, [({"trained": "Trained box", "taller": "Taller box"}.get(pn, pn),
                        [max(0, float(r["groove_score"])) for r in probe if r["probe"] == pn]) for pn in cfg["probes"]], 1, True, 2)
    lx = [int(r["iteration"]) for r in loss]

    def smooth(k):
        v = np.array([float(r[k]) for r in loss])
        return [v[max(0, i - 9):i + 1].mean() for i in range(len(v))]
    rec, adv = smooth("recon"), [("Discriminator, real", smooth("d_real")), ("Discriminator, fake", smooth("d_fake")),
                                 ("Generator", smooth("g"))]
    top = lambda s: next(v for v in (0.5, 1, 2, 3, 4, 6, 8, 12, 20, 40, 100, 1e9) if v >= max(map(max, s)))
    losses = (chart("rec", "Reconstruction loss", "Mean of the last 10 iterations.", lx, [("Reconstruction", rec)], top([rec]), False, 3)
              + chart("adv", "Adversarial losses", "Mean of the last 10 iterations.", lx, adv, top([a[1] for a in adv]), False, 3))
    inside = []
    for it in [i for i in its if i in (0, 50, 250, its[-1])]:
        z = np.load(D + "/snap_%05d_trained.npz" % it)
        ims = []
        for k in range(8):
            a = z["layer_%d" % k]
            ims.append("<div><b>Layer %d</b><img class='act' src='%s'></div>" % (k, uri(heat(a, a.min(), a.max()), max(1, 144 // a.shape[1]))))
        d = z["d_style"]
        ims.append("<div><b>Discriminator</b><img class='act' src='%s'></div>" % uri(heat(d[:, :, d.shape[2] // 2], 0, 1), 7))
        inside.append("<h3>Iteration %d</h3><div class='strip'>%s</div>" % (it, "".join(ims)))
    cols = [("iteration", "Iteration"), ("probe", "Box"), ("groove_score", "Groove score"), ("groove_empty", "Groove empty"),
            ("ridge_solid", "Ridge solid"), ("groove_depth", "Depth, voxels (target %d)" % g["depth"]), ("extra_voxels", "Voxels outside box"),
            ("core_solid", "Core solid"), ("d_style", "Discriminator score"), ("code_norm", "Style code size")]
    tab = "<table><tr>%s</tr>%s</table>" % ("".join("<th>%s</th>" % c[1] for c in cols), "".join(
        "<tr>%s</tr>" % "".join("<td>%s</td>" % (r[c[0]] if c[0] in ("iteration", "probe") else "%g" % round(float(r[c[0]]), 3)) for c in cols) for r in probe))
    page = open(os.path.join(R, "toy", "report_template.html")).read()
    for k, v in dict(TITLE=words["title"], INTRO=words["intro"], FINDINGS=words["findings"], TIMELINE="".join(body), SCORE=score,
                     LOSSES=losses, INSIDE="".join(inside), TABLE=tab, NEXT=words["next"],
                     SETUP="Groove: %(width)d voxels wide, %(depth)d deep, every %(period)d voxels." % g +
                           " Seed %d, %d iterations, %s, %.0f minutes of training." % (cfg["seed"], len(loss), cfg["device"], float(loss[-1]["seconds"]) / 60)).items():
        page = page.replace("{{%s}}" % k, v)
    open(D + "/report.html", "w").write(page)
    print(D + "/report.html")


if __name__ == "__main__":
    w = os.path.join(R, "toy", "notes", sys.argv[1] + ".json")
    main(sys.argv[1], json.load(open(w)) if os.path.exists(w) else dict(title=sys.argv[1], intro="", findings="", next=""))
