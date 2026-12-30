"""Draws the charts of this repository as SVG, one file for light and one for dark pages. Only needs Python.

    python3 assets/make_charts.py

The numbers are those of benchmarks/hy4.1-flash.md. The codebook figure is computed from the formula in SPEC.md.
"""
import collections
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI','Noto Sans',Helvetica,Arial,sans-serif"
NAMES = ["HaloTQ", "EXL3", "Q4_K_M"]
THEMES = {
    "light": dict(bg="#ffffff", text="#191919", muted="#666666", grid="#e4e4e4", axis="#b5b5b5",
                  series=["#257de0", "#f47230", "#00b894"], ramp=["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#0f4a96"]),
    "dark": dict(bg="#0d1117", text="#efefef", muted="#9c9c9c", grid="#262c36", axis="#4b525d",
                 series=["#338ced", "#e76624", "#00a888"], ramp=["#0e3d7e", "#1757ac", "#2370cd", "#338ced", "#6aabf1", "#b6d5f8"]),
}


class Svg:
    def __init__(self, w, h, theme, title):
        self.t = theme
        self.out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" '
                    f'aria-label="{title}" font-family="{FONT}">', f'<rect width="{w}" height="{h}" rx="8" fill="{theme["bg"]}"/>']

    def text(self, x, y, s, size=13, color="text", anchor="start", weight=400):
        self.out.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{self.t[color]}" text-anchor="{anchor}" '
                        f'font-weight="{weight}">{s}</text>')

    def line(self, x1, y1, x2, y2, color, width=1):
        self.out.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" '
                        f'stroke-width="{width}" stroke-linecap="round"/>')

    def bar(self, x, y, w, h, color, r=4):
        """Horizontal bar: square at the baseline, rounded at the end."""
        self.out.append(f'<path d="M{x:.1f} {y:.1f}h{w - r:.1f}a{r} {r} 0 0 1 {r} {r}v{h - 2 * r:.1f}a{r} {r} 0 0 1 -{r} {r}'
                        f'h-{w - r:.1f}z" fill="{color}"/>')

    def rect(self, x, y, w, h, color, r=0):
        self.out.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{r}" fill="{color}"/>')

    def dot(self, x, y, color, r=4.5):
        self.out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{color}" stroke="{self.t["bg"]}" stroke-width="2"/>')

    def legend(self, x, y, names=NAMES, colors=None):
        for name, color in zip(names, colors or self.t["series"]):
            self.rect(x, y - 10, 11, 11, color, 3)
            self.text(x + 17, y, name, 13, "muted")
            x += 34 + 7.6 * len(name)

    def save(self, name):
        (HERE / name).write_text("\n".join(self.out + ["</svg>"]) + "\n")


def speed(th, mode):
    panels = [("Reading the prompt", [926, 804, 889], "{:.0f}"), ("Writing", [25.2, 23.8, 20.6], "{:.1f}"),
              ("Writing prose, with the drafter", [34.5, 32.4, 28.7], "{:.1f}"),
              ("Copying text, with the drafter", [111.4, 95.4, 91.2], "{:.1f}")]
    s = Svg(860, 330, th, "Speed of HaloTQ, EXL3 and Q4_K_M in tokens per second")
    s.text(24, 34, "Hy4.1 Flash on Strix Halo, tokens per second", 17, weight=600)
    s.text(24, 55, "One user, after 4,096 tokens of context. Longer is faster.", 13, "muted")
    for i, (title, values, fmt) in enumerate(panels):
        x, y = 24 + (i % 2) * 418, 92 + (i // 2) * 120
        s.text(x, y, title, 14, weight=600)
        for k, v in enumerate(values):
            by = y + 14 + k * 26
            s.text(x, by + 14, NAMES[k], 13, "muted")
            w = v / max(values) * 270
            s.bar(x + 62, by, w, 19, th["series"][k])
            s.text(x + 62 + w + 8, by + 14, fmt.format(v), 13, weight=600 if k == 0 else 400)
    s.save(f"speed-{mode}.svg")


def users(th, mode):
    n = [1, 2, 4, 6, 8]
    panels = [("No drafter", [[25.2, 45.7, 77.3, 101.7, 122.6], [23.8, 43.6, 73.4, 93.3, 111.8], [20.5, 37.7, 64.3, 81.9, 94.9]]),
              ("With the DFly2.1 drafter, prose", [[36.2, 61.2, 96.6, 101.4, 122.3], [31.7, 52.2, 82.9, 93.3, 111.6],
                                                   [28.3, 47.4, 74.2, 81.8, 94.8]])]
    s = Svg(860, 370, th, "Total tokens per second for 1 to 8 users")
    s.text(24, 34, "Total tokens per second for 1 to 8 users", 17, weight=600)
    s.text(24, 55, "Decoding only, everyone sends the same prompt. From 6 users on, the drafter pauses.", 13, "muted")
    s.legend(24, 82)
    for p, (title, rows) in enumerate(panels):
        x0, x1, y0, y1 = 60 + p * 418, 370 + p * 418, 320, 132
        s.text(x0 - 36, 112, title, 14, weight=600)
        fx, fy = lambda u: x0 + 12 + (u - 1) / 7 * (x1 - x0 - 12), lambda v: y0 - v / 125 * (y0 - y1)
        for v in (0, 25, 50, 75, 100, 125):
            s.line(x0, fy(v), x1, fy(v), th["axis"] if v == 0 else th["grid"])
            s.text(x0 - 8, fy(v) + 4, v, 12, "muted", "end")
        for u in n:
            s.text(fx(u), y0 + 19, u, 12, "muted", "middle")
        s.text((x0 + x1) / 2, y0 + 37, "users", 12, "muted", "middle")
        for k in (2, 1, 0):
            pts = " ".join(f"{fx(u):.1f},{fy(v):.1f}" for u, v in zip(n, rows[k]))
            s.out.append(f'<polyline points="{pts}" fill="none" stroke="{th["series"][k]}" stroke-width="2" stroke-linejoin="round"/>')
            for u, v in zip(n, rows[k]):
                s.dot(fx(u), fy(v), th["series"][k], 4)
            s.text(x1 + 9, fy(rows[k][-1]) + 4, f"{rows[k][-1]:.0f}", 13, weight=600 if k == 0 else 400)
    s.save(f"users-{mode}.svg")


# Mean KL of the other format minus HaloTQ's, with the 95% interval: (value, low, high), in units of 0.001.
KL = [("All", (0.3, -0.1, 0.7), (1.3, 0.9, 1.8)), ("Code", (0.6, 0.1, 1.2), (1.7, 1.1, 2.5)), ("Math", (0.4, 0.2, 0.6), (0.8, 0.6, 1.1)),
      ("Tools", (1.2, 0.9, 1.4), (1.8, 1.5, 2.0)), ("Chat", (-0.1, -1.5, 1.4), (0.9, -0.7, 2.7)),
      ("Chinese", (-0.4, -2.0, 1.1), (0.6, -1.0, 2.0)), ("European", (0.3, -0.7, 1.4), (2.2, 1.0, 3.3))]


def quality(th, mode):
    s = Svg(860, 420, th, "Difference in KL from BF16, against HaloTQ, with 95% intervals")
    s.text(24, 34, "How much further from the original than HaloTQ?", 17, weight=600)
    s.text(24, 55, "Difference in mean KL from BF16, ×0.001. A line that crosses zero is no measurable difference.", 13, "muted")
    s.legend(24, 82, ["EXL3 against HaloTQ", "Q4_K_M against HaloTQ"], th["series"][1:])
    x0, x1, y0 = 120, 830, 110
    fx = lambda v: x0 + (v + 2.5) / 6 * (x1 - x0)
    bottom = y0 + 38 * len(KL)
    for v in range(-2, 4):
        s.line(fx(v), y0, fx(v), bottom, th["axis"] if v == 0 else th["grid"], 1.5 if v == 0 else 1)
        s.text(fx(v), bottom + 18, f"{v:+d}" if v else "0", 12, "muted", "middle")
    s.text(fx(0) - 12, bottom + 36, "◀ closer to BF16 than HaloTQ", 12, "muted", "end")
    s.text(fx(0) + 12, bottom + 36, "further from BF16 than HaloTQ ▶", 12, "muted")
    for i, (name, *rows) in enumerate(KL):
        y = y0 + 38 * i + 19
        s.text(24, y + 4, name, 14, weight=600 if i == 0 else 400)
        for k, (v, lo, hi) in enumerate(rows):
            yy, c = y - 7 + 14 * k, th["series"][k + 1]
            s.line(fx(lo), yy, fx(hi), yy, c, 2)
            s.dot(fx(v), yy, c, 5)
    s.save(f"quality-{mode}.svg")


def value(s, a, b):
    h = (s * a + b) & 0x3F3F3F3F
    return (h & 63) + (h >> 8 & 63) + (h >> 16 & 63) + (h >> 24 & 63) - 126


def codebook(th, mode):
    first = [value(s, 0xB5297B, 0x2545F491) for s in range(65536)]
    second = [value(s, 0xF5A8B3, 0xE635B171) for s in range(65536)]
    s = Svg(860, 400, th, "The values of the HaloTQ codebook")
    s.text(24, 34, "What the 65,536 trellis states can say", 17, weight=600)
    s.text(24, 55, "Every state, computed with the formula in the specification. There is no table.", 13, "muted")
    # Left: how many states give each value.
    count = collections.Counter(v // 6 for v in first)
    x0, w, y0 = 40, 370, 340
    s.text(24, 92, "The first weight follows a bell curve, as rotated weights do", 14, weight=600)
    lo, hi = -21, 20
    bw = w / (hi - lo + 1)
    for b in range(lo, hi + 1):
        h = count[b] / max(count.values()) * 215
        if h > 0.3:
            s.rect(x0 + (b - lo) * bw, y0 - h, bw - 2, h, th["series"][0], 1.5)
    s.line(x0, y0, x0 + w, y0, th["axis"])
    for v in (-126, -63, 0, 63, 126):
        s.text(x0 + (v / 6 - lo) * bw, y0 + 19, v, 12, "muted", "middle")
    s.text(x0 + w / 2, y0 + 39, "value", 12, "muted", "middle")
    # Right: how the two weights of one state are spread.
    s.text(470, 92, "The two weights of a B2 state are unrelated", 14, weight=600)
    grid = collections.Counter(((a + 126) // 8, (b + 126) // 8) for a, b in zip(first, second))
    top, cell, gx, gy = max(grid.values()), 6.8, 510, 340
    for (a, b), n in sorted(grid.items()):
        level = min(5, int(6 * (n / top) ** 0.5))
        s.rect(gx + a * cell, gy - (b + 1) * cell, cell - 0.8, cell - 0.8, th["ramp"][level], 1)
    for v in (-126, 0, 126):
        p = (v + 126) / 8 * cell
        s.text(gx + p, gy + 19, v, 12, "muted", "middle")
        s.text(gx - 8, gy - p + 4, v, 12, "muted", "end")
    s.text(gx + 107, gy + 39, "first weight", 12, "muted", "middle")
    s.text(gx - 44, 112, "second weight", 12, "muted")
    s.text(842, 112, "darker = more states" if mode == "light" else "lighter = more states", 12, "muted", "end")
    s.save(f"codebook-{mode}.svg")


def trellis(th, mode):
    s = Svg(860, 330, th, "How a HaloTQ tile is decoded, step by step")
    blue, box, cell = th["series"][0], th["grid"], 26
    s.text(24, 34, "Four bits in, one weight out", 17, weight=600)
    s.text(24, 55, "Each step shifts new bits into a 16-bit state. The 12 bits that stay link every weight to the ones before it.", 13, "muted")
    bits = "0110100111000101101100101110"
    for step in range(3):
        y = 92 + step * 74
        s.text(24, y + 18, f"Step {step + 1}", 14, weight=600)
        for i, b in enumerate(bits[:24]):
            inside, new = step * 4 <= i < step * 4 + 16, step * 4 + 12 <= i < step * 4 + 16
            x = 88 + i * (cell - 6)
            if inside:
                s.rect(x, y, cell - 8, 26, blue if new else box, 3)
            if i < step * 4 + 16:
                color = "text" if inside else "axis"
                s.out.append(f'<text x="{x + 9}" y="{y + 18}" font-size="13" text-anchor="middle" font-family="ui-monospace,monospace" '
                             f'fill="{"#ffffff" if new else th[color]}">{b}</text>')
        state = int(bits[step * 4:step * 4 + 16], 2)
        s.text(582, y + 18, "state × a + b", 13, "muted")
        s.text(676, y + 18, "→", 14, "muted")
        s.text(700, y + 18, f"{value(state, 0xB5297B, 0x2545F491):+d}".replace("-", "−").replace("+0", "0"), 15, weight=600)
        s.text(746, y + 18, "× row scale", 13, "muted")
    s.rect(88, 300, 11, 11, blue, 3)
    s.text(105, 310, "new bits, read from memory", 13, "muted")
    s.rect(300, 300, 11, 11, box, 3)
    s.text(317, 310, "bits kept from earlier steps", 13, "muted")
    s.save(f"trellis-{mode}.svg")


for mode, th in THEMES.items():
    for draw in (speed, users, quality, codebook, trellis):
        draw(th, mode)
