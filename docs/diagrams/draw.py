"""Draws the diagrams in docs/images.

Run from the repository root:

    pip install pillow
    python docs/diagrams/draw.py
"""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent.parent / "images"
SCALE = 2  # draw at 2x so the images stay sharp on high-DPI screens

FONT_DIRS = ["/usr/share/fonts/truetype/dejavu", "/Library/Fonts", "C:/Windows/Fonts"]

INK = (33, 37, 41)
MUTED = (100, 108, 118)
LINE = (90, 98, 110)
BLUE = (219, 234, 254)
GREEN = (220, 252, 231)
PURPLE = (237, 233, 254)
AMBER = (254, 243, 199)
GRAY = (241, 243, 245)
RED = (254, 226, 226)
WHITE = (255, 255, 255)


def font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    for d in FONT_DIRS:
        path = Path(d) / name
        if path.exists():
            return ImageFont.truetype(str(path), size * SCALE)
    return ImageFont.load_default()


class Canvas:
    def __init__(self, width, height, title):
        self.img = Image.new("RGB", (width * SCALE, height * SCALE), WHITE)
        self.d = ImageDraw.Draw(self.img)
        self.text(width / 2, 28, title, size=20, bold=True)

    def text(self, x, y, s, size=13, bold=False, color=INK, anchor="mm"):
        self.d.text((x * SCALE, y * SCALE), s, font=font(size, bold), fill=color, anchor=anchor)

    def box(self, x, y, w, h, title, lines=(), fill=GRAY, size=13):
        s = SCALE
        self.d.rounded_rectangle(
            (x * s, y * s, (x + w) * s, (y + h) * s), radius=10 * s, fill=fill, outline=LINE, width=s
        )
        n = len(lines) + 1
        line_h = size + 6
        top = y + h / 2 - (n - 1) * line_h / 2
        self.text(x + w / 2, top, title, size=size + 1, bold=True)
        for i, line in enumerate(lines, start=1):
            self.text(x + w / 2, top + i * line_h, line, size=size, color=MUTED)

    def token(self, x, y, s, fill=WHITE, w=None):
        w = w or max(34, 9 * len(s) + 14)
        self.d.rounded_rectangle(
            (x * SCALE, y * SCALE, (x + w) * SCALE, (y + 26) * SCALE),
            radius=5 * SCALE, fill=fill, outline=LINE, width=SCALE,
        )
        self.text(x + w / 2, y + 13, s, size=12)
        return x + w + 4

    def arrow(self, points, label=None, label_at=None, dashed=False):
        s = SCALE
        pts = [(px * s, py * s) for px, py in points]
        for a, b in zip(pts, pts[1:]):
            if dashed:
                self._dashed(a, b)
            else:
                self.d.line([a, b], fill=LINE, width=2 * s)
        (x1, y1), (x2, y2) = pts[-2], pts[-1]
        length = max(((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5, 1)
        ux, uy = (x2 - x1) / length, (y2 - y1) / length
        size = 9 * s
        left = (x2 - ux * size - uy * size * 0.55, y2 - uy * size + ux * size * 0.55)
        right = (x2 - ux * size + uy * size * 0.55, y2 - uy * size - ux * size * 0.55)
        self.d.polygon([(x2, y2), left, right], fill=LINE)
        if label:
            lx, ly = label_at or ((points[0][0] + points[-1][0]) / 2, (points[0][1] + points[-1][1]) / 2)
            self.text(lx, ly, label, size=12, color=MUTED)

    def _dashed(self, a, b, dash=8):
        (x1, y1), (x2, y2) = a, b
        length = max(((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5, 1)
        steps = int(length / (dash * SCALE))
        for i in range(0, steps, 2):
            t1, t2 = i / steps, min((i + 1) / steps, 1)
            self.d.line(
                [(x1 + (x2 - x1) * t1, y1 + (y2 - y1) * t1), (x1 + (x2 - x1) * t2, y1 + (y2 - y1) * t2)],
                fill=LINE, width=2 * SCALE,
            )

    def save(self, name):
        OUT.mkdir(parents=True, exist_ok=True)
        self.img.save(OUT / name, optimize=True)


def architecture():
    c = Canvas(900, 620, "How a request flows through Mini-LLM-Server")
    c.box(40, 70, 260, 90, "Chat UI", ["React + Chakra UI", "frontend/, localhost:5173"], fill=BLUE)
    c.box(600, 70, 260, 90, "API", ["FastAPI, backend/app/api/routes.py", "localhost:8000, checks the request"], fill=BLUE)
    c.arrow([(300, 100), (600, 100)], "POST /api/generate", (450, 88))
    c.text(450, 116, "prompt, max_tokens, temperature, switches", size=11, color=MUTED)
    c.arrow([(600, 135), (300, 135)], "completion + timing + draft stats", (450, 150))

    c.box(530, 200, 330, 100, "LLMEngine", ["backend/app/core/llm.py", "tokenizes the prompt, checks context length,", "runs one request at a time"], fill=GREEN)
    c.arrow([(695, 160), (695, 200)])

    c.box(330, 220, 160, 60, "use_speculative?", fill=AMBER)
    c.arrow([(530, 250), (490, 250)])

    c.box(40, 350, 380, 110, "Speculative decoding", ["optimizations/speculative.py", "draft model (gpt2) guesses a few tokens,", "target model (gpt2-medium) checks them", "in one forward pass"], fill=PURPLE)
    c.box(480, 350, 380, 110, "Standard decoding", ["target_model.generate() from transformers", "one target forward pass per token"], fill=PURPLE)
    c.arrow([(370, 280), (370, 320), (230, 320), (230, 350)], "on", (300, 334))
    c.arrow([(450, 280), (450, 320), (670, 320), (670, 350)], "off", (560, 334))

    c.box(40, 500, 820, 80, "KV cache switch (use_kv_cache)", ["optimizations/kv_cache.py: reuse keys and values of earlier tokens instead of recomputing them;", "in speculative decoding, entries for rejected guesses are cropped away"], fill=GRAY)
    c.arrow([(230, 460), (230, 500)], dashed=True)
    c.arrow([(670, 460), (670, 500)], dashed=True)
    c.text(450, 606, "Both paths sample from the target model's distribution, so the switches change speed, not what the model can say.", size=12, color=MUTED)
    c.save("architecture.png")


def speculative():
    c = Canvas(900, 690, "Speculative decoding, one step")
    x0, w = 60, 520
    steps = [
        ("1. Draft model guesses k tokens", ["k = NUM_DRAFT_TOKENS (5 by default)", "the small model proposes them one at a time, keeping its probabilities q"], BLUE),
        ("2. Target model checks all guesses at once", ["one forward pass over the text + k guesses gives its probabilities p"], GREEN),
        ("3. Walk the guesses left to right", ["keep guess i with probability min(1, p / q)", "(temperature 0: keep it only if it is the target's top token)"], AMBER),
        ("4. Add one token from the target", ["after a rejection: sample from max(0, p - q), rescaled", "if every guess was kept: a bonus token from p"], PURPLE),
        ("5. Crop the KV caches", ["drop cached keys and values for the rejected guesses"], GRAY),
    ]
    y = 70
    for i, (title, lines, fill) in enumerate(steps):
        h = 66 + 10 * len(lines)
        c.box(x0, y, w, h, title, lines, fill=fill)
        if i < len(steps) - 1:
            c.arrow([(x0 + w / 2, y + h), (x0 + w / 2, y + h + 24)])
        y += h + 24
    c.box(x0 + 110, y, 300, 60, "max_tokens or end-of-text?", fill=AMBER)
    c.arrow([(x0 + 110, y + 30), (25, y + 30), (25, 100), (x0, 100)], "no: next step", (75, y + 46))
    c.arrow([(x0 + 410, y + 30), (x0 + 480, y + 30)])
    c.text(x0 + 515, y + 30, "done", size=14, bold=True)

    # Worked example on the right.
    ex = 620
    c.text(ex + 130, 80, "Example, k = 4", size=14, bold=True)
    c.text(ex, 112, "Text so far", size=12, color=MUTED, anchor="lm")
    nx = ex
    for t in ["The", "cat", "sat", "on"]:
        nx = c.token(nx, 124, t)
    c.text(ex, 176, "Draft guesses", size=12, color=MUTED, anchor="lm")
    nx = ex
    for t in ["the", "mat", "and", "slept"]:
        nx = c.token(nx, 188, t, fill=BLUE)
    c.text(ex, 240, "Target's verdict", size=12, color=MUTED, anchor="lm")
    nx = ex
    for guess, mark, fill in [("the", "\u2713", GREEN), ("mat", "\u2713", GREEN), ("and", "\u2717", RED), ("slept", "", WHITE)]:
        nx = c.token(nx, 252, mark, fill=fill, w=max(34, 9 * len(guess) + 14))
    c.text(ex, 304, "Kept + 1 target token", size=12, color=MUTED, anchor="lm")
    nx = ex
    for t, fill in [("the", GREEN), ("mat", GREEN), ("purred", PURPLE)]:
        nx = c.token(nx, 316, t, fill=fill)
    for i, line in enumerate([
        "3 new tokens for one pass of the",
        "big model, instead of one pass per",
        "token. \"and\" was rejected, so",
        "\"purred\" was sampled in its place",
        "and \"slept\" was thrown away.",
        "",
        "The output follows the target",
        "model's distribution exactly",
        "(Leviathan et al., 2023).",
    ]):
        c.text(ex, 372 + i * 20, line, size=12, color=MUTED, anchor="lm")
    c.save("speculative_decoding.png")


def kv_cache():
    c = Canvas(900, 560, "KV cache: reuse work from earlier tokens")
    for col, (title, cached) in enumerate([("Without KV cache", False), ("With KV cache", True)]):
        x = 40 + col * 440
        c.text(x + 190, 70, title, size=15, bold=True)
        rows = [["The", "cat", "sat"], ["The", "cat", "sat", "on"], ["The", "cat", "sat", "on", "the"]]
        for r, toks in enumerate(rows):
            y = 100 + r * 56
            c.text(x, y + 13, f"step {r + 1}", size=12, color=MUTED, anchor="lm")
            nx = x + 56
            for i, t in enumerate(toks):
                reused = cached and i < len(toks) - 1 and r > 0
                nx = c.token(nx, y, t, fill=GRAY if reused else GREEN)
        note = (
            ["every step runs the model over", "the whole text again"]
            if not cached
            else ["each step runs the model only on the", "newest token; earlier keys and values", "come from the cache"]
        )
        for i, line in enumerate(note):
            c.text(x + 190, 286 + i * 18, line, size=12, color=MUTED)
    nx = 300
    nx = c.token(nx, 350, "", fill=GREEN, w=26)
    c.text(nx + 2, 363, "computed this step", size=12, color=MUTED, anchor="lm")
    nx = 520
    nx = c.token(nx, 350, "", fill=GRAY, w=26)
    c.text(nx + 2, 363, "read from the cache", size=12, color=MUTED, anchor="lm")

    c.box(40, 400, 820, 130, "", [], fill=WHITE)
    c.text(450, 420, "With speculative decoding", size=14, bold=True)
    c.text(60, 450, "Target cache after", size=12, color=MUTED, anchor="lm")
    c.text(60, 466, "checking the guesses", size=12, color=MUTED, anchor="lm")
    nx = 220
    for t, fill in [("The", GRAY), ("cat", GRAY), ("sat", GRAY), ("on", GRAY), ("the", GREEN), ("mat", GREEN), ("and", RED), ("slept", RED)]:
        nx = c.token(nx, 444, t, fill=fill)
    c.arrow([(nx + 6, 457), (nx + 40, 457)])
    c.text(nx + 46, 450, "crop back to", size=12, color=MUTED, anchor="lm")
    c.text(nx + 46, 466, "the kept tokens", size=12, color=MUTED, anchor="lm")
    c.text(450, 505, "Keys and values for rejected guesses (red) are dropped so the next step starts from what was kept.", size=12, color=MUTED)
    c.save("kv_cache.png")


if __name__ == "__main__":
    architecture()
    speculative()
    kv_cache()
    print(f"Wrote diagrams to {OUT}")
