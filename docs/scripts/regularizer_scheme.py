"""Draw the regularizer diagram for the user guide.

The docs build runs ``main`` on every build, so the SVG is not checked in. The
colours are the landing page palette, and the layout follows
``observation_model_scheme.py``. The docs build derives the dark variant with
``make_dark_svgs.py``.
"""

import pathlib

ASSETS = pathlib.Path(__file__).resolve().parent.parent / "assets"

# The saturated tones of the landing page diagrams and thumbnails.
ORANGE = "#E07B39"
GREEN = "#4F9E4F"
BLUE = "#4C82C3"
PASTEL = {ORANGE: "#FAE0C8", GREEN: "#DDEFDA", BLUE: "#D8E4F4"}

# Ink for the labels on the pastel fills.
PASTEL_INK = "#1a1a1a"

COLOURS = dict(ink="#1a1a1a", muted="#666666", line="#9a9a9a", card="#f6f6f6")

# Spacing of the dashed groups: title below the group top, first card below the
# title, gap between cards, padding below the last card, gap between groups.
TITLE_DY, CARD_DY, CARD_GAP, PAD, GROUP_GAP = 26, 12, 10, 12, 10
TOP = -12

# Coefficients drawn as bars in the parameter card.
BETA = [0.8, -0.5, 0.3, 0.0, -0.9, 0.6, 0.15, -0.3, 0.45, -0.1]

# Lasso strengths drawn in the box: (alpha, stroke opacity).
ALPHAS = [(1.0, 1.0), (0.6, 0.6), (0.3, 0.3)]

OUTPUTS = [
    ("penalty_fn", "the penalty P(β)"),
    ("penalized_loss", "the objective f(β) + P(β)"),
    ("get_proximal_operator", "prox of P, for proximal solvers"),
    ("allowed_solvers", "solvers that can minimize f + P"),
]


def polyline(xy, cls, opacity=1.0):
    """A polyline through the points ``xy``."""
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in xy)
    return f'<polyline points="{pts}" class="{cls}" stroke-opacity="{opacity}"/>'


def wire(x1, y1, x2, y2):
    """A horizontal S-curve ending in an arrow head."""
    xm = (x1 + x2) / 2
    return (
        f'<path d="M{x1} {y1} C {xm} {y1}, {xm} {y2}, {x2 - 2} {y2}" class="wire" '
        'marker-end="url(#tip)"/>'
    )


def params_card(x, y, h):
    """The parameters, as a bar per coefficient."""
    s = [
        f'<rect x="{x}" y="{y}" width="230" height="{h}" rx="10" class="card"/>',
        f'<text x="{x + 16}" y="{y + 25}" class="lbl ink">parameters '
        '<tspan class="acc" font-weight="bold">β</tspan></text>',
    ]
    bw, x0, ym = 14, x + 20, y + 50
    for i, b in enumerate(BETA):
        bh = abs(b) * 18
        top = ym - bh if b > 0 else ym
        s.append(
            f'<rect x="{x0 + i * (bw + 5)}" y="{top:.1f}" width="{bw}" '
            f'height="{max(bh, 1):.1f}" class="bar"/>'
        )
    s.append(
        f'<text x="{x + 16}" y="{y + h - 8}" class="small muted">any pytree of arrays</text>'
    )
    return s


def loss_card(x, y, h):
    """The loss, as an asymmetric bowl."""
    ts = [i / 59 for i in range(60)]
    vals = [(t - 0.58) ** 2 + 0.15 * (t - 0.58) ** 3 for t in ts]
    vmax = max(vals)
    xy = [(x + 20 + t * 190, y + 62 - v / vmax * 26) for t, v in zip(ts, vals)]
    return [
        f'<rect x="{x}" y="{y}" width="230" height="{h}" rx="10" class="card"/>',
        f'<text x="{x + 16}" y="{y + 25}" class="lbl ink">loss '
        f'<tspan font-weight="bold" fill="{ORANGE}">f(β)</tspan></text>',
        polyline(xy, "lossline"),
        f'<text x="{x + 16}" y="{y + h - 8}" class="small muted">e.g. negative log-likelihood</text>',
    ]


def strength_card(x, y, h):
    """The strength, as text only."""
    return [
        f'<rect x="{x}" y="{y}" width="230" height="{h}" rx="10" class="card"/>',
        f'<text x="{x + 16}" y="{y + 22}" class="lbl ink">strength '
        '<tspan class="acc" font-weight="bold">α</tspan></text>',
        f'<text x="{x + 16}" y="{y + 42}" class="small muted">one value, or one per coefficient</text>',
    ]


def group(x, y, title, cards):
    """A dashed group holding a column of ``(draw, height)`` cards.

    Returns the SVG elements, the right-edge midpoint of each card, and the
    bottom of the group.
    """
    s = [f'<text x="{x + 14}" y="{y + TITLE_DY}" class="grouplbl muted">{title}</text>']
    anchors = []
    cy = y + TITLE_DY + CARD_DY
    for draw, h in cards:
        s += draw(x + 12, cy, h)
        anchors.append((x + 242, cy + h / 2))
        cy += h + CARD_GAP
    bottom = cy - CARD_GAP + PAD
    s.insert(
        0,
        f'<rect x="{x}" y="{y}" width="254" height="{bottom - y}" rx="16" class="group"/>',
    )
    return s, anchors, bottom


def lasso_curves(x0, y0, w, h):
    """The Lasso penalty at a few strengths, with a legend."""
    xc = x0 + w / 2
    vmax = 1.45
    s = [
        f'<line x1="{x0}" y1="{y0 + h}" x2="{x0 + w}" y2="{y0 + h}" class="axis"/>',
        f'<line x1="{xc}" y1="{y0 - 4}" x2="{xc}" y2="{y0 + h}" class="axis"/>',
        f'<text x="{x0 + w}" y="{y0 + h + 18}" class="small pastelmuted" text-anchor="end">β</text>',
        f'<text x="{xc}" y="{y0 + h + 18}" class="small pastelmuted" text-anchor="middle">0</text>',
        f'<text x="{xc - 6}" y="{y0 + 8}" class="small pastelmuted" text-anchor="end">P(β)</text>',
    ]
    bs = [-1 + i / 100 for i in range(201)]
    for alpha, op in ALPHAS:
        xy = [(x0 + (b + 1) / 2 * w, y0 + h - alpha * abs(b) / vmax * h) for b in bs]
        s.append(polyline(xy, "pen", op))
    lx, ly = xc + 10, y0 + 2
    for i, (alpha, op) in enumerate(ALPHAS):
        yy = ly + i * 19
        s.append(
            f'<line x1="{lx}" y1="{yy}" x2="{lx + 18}" y2="{yy}" class="pen" stroke-opacity="{op}"/>'
            f'<text x="{lx + 24}" y="{yy + 4.5}" class="legend pastelmuted">α = {alpha}</text>'
        )
    return s


def build(c):
    """Return the SVG source."""
    left, anchors, bottom = group(8, TOP, "MODEL", [(params_card, 88), (loss_card, 88)])
    hyper, hyper_anchors, bottom = group(
        8, bottom + GROUP_GAP, "HYPERPARAMETER", [(strength_card, 52)]
    )
    anchors += hyper_anchors

    W, H = 960, bottom + 30
    s = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
        'font-family="Helvetica, Arial, sans-serif" role="img" '
        'aria-label="A regularizer takes the parameters, the loss and the strength, and returns '
        "the penalty, the penalized loss, the proximal operator of the penalty, and the solvers "
        'it allows">',
        "<title>What a regularizer does</title>",
        f"""<style>
  .ink {{ fill: {c["ink"]}; }} .muted {{ fill: {c["muted"]}; }} .acc {{ fill: {BLUE}; }}
  .pastelink {{ fill: {PASTEL_INK}; }} .pastelmuted {{ fill: #555555; }}
  .lbl {{ font-size: 17px; }} .small {{ font-size: 14px; }}
  .code {{ font-family: Menlo, Consolas, monospace; }}
  .title {{ font-size: 21px; font-weight: bold; }}
  .card {{ fill: {c["card"]}; stroke: {c["line"]}; stroke-width: 1; }}
  .box {{ fill: {PASTEL[BLUE]}; stroke: {BLUE}; stroke-width: 2.5; }}
  .outcard {{ fill: {PASTEL[GREEN]}; stroke: {GREEN}; stroke-width: 1.5; }}
  .outname {{ fill: {GREEN}; font-weight: bold; }}
  .bar {{ fill: {BLUE}; fill-opacity: .55; }}
  .lossline {{ fill: none; stroke: {ORANGE}; stroke-width: 2.5; stroke-linejoin: round; }}
  .pen {{ fill: none; stroke: {BLUE}; stroke-width: 2.5; stroke-linejoin: round; }}
  .legend {{ font-size: 12.5px; }}
  .axis {{ stroke: {BLUE}; stroke-width: 1.5; stroke-opacity: .45; }}
  .wire {{ fill: none; stroke: {c["line"]}; stroke-width: 2; }}
  .tip {{ fill: {c["line"]}; }}
  .group {{ fill: none; stroke: {c["muted"]}; stroke-width: 1.5; stroke-dasharray: 7 5; }}
  .grouplbl {{ font-size: 15px; font-weight: bold; letter-spacing: 1px; }}
</style>""",
        '<defs><marker id="tip" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
        'markerHeight="7" orient="auto-start-reverse"><path class="tip" d="M0 0 L10 5 L0 10 z"/>'
        "</marker></defs>",
        '<g transform="translate(0,20)">',
    ]

    # What the user brings, and what NeMoS does with it.
    s += left + hyper
    s.append(
        f'<rect x="306" y="{TOP}" width="646" height="{bottom - TOP}" rx="16" class="group"/>'
    )
    s.append(f'<text x="320" y="{TOP + TITLE_DY}" class="grouplbl muted">NeMoS</text>')

    # The instance, and the penalty it defines.
    bx, by, bw, bh = 330, 40, 290, 260
    s.append(
        f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="14" class="box"/>'
    )
    s.append(
        f'<text x="{bx + bw / 2}" y="{by + 34}" class="title pastelink code" '
        'text-anchor="middle">Regularizer</text>'
    )
    s.append(
        f'<text x="{bx + bw / 2}" y="{by + 58}" class="small pastelmuted" text-anchor="middle">'
        'e.g. <tspan class="code">Lasso</tspan></text>'
    )
    s += lasso_curves(bx + 40, by + 95, bw - 80, 110)
    s.append(
        f'<text x="{bx + bw / 2}" y="{by + bh - 14}" class="small pastelmuted" '
        'text-anchor="middle">penalty P(β) = α Σ|βᵢ|</text>'
    )

    # Inputs into the instance.
    for (x, y), yin in zip(anchors, [120, 170, 220]):
        s.append(wire(x, y, bx, yin))

    # What it returns.
    ox, ow, oh = 710, 236, 50
    for i, (name, desc) in enumerate(OUTPUTS):
        oy = 22 + i * 78
        s.append(wire(bx + bw, 170, ox, oy + oh / 2))
        s.append(
            f'<rect x="{ox}" y="{oy}" width="{ow}" height="{oh}" rx="8" class="outcard"/>'
        )
        s.append(
            f'<text x="{ox + 12}" y="{oy + 21}" class="small code outname">{name}</text>'
        )
        s.append(
            f'<text x="{ox + 12}" y="{oy + 40}" class="small pastelmuted">{desc}</text>'
        )

    s.append("</g>")
    s.append("</svg>")
    return "\n".join(s)


def main():
    (ASSETS / "regularizer_scheme.svg").write_text(build(COLOURS))


if __name__ == "__main__":
    main()
