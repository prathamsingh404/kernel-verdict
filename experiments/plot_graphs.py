"""Create the README graph figure from checked-in measurements, using only stdlib."""

import json
from pathlib import Path
from xml.etree import ElementTree as ET

ROOT = Path("results/audit")
COLORS = {"eager": "#687990", "inductor": "#524bbb", "routed": "#008774"}


def render():
    svg = ET.Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        width="1060",
        height="590",
        viewBox="0 0 1060 590",
        role="img",
    )
    ET.SubElement(
        svg, "title"
    ).text = "Residual RMSNorm and projection on RTX 5050 Laptop"
    ET.SubElement(
        svg, "desc"
    ).text = "Three routed graphs passed the comparison against eager. None passed against Inductor. Short live search fell back to eager."

    def add(tag, **attrs):
        return ET.SubElement(
            svg, tag, {k.replace("_", "-"): str(v) for k, v in attrs.items()}
        )

    def label(x, y, value, size=16, color="#142c42", bold=False, anchor="start"):
        add(
            "text",
            x=x,
            y=y,
            fill=color,
            font_family="DejaVu Sans, Arial, sans-serif",
            font_size=size,
            font_weight=700 if bold else 400,
            text_anchor=anchor,
        ).text = value

    def x_at(v):
        return round(300 + (v - 250) * 3.0, 2)

    add("rect", width=1060, height=590, rx=15, fill="#f6f8fb")
    label(32, 43, "Residual RMSNorm + projection", 27, bold=True)
    label(
        32,
        72,
        "RTX 5050 Laptop   /   FP32   /   2,048 × 2,048 input   /   128 output columns",
        16,
        "#496073",
    )
    for i, (key, title) in enumerate(
        zip(COLORS, ("Eager", "Inductor", "Routed"), strict=True)
    ):
        loc = 40 + i * 152
        add("circle", cx=loc, cy=110, r=6, fill=COLORS[key])
        label(loc + 16, 116, title, 17, COLORS[key], True)
    label(1028, 116, "CUDA event time in µs  ·  lower is faster", 16, anchor="end")
    for i in range(4):
        add("rect", x=20, y=165 + 92 * i, width=1020, height=87, fill="#ffffff", rx=6)
    for v in range(250, 451, 50):
        x = x_at(v)
        add("line", x1=x, y1=164, x2=x, y2=528, stroke="#d9e2eb")
        label(x, 154, str(v), 14, "#496073", anchor="middle")
    label(35, 154, "Search / calls per batch", 14, "#496073")
    label(1022, 154, "Median", 14, "#496073", anchor="end")
    for i, (series, method) in enumerate(
        [("paired", "grid"), ("paired", "llm"), ("long", "grid"), ("long", "llm")]
    ):
        graph = json.loads((ROOT / series / method / "graph/graph.json").read_text())
        y = 210 + i * 92
        title = "Grid" if method == "grid" else "Local LLM"
        label(35, y - 6, f"{title}  /  {graph['batch']}", 18, bold=True)
        route = graph["route"]
        desc = "Eager fallback" if route == "eager" else route.split("-")[2] + " warps"
        label(35, y + 19, desc, 15, "#496073")
        for j, (key, color) in enumerate(COLORS.items()):
            stats = graph["timings"][key]["event_us"]
            mid, dev = stats["median"], stats["mad"]
            lo, hi = x_at(mid - dev), x_at(mid + dev)
            cy = y + 24 * (j - 1)
            add("line", x1=lo, y1=cy, x2=hi, y2=cy, stroke=color, stroke_width=3)
            for x in [lo, hi]:
                add(
                    "line",
                    x1=x,
                    y1=cy - 5,
                    x2=x,
                    y2=cy + 5,
                    stroke=color,
                    stroke_width=2,
                )
            add("circle", cx=x_at(mid), cy=cy, r=6, fill=color)
            label(1022, cy + 5, f"{mid:.2f}", 16, color, True, "end")
    label(
        32,
        556,
        "Dots show medians over 31 rounds. Lines show ±1 median absolute deviation.",
        15,
    )
    label(
        32,
        578,
        "A promotion also requires consistent paired wins on the host clock. See the audit for verdicts.",
        14,
        "#496073",
    )
    ET.indent(svg)
    return ET.tostring(svg, encoding="unicode") + "\n"


if __name__ == "__main__":
    (ROOT / "graph-comparison.svg").write_text(render())
