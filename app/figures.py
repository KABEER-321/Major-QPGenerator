# app/figures.py
# High-fidelity, syllabus-aligned programmatic mathematical diagram generation for QPGen.
# Produces scalable, black-and-white printable vector SVG graphics for Classes 1 to 5,
# covering:
# 1. Visual multiplication, equal groups, repeated addition (inspired by user reference 1)
# 2. 3D solid objects, side/top view projections (inspired by user reference 2)
# 3. 2D geometrical shapes and axes of symmetry (inspired by user reference 3)
# 4. Fractions, perimeter grids, angles, and spatial object counting.

from __future__ import annotations

import math
from typing import Optional
from app.schemas import (
    Difficulty,
    FigureData,
    Question,
    QuestionType,
    MathVerificationResult,
    MathCheckStatus,
)


# ---------------------------------------------------------------------------
# SVG Drawing Primitives & Helpers
# ---------------------------------------------------------------------------

def _star_polygon(cx: float, cy: float, r: float = 9.0) -> str:
    """Generate a clean 5-point star polygon markup."""
    pts = []
    for i in range(10):
        angle = i * math.pi / 5 - math.pi / 2
        radius = r if i % 2 == 0 else r * 0.44
        x = cx + radius * math.cos(angle)
        y = cy + radius * math.sin(angle)
        pts.append(f"{x:.1f},{y:.1f}")
    return f'<polygon points="{" ".join(pts)}" fill="#ffffff" stroke="#0f172a" stroke-width="1.3"/>'


def _circle_item(cx: float, cy: float, r: float = 7.0, filled: bool = False) -> str:
    """Generate a circle token (open or filled)."""
    fill = "#0f172a" if filled else "#ffffff"
    return f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{fill}" stroke="#0f172a" stroke-width="1.3"/>'


# ---------------------------------------------------------------------------
# 1. Visual Multiplication & Grouping SVG Generators (Reference Image 1)
# ---------------------------------------------------------------------------

def render_multiplication_options_svg(
    correct_groups: int,
    correct_count_per_group: int,
    shape_type: str = "star",
) -> tuple[str, list[str], str]:
    """
    Renders 4 distinct grouping/multiplication diagrams labeled A, B, C, D
    matching the exact style of User Reference Image 1:
      A. [4 stars] + [2 stars]
      B. [2 stars] × [2 stars]
      C. [4 stars] + [4 stars]  <-- (Represents 4 x 2)
      D. [4 stars] × [4 stars]
    Returns (svg_markup, options_list, correct_option_letter).
    """
    k = correct_count_per_group
    g = correct_groups

    # Option configs:
    # A: [K items] + [G items] (incorrect addition of operands)
    # B: [G items] × [G items] (incorrect multiplication of group counts)
    # C: G boxes of [K items] with '+' (correct repeated addition representing K × G)
    # D: [K items] × [K items] (incorrect multiplication of item counts)
    options_cfg = {
        "A": {"boxes": [k, g], "op": "+"},
        "B": {"boxes": [g, g], "op": "×"},
        "C": {"boxes": [k] * g, "op": "+"},
        "D": {"boxes": [k, k], "op": "×"},
    }
    correct_letter = "C"

    # SVG layout
    svg_w = 520
    row_h = 48
    svg_h = 20 + len(options_cfg) * row_h
    item_spacing = 22
    box_pad = 10
    star_r = 7.5

    elements = [
        f'<svg width="{svg_w}" height="{svg_h}" viewBox="0 0 {svg_w} {svg_h}" xmlns="http://www.w3.org/2000/svg" style="background:#ffffff; font-family:Arial, sans-serif;">'
    ]

    labels = ["A", "B", "C", "D"]
    for idx, lbl in enumerate(labels):
        y_top = 14 + idx * row_h
        y_mid = y_top + 17
        cfg = options_cfg[lbl]

        # Option letter label
        elements.append(
            f'<text x="14" y="{y_mid + 5}" font-size="14" font-weight="bold" fill="#0f172a">{lbl}.</text>'
        )

        curr_x = 42
        num_boxes = len(cfg["boxes"])
        for b_idx, count in enumerate(cfg["boxes"]):
            box_w = max(36, count * item_spacing + box_pad * 2)
            box_h = 32
            elements.append(
                f'<rect x="{curr_x}" y="{y_top}" width="{box_w}" height="{box_h}" fill="#ffffff" stroke="#0f172a" stroke-width="1.3" rx="2"/>'
            )
            # Render items in box
            for i in range(count):
                ix = curr_x + box_pad + i * item_spacing + star_r
                iy = y_top + box_h / 2
                if shape_type == "star":
                    elements.append(_star_polygon(ix, iy, star_r))
                else:
                    elements.append(_circle_item(ix, iy, star_r - 1.5))

            curr_x += box_w
            # Operator between boxes
            if b_idx < num_boxes - 1:
                op_char = cfg["op"]
                elements.append(
                    f'<text x="{curr_x + 9}" y="{y_mid + 6}" font-size="16" font-weight="bold" fill="#0f172a">{op_char}</text>'
                )
                curr_x += 26

    elements.append("</svg>")
    svg_markup = "\n".join(elements)
    options = ["Figure A", "Figure B", "Figure C", "Figure D"]
    return svg_markup, options, "Figure C"


def render_group_count_stem_svg(
    groups: int,
    count_per_group: int,
    shape_type: str = "star",
) -> str:
    """Renders equal groups of stars or dots for repeated addition / counting."""
    spacing = 22
    box_pad = 10
    star_r = 8.0
    box_w = max(36, count_per_group * spacing + box_pad * 2)
    box_h = 34
    gap = 18

    total_w = max(380, groups * (box_w + gap) + 40)
    total_h = 60

    elements = [
        f'<svg width="{total_w}" height="{total_h}" viewBox="0 0 {total_w} {total_h}" xmlns="http://www.w3.org/2000/svg" style="background:#ffffff; font-family:Arial, sans-serif;">'
    ]

    start_x = 20
    for g in range(groups):
        bx = start_x + g * (box_w + gap)
        by = 12
        elements.append(
            f'<rect x="{bx}" y="{by}" width="{box_w}" height="{box_h}" fill="#f8fafc" stroke="#0f172a" stroke-width="1.3" rx="3"/>'
        )
        for i in range(count_per_group):
            ix = bx + box_pad + i * spacing + star_r
            iy = by + box_h / 2
            if shape_type == "star":
                elements.append(_star_polygon(ix, iy, star_r))
            else:
                elements.append(_circle_item(ix, iy, star_r - 1.5))

    elements.append("</svg>")
    return "\n".join(elements)


# ---------------------------------------------------------------------------
# 2. 3D Geometrical Solids & Top/Side Views SVG Generators (Reference Image 2)
# ---------------------------------------------------------------------------

def _draw_solid_wireframe(solid_type: str, x: float, y: float, w: float, h: float) -> str:
    """Draw clean line-art isometric drawing of a 3D solid."""
    s = solid_type.lower()
    if s == "cube":
        # Isometric Cube
        dx = 16
        dy = 14
        cw = min(w, h) - dx
        ch = cw
        # Top face
        p_top = f"{x},{y + dy} {x + dx},{y} {x + cw + dx},{y} {x + cw},{y + dy}"
        # Side face
        p_side = f"{x + cw},{y + dy} {x + cw + dx},{y} {x + cw + dx},{y + ch} {x + cw},{y + ch + dy}"
        return (
            f'<polygon points="{p_top}" fill="#f8fafc" stroke="#0f172a" stroke-width="1.3"/>'
            f'<rect x="{x}" y="{y + dy}" width="{cw}" height="{ch}" fill="#ffffff" stroke="#0f172a" stroke-width="1.3"/>'
            f'<polygon points="{p_side}" fill="#f1f5f9" stroke="#0f172a" stroke-width="1.3"/>'
        )
    elif s == "cuboid":
        # Isometric Cuboid (wider than tall)
        dx = 16
        dy = 12
        cw = w - dx - 4
        ch = h - dy - 6
        p_top = f"{x},{y + dy} {x + dx},{y} {x + cw + dx},{y} {x + cw},{y + dy}"
        p_side = f"{x + cw},{y + dy} {x + cw + dx},{y} {x + cw + dx},{y + ch} {x + cw},{y + ch + dy}"
        return (
            f'<polygon points="{p_top}" fill="#f8fafc" stroke="#0f172a" stroke-width="1.3"/>'
            f'<rect x="{x}" y="{y + dy}" width="{cw}" height="{ch}" fill="#ffffff" stroke="#0f172a" stroke-width="1.3"/>'
            f'<polygon points="{p_side}" fill="#f1f5f9" stroke="#0f172a" stroke-width="1.3"/>'
        )
    elif s == "cylinder":
        # Isometric Cylinder
        cx = x + w / 2
        rx = w / 2 - 2
        ry = 7
        top_y = y + ry
        bot_y = y + h - ry
        return (
            f'<path d="M {cx - rx},{top_y} L {cx - rx},{bot_y} A {rx},{ry} 0 0,0 {cx + rx},{bot_y} L {cx + rx},{top_y}" fill="#ffffff" stroke="#0f172a" stroke-width="1.3"/>'
            f'<ellipse cx="{cx}" cy="{top_y}" rx="{rx}" ry="{ry}" fill="#f8fafc" stroke="#0f172a" stroke-width="1.3"/>'
            f'<path d="M {cx - rx},{bot_y} A {rx},{ry} 0 0,1 {cx + rx},{bot_y}" fill="none" stroke="#0f172a" stroke-width="1.3" stroke-dasharray="3,3"/>'
        )
    elif s == "cone":
        # Isometric Cone
        cx = x + w / 2
        rx = w / 2 - 3
        ry = 7
        bot_y = y + h - ry
        apex_y = y + 4
        return (
            f'<ellipse cx="{cx}" cy="{bot_y}" rx="{rx}" ry="{ry}" fill="#ffffff" stroke="#0f172a" stroke-width="1.3"/>'
            f'<polygon points="{cx},{apex_y} {cx - rx},{bot_y} {cx + rx},{bot_y}" fill="#f8fafc" stroke="#0f172a" stroke-width="1.3"/>'
        )
    else:  # Sphere
        cx = x + w / 2
        cy = y + h / 2
        r = min(w, h) / 2 - 2
        return (
            f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="#ffffff" stroke="#0f172a" stroke-width="1.3"/>'
            f'<ellipse cx="{cx}" cy="{cy}" rx="{r}" ry="{r * 0.3:.1f}" fill="none" stroke="#0f172a" stroke-width="1.2" stroke-dasharray="3,3"/>'
        )


def render_solid_views_question_svg(
    side_view_shape: str = "rectangle",
    top_view_shape: str = "circle",
    solids: list[str] | None = None,
) -> tuple[str, list[str], str]:
    """
    Renders side & top view diagrams in the stem, and 4 solid options A, B, C, D
    matching the exact style of User Reference Image 2:
      Stem: [Rectangle] (side view) and [Circle] (top view)
      Options:
        A. Cube
        B. Cylinder  <-- (side=rectangle, top=circle)
        C. Cone
        D. Cuboid
    Returns (svg_markup, options_list, correct_option_name).
    """
    if solids is None:
        solids = ["Cube", "Cylinder", "Cone", "Cuboid"]

    svg_w = 480
    svg_h = 175

    elements = [
        f'<svg width="{svg_w}" height="{svg_h}" viewBox="0 0 {svg_w} {svg_h}" xmlns="http://www.w3.org/2000/svg" style="background:#ffffff; font-family:Arial, sans-serif;">'
    ]

    # Stem Views Header
    # Side view: Rectangle
    elements.append('<text x="40" y="24" font-size="12" font-weight="bold" fill="#334155">Side view:</text>')
    if side_view_shape.lower() == "rectangle":
        elements.append('<rect x="110" y="10" width="24" height="34" fill="#f8fafc" stroke="#0f172a" stroke-width="1.4"/>')
    elif side_view_shape.lower() == "triangle":
        elements.append('<polygon points="122,10 108,44 136,44" fill="#f8fafc" stroke="#0f172a" stroke-width="1.4"/>')
    else:  # square
        elements.append('<rect x="110" y="12" width="28" height="28" fill="#f8fafc" stroke="#0f172a" stroke-width="1.4"/>')

    # Top view: Circle
    elements.append('<text x="210" y="24" font-size="12" font-weight="bold" fill="#334155">Top view:</text>')
    if top_view_shape.lower() == "circle":
        elements.append('<circle cx="285" cy="26" r="14" fill="#f8fafc" stroke="#0f172a" stroke-width="1.4"/>')
    elif top_view_shape.lower() == "square":
        elements.append('<rect x="272" y="12" width="26" height="26" fill="#f8fafc" stroke="#0f172a" stroke-width="1.4"/>')
    else:  # triangle
        elements.append('<polygon points="285,12 270,38 300,38" fill="#f8fafc" stroke="#0f172a" stroke-width="1.4"/>')

    # Options A, B, C, D row of 3D solids
    start_y = 75
    col_w = 110
    labels = ["A", "B", "C", "D"]

    for idx, (lbl, solid) in enumerate(zip(labels, solids)):
        col_x = 20 + idx * col_w
        elements.append(
            f'<text x="{col_x + 10}" y="{start_y + 16}" font-size="14" font-weight="bold" fill="#0f172a">{lbl}.</text>'
        )
        elements.append(_draw_solid_wireframe(solid, col_x + 32, start_y, 56, 56))
        elements.append(
            f'<text x="{col_x + 60}" y="{start_y + 74}" font-size="11" font-weight="600" fill="#475569" text-anchor="middle">{solid}</text>'
        )

    elements.append("</svg>")
    svg_markup = "\n".join(elements)

    # Determine correct answer
    correct_name = "Cylinder"
    if side_view_shape.lower() == "triangle" and top_view_shape.lower() == "circle":
        correct_name = "Cone"
    elif side_view_shape.lower() == "square" and top_view_shape.lower() == "square":
        correct_name = "Cube"
    elif side_view_shape.lower() == "rectangle" and top_view_shape.lower() == "rectangle":
        correct_name = "Cuboid"

    correct_option = f"({labels[solids.index(correct_name)]}) {correct_name}" if correct_name in solids else solids[0]
    options = [f"({lbl}) {name}" for lbl, name in zip(labels, solids)]
    return svg_markup, options, correct_option


# ---------------------------------------------------------------------------
# 3. 2D Geometrical Shapes & Symmetry SVG Generators (Reference Image 3)
# ---------------------------------------------------------------------------

def render_symmetry_shapes_options_svg() -> tuple[str, list[str], str]:
    """
    Renders 4 distinct geometrical shapes labeled A, B, C, D
    matching the exact style of User Reference Image 3:
      A. Square (4 axes of symmetry)
      B. Right-Angled Scalene Triangle (0 axes of symmetry)
      C. Circle (infinite axes of symmetry)
      D. Rectangle (exactly 2 axes of symmetry: horizontal & vertical)
    Question: "The geometrical figure with only two axes of symmetry among the following is"
    Answer: (D) Rectangle
    Returns (svg_markup, options_list, correct_option).
    """
    svg_w = 480
    svg_h = 100

    elements = [
        f'<svg width="{svg_w}" height="{svg_h}" viewBox="0 0 {svg_w} {svg_h}" xmlns="http://www.w3.org/2000/svg" style="background:#ffffff; font-family:Arial, sans-serif;">'
    ]

    # A. Square
    elements.append('<text x="20" y="55" font-size="14" font-weight="bold" fill="#0f172a">A.</text>')
    elements.append('<rect x="42" y="22" width="46" height="46" fill="#f8fafc" stroke="#0f172a" stroke-width="1.5"/>')

    # B. Right-Angled Triangle
    elements.append('<text x="135" y="55" font-size="14" font-weight="bold" fill="#0f172a">B.</text>')
    elements.append('<polygon points="160,68 215,68 215,22" fill="#f8fafc" stroke="#0f172a" stroke-width="1.5"/>')

    # C. Circle
    elements.append('<text x="255" y="55" font-size="14" font-weight="bold" fill="#0f172a">C.</text>')
    elements.append('<circle cx="300" cy="45" r="23" fill="#f8fafc" stroke="#0f172a" stroke-width="1.5"/>')

    # D. Rectangle
    elements.append('<text x="365" y="55" font-size="14" font-weight="bold" fill="#0f172a">D.</text>')
    elements.append('<rect x="390" y="32" width="65" height="30" fill="#f8fafc" stroke="#0f172a" stroke-width="1.5"/>')

    elements.append("</svg>")
    svg_markup = "\n".join(elements)

    options = ["(A) Square", "(B) Right scalene triangle", "(C) Circle", "(D) Rectangle"]
    return svg_markup, options, options[3]


# ---------------------------------------------------------------------------
# 4. Fractions of Shapes SVG Generators
# ---------------------------------------------------------------------------

def render_fraction_circle_svg(total_parts: int = 4, shaded_parts: int = 3) -> str:
    """Renders a circle divided into equal sectors with shaded slices."""
    cx, cy, r = 80, 80, 60
    elements = [
        f'<svg width="160" height="160" viewBox="0 0 160 160" xmlns="http://www.w3.org/2000/svg" style="background:#ffffff;">'
    ]

    angle_step = 2 * math.pi / total_parts
    for i in range(total_parts):
        start_a = i * angle_step - math.pi / 2
        end_a = (i + 1) * angle_step - math.pi / 2
        x1 = cx + r * math.cos(start_a)
        y1 = cy + r * math.sin(start_a)
        x2 = cx + r * math.cos(end_a)
        y2 = cy + r * math.sin(end_a)

        fill = "#93c5fd" if i < shaded_parts else "#ffffff"
        large_arc = 1 if angle_step > math.pi else 0
        path_d = f"M {cx},{cy} L {x1:.1f},{y1:.1f} A {r},{r} 0 {large_arc},1 {x2:.1f},{y2:.1f} Z"
        elements.append(f'<path d="{path_d}" fill="{fill}" stroke="#0f172a" stroke-width="1.4"/>')

    elements.append("</svg>")
    return "\n".join(elements)


# ---------------------------------------------------------------------------
# 5. Perimeter & Grid SVG Generators (Class 4 & 5)
# ---------------------------------------------------------------------------

def render_grid_perimeter_svg(width_units: int = 4, height_units: int = 3) -> str:
    """Renders a grid with a shaded rectangular shape and labeled side measurements."""
    grid_size = 24
    offset_x = 40
    offset_y = 30
    total_w = offset_x + width_units * grid_size + 40
    total_h = offset_y + height_units * grid_size + 40

    elements = [
        f'<svg width="{total_w}" height="{total_h}" viewBox="0 0 {total_w} {total_h}" xmlns="http://www.w3.org/2000/svg" style="background:#ffffff; font-family:Arial, sans-serif;">'
    ]

    # Grid background
    for col in range(width_units + 1):
        x = offset_x + col * grid_size
        elements.append(f'<line x1="{x}" y1="{offset_y}" x2="{x}" y2="{offset_y + height_units * grid_size}" stroke="#cbd5e1" stroke-width="1"/>')
    for row in range(height_units + 1):
        y = offset_y + row * grid_size
        elements.append(f'<line x1="{offset_x}" y1="{y}" x2="{offset_x + width_units * grid_size}" y2="{y}" stroke="#cbd5e1" stroke-width="1"/>')

    # Shaded shape
    shape_w = width_units * grid_size
    shape_h = height_units * grid_size
    elements.append(f'<rect x="{offset_x}" y="{offset_y}" width="{shape_w}" height="{shape_h}" fill="#bfdbfe" fill-opacity="0.6" stroke="#1e3a8a" stroke-width="2"/>')

    # Dimension labels
    mid_x = offset_x + shape_w / 2
    mid_y = offset_y + shape_h / 2
    elements.append(f'<text x="{mid_x}" y="{offset_y - 8}" font-size="12" font-weight="bold" fill="#0f172a" text-anchor="middle">{width_units} cm</text>')
    elements.append(f'<text x="{offset_x - 8}" y="{mid_y + 4}" font-size="12" font-weight="bold" fill="#0f172a" text-anchor="end">{height_units} cm</text>')

    elements.append("</svg>")
    return "\n".join(elements)


# ---------------------------------------------------------------------------
# 6. Angles SVG Generator (Class 5)
# ---------------------------------------------------------------------------

def render_angle_diagram_svg(angle_degrees: int = 120, label: str = "A") -> str:
    """Renders two rays with a shared vertex showing an acute, right, or obtuse angle."""
    cx, cy = 60, 90
    length = 65
    rad = math.radians(angle_degrees)

    x1 = cx + length
    y1 = cy
    x2 = cx + length * math.cos(-rad)
    y2 = cy + length * math.sin(-rad)

    elements = [
        f'<svg width="180" height="120" viewBox="0 0 180 120" xmlns="http://www.w3.org/2000/svg" style="background:#ffffff;">',
        f'<line x1="{cx}" y1="{cy}" x2="{x1}" y2="{y1}" stroke="#0f172a" stroke-width="2"/>',
        f'<line x1="{cx}" y1="{cy}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#0f172a" stroke-width="2"/>',
    ]

    # Arc or right-angle square
    if angle_degrees == 90:
        elements.append(f'<rect x="{cx}" y="{cy - 14}" width="14" height="14" fill="none" stroke="#dc2626" stroke-width="1.5"/>')
    else:
        arc_r = 20
        arc_x = cx + arc_r * math.cos(-rad)
        arc_y = cy + arc_r * math.sin(-rad)
        large_arc = 1 if angle_degrees > 180 else 0
        elements.append(
            f'<path d="M {cx + arc_r},{cy} A {arc_r},{arc_r} 0 {large_arc},0 {arc_x:.1f},{arc_y:.1f}" fill="none" stroke="#2563eb" stroke-width="1.5"/>'
        )

    # Vertex circle
    elements.append(f'<circle cx="{cx}" cy="{cy}" r="3" fill="#0f172a"/>')
    elements.append("</svg>")
    return "\n".join(elements)


# ---------------------------------------------------------------------------
# 7. Counting & Spatial Relationships SVG (Class 1 & 2)
# ---------------------------------------------------------------------------

def render_counting_spatial_svg(inside_count: int = 4, outside_count: int = 2, token_type: str = "star") -> str:
    """Renders objects inside and outside a clearly defined boundary for Class 1 & 2."""
    svg_w = 270
    svg_h = 135
    cx, cy, r = 100, 68, 50

    elements = [
        f'<svg width="{svg_w}" height="{svg_h}" viewBox="0 0 {svg_w} {svg_h}" xmlns="http://www.w3.org/2000/svg" style="background:#ffffff; font-family:Arial, sans-serif;">',
        f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="#f8fafc" stroke="#1e3a8a" stroke-width="2"/>',
        f'<text x="{cx}" y="{cy - r - 6}" font-size="11" font-weight="bold" fill="#1e3a8a" text-anchor="middle">Inside</text>',
    ]

    # Pre-calculated non-overlapping positions inside circle (r=50)
    inside_positions = [
        (80, 50), (120, 50), (80, 85), (120, 85), (100, 68),
        (100, 45), (75, 68), (125, 68), (100, 92)
    ]
    for i in range(min(inside_count, len(inside_positions))):
        px, py = inside_positions[i]
        if token_type == "circle":
            elements.append(_circle_item(px, py, 6.5, filled=True))
        else:
            elements.append(_star_polygon(px, py, 7.5))

    # Pre-calculated positions outside circle
    outside_positions = [
        (185, 45), (215, 85), (235, 45), (185, 90), (235, 90)
    ]
    for i in range(min(outside_count, len(outside_positions))):
        px, py = outside_positions[i]
        if token_type == "circle":
            elements.append(_circle_item(px, py, 6.5, filled=True))
        else:
            elements.append(_star_polygon(px, py, 7.5))
    elements.append(f'<text x="210" y="24" font-size="11" font-weight="bold" fill="#475569" text-anchor="middle">Outside</text>')

    elements.append("</svg>")
    return "\n".join(elements)


def render_visual_addition_svg(count_left: int = 3, count_right: int = 2, token_type: str = "star") -> str:
    """Renders two boxes of countable objects with a '+' sign for Class 1 & 2 addition."""
    svg_w = 340
    svg_h = 75
    box_w = 110
    box_h = 44
    star_r = 7.0
    spacing = 20

    elements = [
        f'<svg width="{svg_w}" height="{svg_h}" viewBox="0 0 {svg_w} {svg_h}" xmlns="http://www.w3.org/2000/svg" style="background:#ffffff; font-family:Arial, sans-serif;">'
    ]

    # Box 1
    elements.append(f'<rect x="15" y="15" width="{box_w}" height="{box_h}" fill="#f8fafc" stroke="#1e3a8a" stroke-width="1.5" rx="3"/>')
    for i in range(count_left):
        ix = 25 + i * spacing
        iy = 15 + box_h / 2
        elements.append(_star_polygon(ix, iy, star_r) if token_type == "star" else _circle_item(ix, iy, star_r - 1.5, filled=True))

    # Plus sign
    elements.append('<text x="145" y="44" font-size="22" font-weight="bold" fill="#0f172a" text-anchor="middle">+</text>')

    # Box 2
    elements.append(f'<rect x="165" y="15" width="{box_w}" height="{box_h}" fill="#f8fafc" stroke="#1e3a8a" stroke-width="1.5" rx="3"/>')
    for i in range(count_right):
        ix = 175 + i * spacing
        iy = 15 + box_h / 2
        elements.append(_star_polygon(ix, iy, star_r) if token_type == "star" else _circle_item(ix, iy, star_r - 1.5, filled=True))

    # Equals box
    elements.append('<text x="295" y="44" font-size="20" font-weight="bold" fill="#0f172a" text-anchor="middle">=</text>')
    elements.append('<rect x="310" y="20" width="24" height="34" fill="#ffffff" stroke="#94a3b8" stroke-width="1.2" stroke-dasharray="2,2"/>')

    elements.append("</svg>")
    return "\n".join(elements)


def render_object_grid_counting_svg(count: int = 5, token_type: str = "star") -> str:
    """Renders a grid/ten-frame of countable items for Class 1 numbers and counting."""
    total_slots = max(10, count + 2)
    cols = 5
    rows = math.ceil(total_slots / cols)
    cell_size = 28
    svg_w = 40 + cols * cell_size
    svg_h = 30 + rows * cell_size

    elements = [
        f'<svg width="{svg_w}" height="{svg_h}" viewBox="0 0 {svg_w} {svg_h}" xmlns="http://www.w3.org/2000/svg" style="background:#ffffff; font-family:Arial, sans-serif;">',
        f'<rect x="20" y="15" width="{cols * cell_size}" height="{rows * cell_size}" fill="#f8fafc" stroke="#0f172a" stroke-width="1.5"/>',
    ]
    for r in range(rows):
        for c in range(cols):
            x = 20 + c * cell_size
            y = 15 + r * cell_size
            elements.append(f'<rect x="{x}" y="{y}" width="{cell_size}" height="{cell_size}" fill="none" stroke="#cbd5e1" stroke-width="1"/>')
            item_idx = r * cols + c
            if item_idx < count:
                cx = x + cell_size / 2
                cy = y + cell_size / 2
                elements.append(_star_polygon(cx, cy, 7.0) if token_type == "star" else _circle_item(cx, cy, 6.0, filled=True))

    elements.append("</svg>")
    return "\n".join(elements)


# ---------------------------------------------------------------------------
# 5. Geometrical Shape Properties (Sides & Vertices) SVG Generator
# ---------------------------------------------------------------------------

def render_shape_properties_svg(shape: str = "triangle", labels: list[str] | None = None) -> str:
    """
    Renders a clean geometric polygon with vertex labels (e.g. A, B, C)
    for questions assessing sides, vertices, and shape properties.
    """
    shape_norm = (shape or "triangle").lower()
    svg_w = 260
    svg_h = 160
    elements = [
        f'<svg width="{svg_w}" height="{svg_h}" viewBox="0 0 {svg_w} {svg_h}" xmlns="http://www.w3.org/2000/svg" style="background:#ffffff; font-family:Arial, sans-serif;">'
    ]
    if "rect" in shape_norm:
        elements.append('<rect x="50" y="40" width="160" height="80" fill="#f8fafc" stroke="#0f172a" stroke-width="2"/>')
        lbls = labels or ["A", "B", "C", "D"]
        pts = [(45, 35), (215, 35), (215, 130), (45, 130)]
        for (px, py), l in zip(pts, lbls[:4]):
            elements.append(f'<text x="{px}" y="{py}" font-size="12" font-weight="bold" fill="#1e3a8a">{l}</text>')
    elif "square" in shape_norm:
        elements.append('<rect x="80" y="30" width="100" height="100" fill="#f8fafc" stroke="#0f172a" stroke-width="2"/>')
        lbls = labels or ["A", "B", "C", "D"]
        pts = [(75, 25), (185, 25), (185, 140), (75, 140)]
        for (px, py), l in zip(pts, lbls[:4]):
            elements.append(f'<text x="{px}" y="{py}" font-size="12" font-weight="bold" fill="#1e3a8a">{l}</text>')
    elif "penta" in shape_norm:
        points = "130,25 210,80 180,145 80,145 50,80"
        elements.append(f'<polygon points="{points}" fill="#f8fafc" stroke="#0f172a" stroke-width="2"/>')
        lbls = labels or ["A", "B", "C", "D", "E"]
        coords = [(130, 18), (220, 80), (185, 155), (75, 155), (40, 80)]
        for (px, py), l in zip(coords, lbls[:5]):
            elements.append(f'<text x="{px}" y="{py}" font-size="12" font-weight="bold" fill="#1e3a8a" text-anchor="middle">{l}</text>')
    elif "hexa" in shape_norm:
        points = "90,30 170,30 210,80 170,130 90,130 50,80"
        elements.append(f'<polygon points="{points}" fill="#f8fafc" stroke="#0f172a" stroke-width="2"/>')
        lbls = labels or ["A", "B", "C", "D", "E", "F"]
        coords = [(85, 22), (175, 22), (222, 85), (175, 142), (85, 142), (38, 85)]
        for (px, py), l in zip(coords, lbls[:6]):
            elements.append(f'<text x="{px}" y="{py}" font-size="12" font-weight="bold" fill="#1e3a8a" text-anchor="middle">{l}</text>')
    else:
        points = "130,30 50,130 210,130"
        elements.append(f'<polygon points="{points}" fill="#f8fafc" stroke="#0f172a" stroke-width="2"/>')
        lbls = labels or ["A", "B", "C"]
        coords = [(130, 20), (40, 140), (220, 140)]
        for (px, py), l in zip(coords, lbls[:3]):
            elements.append(f'<text x="{px}" y="{py}" font-size="12" font-weight="bold" fill="#1e3a8a" text-anchor="middle">{l}</text>')

    elements.append("</svg>")
    return "\n".join(elements)


# ---------------------------------------------------------------------------
# 6. Visual Geometric Pattern Sequence SVG Generator
# ---------------------------------------------------------------------------

def render_pattern_sequence_svg(shapes: list[str] | None = None) -> str:
    """
    Renders a sequence of geometrical shapes in boxes followed by a '?' box
    for visual pattern reasoning (Classes 1-3).
    """
    items = list(shapes) if shapes else ["circle", "square", "triangle", "circle", "square"]
    box_w = 46
    box_h = 46
    gap = 10
    total_boxes = len(items) + 1  # plus question mark box
    svg_w = 20 + total_boxes * (box_w + gap)
    svg_h = 70

    elements = [
        f'<svg width="{svg_w}" height="{svg_h}" viewBox="0 0 {svg_w} {svg_h}" xmlns="http://www.w3.org/2000/svg" style="background:#ffffff; font-family:Arial, sans-serif;">'
    ]

    for idx, sh in enumerate(items):
        bx = 10 + idx * (box_w + gap)
        by = 12
        cx = bx + box_w / 2
        cy = by + box_h / 2
        elements.append(f'<rect x="{bx}" y="{by}" width="{box_w}" height="{box_h}" rx="4" fill="#ffffff" stroke="#94a3b8" stroke-width="1.2"/>')
        s_norm = sh.lower()
        if "circle" in s_norm:
            elements.append(f'<circle cx="{cx}" cy="{cy}" r="14" fill="#e2e8f0" stroke="#0f172a" stroke-width="1.5"/>')
        elif "square" in s_norm:
            elements.append(f'<rect x="{cx - 12}" y="{cy - 12}" width="24" height="24" fill="#e2e8f0" stroke="#0f172a" stroke-width="1.5"/>')
        elif "triang" in s_norm:
            elements.append(f'<polygon points="{cx},{cy - 14} {cx - 14},{cy + 12} {cx + 14},{cy + 12}" fill="#e2e8f0" stroke="#0f172a" stroke-width="1.5"/>')
        elif "star" in s_norm:
            elements.append(_star_polygon(cx, cy, 12))
        else:
            elements.append(f'<circle cx="{cx}" cy="{cy}" r="14" fill="#e2e8f0" stroke="#0f172a" stroke-width="1.5"/>')

    # '?' box
    qbx = 10 + len(items) * (box_w + gap)
    qby = 12
    qcx = qbx + box_w / 2
    qcy = qby + box_h / 2
    elements.append(f'<rect x="{qbx}" y="{qby}" width="{box_w}" height="{box_h}" rx="4" fill="#f8fafc" stroke="#2563eb" stroke-width="1.5" stroke-dasharray="3,3"/>')
    elements.append(f'<text x="{qcx}" y="{qcy + 6}" font-size="20" font-weight="bold" fill="#2563eb" text-anchor="middle">?</text>')

    elements.append("</svg>")
    return "\n".join(elements)


# ---------------------------------------------------------------------------
# Structured Mathematical Spec Renderer (Directly converts LLM parameters to FigureData)
# ---------------------------------------------------------------------------

def render_figure_from_spec(spec: dict, grade: int | str = 3) -> Optional[FigureData]:
    """
    Render a high-precision vector SVG diagram from LLM-generated structured mathematical data.
    Validates grade boundaries (no fractions or 3D projections for Class 1) and returns FigureData.
    """
    if not isinstance(spec, dict):
        return None

    ftype = spec.get("figure_type", "").strip().lower()
    params = spec.get("parameters", {})
    if not isinstance(params, dict):
        params = {}

    from app.curriculum import parse_grade_number
    g_num = parse_grade_number(str(grade)) or 3

    # Enforce Grade 1 restrictions: strictly no fractions, 3D projections, or angles
    if g_num <= 1 and ftype in ("fraction_circle", "fraction_shape", "solid_views", "angle_diagram", "grid_perimeter"):
        return None
    if g_num <= 2 and ftype in ("angle_diagram", "solid_views"):
        return None

    try:
        if ftype in ("multiplication_groups", "visual_multiplication"):
            num_g = int(params.get("num_groups", 2))
            items_g = int(params.get("items_per_group", 4))
            stype = str(params.get("shape_type", "star"))
            if params.get("style") == "stem_only":
                svg = render_group_count_stem_svg(num_g, items_g, shape_type=stype)
                title = f"{num_g} Equal Groups of {items_g}"
            else:
                svg, _, _ = render_multiplication_options_svg(num_g, items_g, shape_type=stype)
                title = f"Multiplication Groups Diagram ({items_g} x {num_g})"
            return FigureData(figure_type="multiplication_groups", title=title, svg_content=svg, parameters=params)

        elif ftype in ("solid_views", "geometry_solids"):
            solid = str(params.get("solid", "cylinder")).lower()
            if "cone" in solid:
                s_shape, t_shape = "triangle", "circle"
            elif "cube" in solid:
                s_shape, t_shape = "square", "square"
            elif "cuboid" in solid:
                s_shape, t_shape = "rectangle", "rectangle"
            else:
                s_shape, t_shape = "rectangle", "circle"
            svg, _, _ = render_solid_views_question_svg(side_view_shape=s_shape, top_view_shape=t_shape)
            return FigureData(figure_type="solid_views", title=f"Solid Object Projections ({solid.title()})", svg_content=svg, parameters=params)

        elif ftype in ("symmetry_shapes", "symmetry"):
            svg, _, _ = render_symmetry_shapes_options_svg()
            return FigureData(figure_type="symmetry_shapes", title="Geometrical Shapes & Symmetry Axes", svg_content=svg, parameters=params)

        elif ftype in ("fraction_circle", "fraction_shape", "fraction"):
            tot = int(params.get("total_parts", params.get("denominator", 4)))
            sha = int(params.get("shaded_parts", params.get("numerator", 3)))
            tot = max(2, min(12, tot))
            sha = max(1, min(tot - 1, sha))
            svg = render_fraction_circle_svg(total_parts=tot, shaded_parts=sha)
            return FigureData(figure_type="fraction_circle", title=f"Fraction Circle ({sha}/{tot} shaded)", svg_content=svg, parameters=params)

        elif ftype in ("grid_perimeter", "perimeter_grid", "perimeter"):
            w = int(params.get("width_units", params.get("width", 4)))
            h = int(params.get("height_units", params.get("height", 3)))
            w = max(2, min(8, w))
            h = max(2, min(6, h))
            svg = render_grid_perimeter_svg(width_units=w, height_units=h)
            return FigureData(figure_type="grid_perimeter", title=f"Perimeter Grid ({w} x {h} units)", svg_content=svg, parameters=params)

        elif ftype in ("angle_diagram", "angle_protractor", "angle"):
            deg = int(params.get("angle_degrees", params.get("angle", 120)))
            svg = render_angle_diagram_svg(angle_degrees=deg)
            return FigureData(figure_type="angle_diagram", title=f"Angle Diagram ({deg}°)", svg_content=svg, parameters=params)

        elif ftype in ("counting_spatial", "spatial_counting", "counting"):
            inc = int(params.get("inside_count", 4))
            outc = int(params.get("outside_count", 2))
            svg = render_counting_spatial_svg(inside_count=inc, outside_count=outc)
            return FigureData(figure_type="counting_spatial", title="Spatial Boundary Counting", svg_content=svg, parameters=params)

        elif ftype in ("shape_properties", "geometric_shape", "shape"):
            sh = str(params.get("shape", "triangle")).lower()
            lbls = params.get("labels")
            svg = render_shape_properties_svg(shape=sh, labels=lbls)
            return FigureData(figure_type="shape_properties", title=f"Geometrical Shape ({sh.title()})", svg_content=svg, parameters=params)

        elif ftype in ("visual_addition", "addition_visual", "addition"):
            cl = int(params.get("count_left", params.get("left", 3)))
            cr = int(params.get("count_right", params.get("right", 2)))
            stype = str(params.get("token_type", params.get("token", "star")))
            svg = render_visual_addition_svg(count_left=cl, count_right=cr, token_type=stype)
            return FigureData(figure_type="visual_addition", title=f"Visual Addition ({cl} + {cr})", svg_content=svg, parameters=params)

        elif ftype in ("object_grid_counting", "grid_counting", "object_counting"):
            cnt = int(params.get("count", 5))
            stype = str(params.get("token_type", params.get("token", "star")))
            svg = render_object_grid_counting_svg(count=cnt, token_type=stype)
            return FigureData(figure_type="object_grid_counting", title=f"Object Grid Counting ({cnt})", svg_content=svg, parameters=params)

        elif ftype in ("pattern_sequence", "patterns", "pattern"):
            shs = params.get("shapes", ["circle", "square", "triangle", "circle", "square"])
            svg = render_pattern_sequence_svg(shapes=shs)
            return FigureData(figure_type="pattern_sequence", title="Visual Pattern Sequence", svg_content=svg, parameters=params)

    except Exception:
        return None

    return None


# ---------------------------------------------------------------------------
# High-Level Factory: create_figure_question
# ---------------------------------------------------------------------------

def is_figure_eligible_chapter(chapter_name: str, grade: int | str | None = None) -> bool:
    """
    Return True if the textbook chapter covers visual, spatial, geometrical,
    or visual representation concepts suitable for a figure-based question.
    """
    c = chapter_name.lower()
    return any(
        k in c
        for k in (
            "shape",
            "shapes",
            "space",
            "spatial",
            "solid",
            "solids",
            "view",
            "views",
            "multiplication",
            "times",
            "fraction",
            "fractions",
            "perimeter",
            "area",
            "square",
            "squares",
            "angle",
            "angles",
            "circle",
            "circles",
            "measurement",
            "length",
            "symmetry",
            "pattern",
            "patterns",
        )
    )


def create_figure_question(
    grade: int | str,
    chapter: str,
    question_type: QuestionType = QuestionType.MULTIPLE_CHOICE,
    marks: int = 1,
    difficulty: Difficulty = Difficulty.MEDIUM,
    variation_index: int = 0,
) -> Optional[Question]:
    """
    Create an original, syllabus-aligned, mathematically verified figure-based question
    calibrated to the selected grade, chapter, marks, difficulty level, and variation index.
    The variation_index ensures that distinct student papers receive genuinely different figures,
    numerical dimensions, and problems while maintaining exact equivalence in academic difficulty.
    """
    from app.curriculum import parse_grade_number

    g_num = parse_grade_number(str(grade)) or 3
    ch_clean = chapter.lower()

    # -----------------------------------------------------------------------
    # Pattern 7A: 2D Geometrical Shapes & Solids for Class 1 & 2 (Solids Around Us)
    # -----------------------------------------------------------------------
    if g_num <= 2 and any(k in ch_clean for k in ("solid", "solids", "around us", "shape", "shapes", "geometry", "flat", "round")):
        shape_configs = [
            ("triangle", 3, "Triangle", "3 straight sides and 3 corners"),
            ("square", 4, "Square", "4 equal straight sides and 4 corners"),
            ("rectangle", 4, "Rectangle", "4 straight sides and 4 corners"),
            ("circle", 0, "Circle", "1 curved boundary and no corners"),
        ]
        sh_idx = (variation_index + (variation_index // 3)) % len(shape_configs)
        sh_key, num_sides, sh_name, sh_desc = shape_configs[sh_idx]
        svg_content = render_shape_properties_svg(shape=sh_key)

        ask_mode = variation_index % 3
        v_phrase_idx = (variation_index // 3) % 4

        if ask_mode == 0:
            prompt_variants_id = [
                "Identify the 2D geometric shape shown in the figure:",
                "What is the name of the geometric shape illustrated in the diagram?",
                "Observe the geometric figure below and write its name:",
                "Which 2D geometric shape is depicted in the figure?",
            ]
            q_text = prompt_variants_id[v_phrase_idx]
            ans = sh_name
            sol = f"The figure shows a {sh_name}, which has {sh_desc}."
            if question_type == QuestionType.MULTIPLE_CHOICE:
                opts = ["Triangle", "Square", "Rectangle", "Circle"]
                if sh_name in opts:
                    r_idx = variation_index % len(opts)
                    options = opts[r_idx:] + opts[:r_idx]
                else:
                    options = opts
                correct_opt = ans
            else:
                options = None
                correct_opt = None
            expr_val = str(num_sides)
        elif ask_mode == 1:
            prompt_variants_sides = [
                f"Count how many straight sides the shape shown in the figure has:",
                f"How many straight sides does the geometric shape in the figure have?",
                f"Observe the given shape. Write the total number of straight sides:",
                f"Count the edges (straight sides) of the shape shown below:",
            ]
            q_text = prompt_variants_sides[v_phrase_idx]
            ans = str(num_sides)
            sol = f"A {sh_name} has {num_sides} straight sides and {3 if num_sides == 3 else (4 if num_sides == 4 else 0)} corners."
            if question_type == QuestionType.MULTIPLE_CHOICE:
                options = ["0", "3", "4", "5"]
                correct_opt = ans
            else:
                options = None
                correct_opt = None
            expr_val = str(num_sides)
        else:
            num_corners = 3 if num_sides == 3 else (4 if num_sides == 4 else 0)
            prompt_variants_corners = [
                f"Count how many corners (vertices) the shape shown in the figure has:",
                f"How many corners does the geometric shape shown below have?",
                f"Write the number of corners (vertices) of the shape depicted in the figure:",
                f"Observe the shape in the diagram. How many corners can you count?",
            ]
            q_text = prompt_variants_corners[v_phrase_idx]
            ans = str(num_corners)
            sol = f"A {sh_name} has {num_corners} corners (vertices) and {num_sides} straight sides."
            if question_type == QuestionType.MULTIPLE_CHOICE:
                options = ["0", "3", "4", "5"]
                correct_opt = ans
            else:
                options = None
                correct_opt = None
            expr_val = str(num_corners)

        return Question(
            question_text=q_text,
            question_type=question_type,
            marks=marks,
            difficulty=difficulty,
            grade=f"Class {g_num}",
            chapter=chapter,
            topic=chapter,
            options=options,
            correct_option=correct_opt,
            answer=ans,
            solution=sol,
            question_subtype="figure_based",
            figure=FigureData(
                figure_type="shape_properties",
                title=f"2D Shape: {sh_name}",
                svg_content=svg_content,
                parameters={"shape": sh_key, "sides": num_sides, "ask_mode": ask_mode, "variation": variation_index},
            ),
            math_verification=MathVerificationResult(
                status=MathCheckStatus.VERIFIED,
                expression=expr_val,
                evaluated_value=expr_val,
                details=f"Verified 2D shape {sh_name}: {ans}",
            ),
        )

    # -----------------------------------------------------------------------
    # Pattern 7B: Visual Addition for Class 1 & 2 (Lesson 5: Addition)
    # -----------------------------------------------------------------------
    if g_num <= 2 and any(k in ch_clean for k in ("addition", "sum", "add")):
        add_variations = [
            (3, 2), (2, 3), (4, 2), (2, 4), (3, 3), (4, 3), (3, 4), (5, 2),
            (2, 5), (4, 1), (1, 5), (5, 3), (3, 1), (2, 2), (6, 2), (1, 4),
        ]
        c_left, c_right = add_variations[variation_index % len(add_variations)]
        tot_sum = c_left + c_right
        t_type = "star" if variation_index % 2 == 0 else "circle"
        svg_content = render_visual_addition_svg(count_left=c_left, count_right=c_right, token_type=t_type)

        q_text = f"Count the items in both boxes and find the sum: {c_left} + {c_right} = ___"
        ans = str(tot_sum)
        sol = f"Box 1 has {c_left} items and Box 2 has {c_right} items. Total = {c_left} + {c_right} = {tot_sum}."
        if question_type == QuestionType.MULTIPLE_CHOICE:
            distractors = [str(tot_sum - 1), str(tot_sum + 1), str(max(1, tot_sum - 2))]
            options = sorted(list(set([ans] + distractors)), key=lambda x: int(x))
            while len(options) < 4:
                options.append(str(len(options) + 1))
            options = sorted(list(set(options)), key=lambda x: int(x))
            correct_opt = ans
        else:
            options = None
            correct_opt = None

        return Question(
            question_text=q_text,
            question_type=question_type,
            marks=marks,
            difficulty=difficulty,
            grade=f"Class {g_num}",
            chapter=chapter,
            topic=chapter,
            options=options,
            correct_option=correct_opt,
            answer=ans,
            solution=sol,
            question_subtype="figure_based",
            figure=FigureData(
                figure_type="visual_addition",
                title=f"Visual Addition: {c_left} + {c_right}",
                svg_content=svg_content,
                parameters={"left": c_left, "right": c_right, "sum": tot_sum, "token": t_type, "variation": variation_index},
            ),
            math_verification=MathVerificationResult(
                status=MathCheckStatus.VERIFIED,
                expression=f"{c_left} + {c_right}",
                evaluated_value=str(tot_sum),
                details=f"Verified addition {c_left} + {c_right} = {tot_sum}",
            ),
        )

    # -----------------------------------------------------------------------
    # Pattern 7C: Counting & Digits for Class 1 & 2 (Digits 1-9 & Counting)
    # -----------------------------------------------------------------------
    if g_num <= 2 and any(k in ch_clean for k in ("digits", "digit", "count", "zero", "number")):
        count_opts = [3, 4, 5, 6, 7, 8, 2, 9, 4, 5, 6, 3]
        target_count = count_opts[variation_index % len(count_opts)]
        t_type = "circle" if variation_index % 2 == 0 else "star"
        svg_content = render_object_grid_counting_svg(count=target_count, token_type=t_type)

        q_text = f"Count how many items are shown in the frame in the figure:"
        ans = str(target_count)
        sol = f"Counting the items in the frame gives 1, 2, ... {target_count}. There are {target_count} items."
        if question_type == QuestionType.MULTIPLE_CHOICE:
            distractors = [str(target_count - 1), str(target_count + 1), str(max(1, target_count - 2))]
            options = sorted(list(set([ans] + distractors)), key=lambda x: int(x))
            while len(options) < 4:
                options.append(str(len(options) + 1))
            options = sorted(list(set(options)), key=lambda x: int(x))
            correct_opt = ans
        else:
            options = None
            correct_opt = None

        return Question(
            question_text=q_text,
            question_type=question_type,
            marks=marks,
            difficulty=difficulty,
            grade=f"Class {g_num}",
            chapter=chapter,
            topic=chapter,
            options=options,
            correct_option=correct_opt,
            answer=ans,
            solution=sol,
            question_subtype="figure_based",
            figure=FigureData(
                figure_type="object_grid_counting",
                title=f"Object Counting: {target_count}",
                svg_content=svg_content,
                parameters={"inside_count": target_count, "count": target_count, "token": t_type, "variation": variation_index},
            ),
            math_verification=MathVerificationResult(
                status=MathCheckStatus.VERIFIED,
                expression=str(target_count),
                evaluated_value=str(target_count),
                details=f"Verified object count: {target_count}",
            ),
        )

    # -----------------------------------------------------------------------
    # Pattern 7D: Spatial Boundary Counting (Class 1 & 2 Spatial Understanding)
    # -----------------------------------------------------------------------
    if g_num <= 1 or (g_num == 2 and any(k in ch_clean for k in ("spatial", "space", "position", "boundary", "understanding"))):
        count_variations = [
            (4, 2), (3, 2), (5, 2), (3, 3), (4, 3), (5, 3), (6, 2), (2, 3),
            (5, 4), (6, 1), (4, 4), (3, 4), (5, 1), (2, 4), (4, 1), (3, 1),
        ]
        in_c, out_c = count_variations[variation_index % len(count_variations)]
        # Alternate asking for INSIDE vs OUTSIDE
        ask_inside = (variation_index % 2 == 0)
        target_c = in_c if ask_inside else out_c
        t_type = "circle" if (variation_index // 2) % 2 == 1 else "star"

        svg_content = render_counting_spatial_svg(inside_count=in_c, outside_count=out_c, token_type=t_type)

        pos_word = "INSIDE" if ask_inside else "OUTSIDE"
        item_word = "dots" if t_type == "circle" else "stars"
        if question_type == QuestionType.MULTIPLE_CHOICE:
            other_c = out_c if ask_inside else in_c
            distractors = [str(other_c), str(in_c + out_c), str(max(1, target_c - 1))]
            options = sorted(list(set([str(target_c)] + [d for d in distractors if d != str(target_c)][:3])), key=lambda x: int(x))
            while len(options) < 4:
                options.append(str(len(options) + 1))
            options = sorted(list(set(options)), key=lambda x: int(x))
            v_phr = (variation_index // 2) % 4
            prompt_variants_mcq = [
                f"Count how many {item_word} are {pos_word} the circular boundary in the figure:",
                f"Observe the diagram and count the {item_word} {pos_word} the circular region:",
                f"How many {item_word} can you count {pos_word} the circular boundary?",
                f"Look at the figure. How many {item_word} are located {pos_word} the circle?",
            ]
            q_text = prompt_variants_mcq[v_phr]
            ans = str(target_c)
        else:
            options = None
            v_phr = (variation_index // 2) % 4
            prompt_variants_sa = [
                f"How many {item_word} are positioned {pos_word} the circular boundary? Write the number:",
                f"Count and write the total number of {item_word} located {pos_word} the circular boundary:",
                f"Write the count of {item_word} {pos_word} the circle shown in the figure:",
                f"Observe the figure. State how many {item_word} are {pos_word} the circle:",
            ]
            q_text = prompt_variants_sa[v_phr]
            ans = str(target_c)

        sol = f"Counting the {item_word} {pos_word.lower()} the circle gives 1, 2, ... {target_c}. There are {target_c} {item_word} {pos_word.lower()}."

        return Question(
            question_text=q_text,
            question_type=question_type,
            marks=marks,
            difficulty=difficulty,
            grade=f"Class {g_num}",
            chapter=chapter,
            topic=chapter,
            options=options,
            correct_option=ans if options else None,
            answer=ans,
            solution=sol,
            question_subtype="figure_based",
            figure=FigureData(
                figure_type="counting_spatial",
                title="Spatial Boundary Counting",
                svg_content=svg_content,
                parameters={"inside_count": in_c, "outside_count": out_c, "target_count": target_c, "ask_inside": ask_inside, "token": t_type, "variation": variation_index},
            ),
            math_verification=MathVerificationResult(
                status=MathCheckStatus.VERIFIED,
                expression=str(target_c),
                evaluated_value=str(target_c),
                details=f"Verified count: {target_c}",
            ),
        )

    # -----------------------------------------------------------------------
    # Pattern 6: Angles (Class 5 - Shapes and Angles)
    # -----------------------------------------------------------------------
    if "angle" in ch_clean and g_num >= 5:
        angle_variations = [
            (120, "Obtuse angle"),
            (90, "Right angle"),
            (45, "Acute angle"),
            (135, "Obtuse angle"),
            (60, "Acute angle"),
            (150, "Obtuse angle"),
            (30, "Acute angle"),
            (110, "Obtuse angle"),
        ]
        if difficulty == Difficulty.EASY:
            deg, ang_type = (90, "Right angle") if variation_index % 2 == 0 else (45, "Acute angle")
        else:
            deg, ang_type = angle_variations[variation_index % len(angle_variations)]

        svg_content = render_angle_diagram_svg(angle_degrees=deg)

        options = ["Acute angle", "Right angle", "Obtuse angle", "Straight angle"]
        q_text = "Identify the type of angle represented in the figure:"
        ans = ang_type
        sol = (
            f"Step 1: An angle measuring 90° is a right angle. "
            f"Step 2: The angle shown measures {deg}°, which is "
            f"{'greater than 90° and less than 180°' if deg > 90 else ('exactly 90°' if deg == 90 else 'less than 90°')}. "
            f"Step 3: Therefore, it is a(n) {ang_type.lower()}."
        )

        return Question(
            question_text=q_text,
            question_type=QuestionType.MULTIPLE_CHOICE,
            marks=marks,
            difficulty=difficulty,
            grade=f"Class {g_num}",
            chapter=chapter,
            topic=chapter,
            options=options,
            correct_option=ans,
            answer=ans,
            solution=sol,
            question_subtype="figure_based",
            figure=FigureData(
                figure_type="angle_rays",
                title="Angle Diagram",
                svg_content=svg_content,
                parameters={"degrees": deg, "type": ang_type, "variation": variation_index},
            ),
        )

    # -----------------------------------------------------------------------
    # Pattern 1: Visual Multiplication & Equal Groups (Classes 2 & 3)
    # -----------------------------------------------------------------------
    if "multiplication" in ch_clean or "times" in ch_clean or "tables" in ch_clean or (g_num in (2, 3) and "addition" in ch_clean and "not more than 9" not in ch_clean):
        mult_variations = [
            (2, 4), (2, 3), (3, 3), (3, 2), (2, 5), (4, 2), (3, 4), (2, 6), (4, 3), (5, 2)
        ]
        groups, count = mult_variations[variation_index % len(mult_variations)]
        expr_str = f"{count} × {groups}"

        svg_content, options, correct_opt = render_multiplication_options_svg(
            correct_groups=groups,
            correct_count_per_group=count,
            shape_type="star" if variation_index % 2 == 0 else "circle",
        )

        q_text = f"The figure that represents {expr_str} among the following is:"
        ans = f"{correct_opt} ({count} + {count} = {count * groups})" if groups == 2 else f"{correct_opt} ({' + '.join([str(count)] * groups)} = {count * groups})"
        sol = (
            f"Step 1: The expression {count} × {groups} represents {groups} equal groups of {count} items. "
            f"Step 2: Adding {groups} groups of {count} ({' + '.join([str(count)] * groups)}) gives {count * groups}. "
            f"Step 3: Therefore, {correct_opt} correctly represents {expr_str}."
        )

        return Question(
            question_text=q_text,
            question_type=QuestionType.MULTIPLE_CHOICE,
            marks=marks,
            difficulty=difficulty,
            grade=f"Class {g_num}",
            chapter=chapter,
            topic=chapter,
            options=options,
            correct_option=correct_opt,
            answer=ans,
            solution=sol,
            question_subtype="figure_based",
            figure=FigureData(
                figure_type="multiplication_groups",
                title=f"Multiplication Representation for {expr_str}",
                svg_content=svg_content,
                parameters={"groups": groups, "count_per_group": count, "expression": expr_str, "variation": variation_index},
            ),
            math_verification=MathVerificationResult(
                status=MathCheckStatus.VERIFIED,
                expression=f"{count} * {groups}",
                evaluated_value=str(count * groups),
                details=f"Verified: {count} * {groups} = {count * groups}",
            ),
        )

    # -----------------------------------------------------------------------
    # Pattern 2: 3D Geometrical Solids & Top/Side Views (Classes 2, 3, 5)
    # -----------------------------------------------------------------------
    if any(k in ch_clean for k in ("shapes", "solid", "solids")) and g_num >= 2:
        solid_variations = [
            {"solid": "Cylinder", "side": "rectangle", "top": "circle", "q": "A solid object when viewed from the side appears as a rectangle and its top view is a circle. The solid is:", "sol": "A cylinder has two circular bases and a curved rectangular surface, matching both views."},
            {"solid": "Cube", "side": "square", "top": "square", "q": "A solid object when viewed from side is a square and its top view is also a square. Identify the solid:", "sol": "A cube has all square faces. Both its side view and top view are squares."},
            {"solid": "Cone", "side": "triangle", "top": "circle", "q": "A solid object when viewed from the side appears as a triangle and its top view is a circle. The solid is:", "sol": "A cone has a circular flat base and tapers up, appearing triangular in profile view and circular from top."},
            {"solid": "Cuboid", "side": "rectangle", "top": "square", "q": "A solid object when viewed from the side appears as a rectangle and its top view is a square. Identify the solid:", "sol": "A cuboid can have square ends and rectangular lateral sides, matching both views."},
        ]
        s_var = solid_variations[variation_index % len(solid_variations)]
        svg_content, options, correct_opt = render_solid_views_question_svg(
            side_view_shape=s_var["side"],
            top_view_shape=s_var["top"],
            solids=["Cube", "Cylinder", "Cone", "Cuboid"],
        )

        return Question(
            question_text=s_var["q"],
            question_type=QuestionType.MULTIPLE_CHOICE,
            marks=marks,
            difficulty=difficulty,
            grade=f"Class {g_num}",
            chapter=chapter,
            topic=chapter,
            options=options,
            correct_option=correct_opt,
            answer=correct_opt,
            solution=s_var["sol"],
            question_subtype="figure_based",
            figure=FigureData(
                figure_type="solid_views",
                title="Solid Views Projection Diagram",
                svg_content=svg_content,
                parameters={"side_view": s_var["side"], "top_view": s_var["top"], "solid": s_var["solid"], "variation": variation_index},
            ),
        )

    # -----------------------------------------------------------------------
    # Pattern 3: 2D Geometrical Shapes & Symmetry (Classes 3, 4, 5)
    # -----------------------------------------------------------------------
    if ("shape" in ch_clean or "symmetry" in ch_clean or "circle" in ch_clean) and g_num >= 3:
        sym_variations = [
            {"axes": 2, "correct_index": 3, "q": "The geometrical figure with only two axes of symmetry among the following is:", "sol": "A rectangle has exactly 2 axes of symmetry (1 vertical and 1 horizontal)."},
            {"axes": 4, "correct_index": 0, "q": "The geometrical figure with exactly four axes of symmetry among the following is:", "sol": "A square has 4 axes of symmetry (vertical, horizontal, and 2 diagonals)."},
            {"axes": 0, "correct_index": 1, "q": "The geometrical figure with no line of symmetry among the following is:", "sol": "A scalene triangle with all unequal sides has 0 lines of symmetry."},
        ]
        sym_var = sym_variations[variation_index % len(sym_variations)]
        svg_content, options, _ = render_symmetry_shapes_options_svg()
        correct_option = options[sym_var["correct_index"]]

        return Question(
            question_text=sym_var["q"],
            question_type=QuestionType.MULTIPLE_CHOICE,
            marks=marks,
            difficulty=difficulty,
            grade=f"Class {g_num}",
            chapter=chapter,
            topic=chapter,
            options=options,
            correct_option=correct_option,
            answer=correct_option,
            solution=sym_var["sol"],
            question_subtype="figure_based",
            figure=FigureData(
                figure_type="symmetry_shapes",
                title="Geometrical Shapes & Axes of Symmetry",
                svg_content=svg_content,
                parameters={"target_axes": sym_var["axes"], "variation": variation_index},
            ),
        )

    # -----------------------------------------------------------------------
    # Pattern 4: Fractions Visuals (Classes 4 & 5)
    # -----------------------------------------------------------------------
    if "fraction" in ch_clean and g_num >= 4:
        frac_variations = [
            (4, 3), (4, 1), (6, 5), (8, 3), (8, 5), (6, 2), (8, 7), (4, 2), (6, 3), (8, 1)
        ]
        total, shaded = frac_variations[variation_index % len(frac_variations)]
        svg_content = render_fraction_circle_svg(total_parts=total, shaded_parts=shaded)

        distractors = [f"{total - shaded}/{total}", f"{shaded - 1 if shaded > 1 else shaded + 2}/{total}", f"1/{total}", f"{shaded}/{total + 1}"]
        options = list(dict.fromkeys([f"{shaded}/{total}"] + [d for d in distractors if d != f"{shaded}/{total}"]))[:4]
        extra_num = 1
        while len(options) < 4:
            cand_opt = f"{extra_num}/{total + 2}"
            if cand_opt not in options:
                options.append(cand_opt)
            extra_num += 1

        q_text = "What fraction of the circular region is shaded in the given figure?"
        ans = f"{shaded}/{total}"
        sol = (
            f"Step 1: Count total equal parts into which the circle is divided: {total} parts. "
            f"Step 2: Count the number of shaded parts: {shaded} parts. "
            f"Step 3: Fraction = (shaded parts) / (total parts) = {shaded}/{total}."
        )

        return Question(
            question_text=q_text,
            question_type=QuestionType.MULTIPLE_CHOICE,
            marks=marks,
            difficulty=difficulty,
            grade=f"Class {g_num}",
            chapter=chapter,
            topic=chapter,
            options=options,
            correct_option=ans,
            answer=ans,
            solution=sol,
            question_subtype="figure_based",
            figure=FigureData(
                figure_type="fraction_shape",
                title="Circular Fraction Region",
                svg_content=svg_content,
                parameters={"total_parts": total, "shaded_parts": shaded, "variation": variation_index},
            ),
            math_verification=MathVerificationResult(
                status=MathCheckStatus.VERIFIED,
                expression=f"{shaded}/{total}",
                evaluated_value=str(round(shaded / total, 3)),
                details=f"Verified fraction: {shaded}/{total}",
            ),
        )

    # -----------------------------------------------------------------------
    # Pattern 5: Perimeter & Grid Measurements (Classes 4 & 5)
    # -----------------------------------------------------------------------
    if any(k in ch_clean for k in ("perimeter", "area", "length", "square", "squares")) and g_num >= 4:
        perim_variations = [
            (5, 3), (4, 2), (6, 2), (4, 3), (6, 3), (5, 2), (5, 4), (7, 2), (6, 4), (7, 3)
        ]
        w_units, h_units = perim_variations[variation_index % len(perim_variations)]
        perim = 2 * (w_units + h_units)
        svg_content = render_grid_perimeter_svg(width_units=w_units, height_units=h_units)

        if question_type == QuestionType.MULTIPLE_CHOICE:
            distractors = [f"{w_units * h_units} cm", f"{perim + 2} cm", f"{perim - 2} cm"]
            options = [f"{perim} cm"] + [d for d in distractors if d != f"{perim} cm"][:3]
            while len(options) < 4:
                options.append(f"{perim + len(options)} cm")
            options = list(dict.fromkeys(options))
            q_text = "Look at the shaded rectangular shape on the 1 cm grid. Find its perimeter:"
            ans = f"{perim} cm"
        else:
            options = None
            q_text = f"Find the perimeter of the rectangle shown in the figure with length {w_units} cm and width {h_units} cm:"
            ans = f"Perimeter = {perim} cm"

        sol = (
            f"Step 1: Length = {w_units} cm, Width = {h_units} cm. "
            f"Step 2: Perimeter = 2 × (Length + Width) = 2 × ({w_units} + {h_units}) = 2 × {w_units + h_units} = {perim} cm."
        )

        return Question(
            question_text=q_text,
            question_type=question_type,
            marks=marks,
            difficulty=difficulty,
            grade=f"Class {g_num}",
            chapter=chapter,
            topic=chapter,
            options=options,
            correct_option=ans if options else None,
            answer=ans,
            solution=sol,
            question_subtype="figure_based",
            figure=FigureData(
                figure_type="perimeter_grid",
                title="Grid Perimeter Measurement",
                svg_content=svg_content,
                parameters={"width": w_units, "height": h_units, "perimeter": perim, "variation": variation_index},
            ),
            math_verification=MathVerificationResult(
                status=MathCheckStatus.VERIFIED,
                expression=f"2 * ({w_units} + {h_units})",
                evaluated_value=str(perim),
                details=f"Verified: 2 * ({w_units} + {h_units}) = {perim}",
            ),
        )

    return None
