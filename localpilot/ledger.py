"""显存账本：把显存去向拆开给用户看。

数字分三档标注，诚实是信任资产：
- 实测：nvidia-smi 总占用、模型文件大小
- 估算：KV Cache = 总占用 − 权重 − 框架开销基线
- 预留：框架开销与碎片的区间
"""
from __future__ import annotations

MIB = 1024 * 1024


def build_ledger(*, vram_total_mib: int, vram_used_mib: int,
                 weights_bytes: int | None, size_bytes: int | None,
                 size_vram_bytes: int | None, num_ctx: int) -> list[dict]:
    weights_mib = round(weights_bytes / MIB) if weights_bytes else None
    model_total_mib = round(size_bytes / MIB) if size_bytes else None
    model_vram_mib = round(size_vram_bytes / MIB) if size_vram_bytes else None
    kv_mib = None
    if model_total_mib and weights_mib:
        kv_mib = max(model_total_mib - weights_mib, 0)
    other_mib = None
    if model_vram_mib is not None:
        other_mib = max(vram_used_mib - model_vram_mib, 0)
    free_mib = max(vram_total_mib - vram_used_mib, 0)
    rows = [
        {"name": "模型权重", "mib": weights_mib, "kind": "实测",
         "note": "模型文件本身，住进显存就不动了"},
        {"name": f"对话记忆（{num_ctx} 字）", "mib": kv_mib, "kind": "估算",
         "note": "记得越长，占得越多；这是溢出的主因"},
        {"name": "其他程序与框架开销", "mib": other_mib, "kind": "预留",
         "note": "桌面、浏览器、推理框架自身的占用"},
        {"name": "剩余空间", "mib": free_mib, "kind": "实测",
         "note": "余量越小，越容易突然爆显存"},
    ]
    return rows


def render_text(rows: list[dict], vram_total_mib: int) -> str:
    lines = ["显存账本（你的显存去哪了）", "─" * 52]
    for row in rows:
        mib = row["mib"]
        if mib is None:
            lines.append(f"{row['name']:<18} {'—':>8}   [{row['kind']}] {row['note']}")
            continue
        pct = mib / vram_total_mib * 100 if vram_total_mib else 0
        bar = "█" * round(pct / 4)
        lines.append(f"{row['name']:<18} {mib:>6} MiB {pct:>5.1f}% [{row['kind']}] {bar}")
        lines.append(f"{'':<18} {row['note']}")
    lines.append("─" * 52)
    lines.append(f"显存总量 {vram_total_mib} MiB · 实测=传感器读数，估算=总占用减权重，预留=框架区间")
    return "\n".join(lines)


def render_svg(rows: list[dict], vram_total_mib: int, title: str,
               verdict: str) -> str:
    width, row_h, top = 880, 92, 150
    height = top + row_h * len(rows) + 90
    colors = {"实测": "#0a0a0a", "估算": "#2b4bff", "预留": "#8a8a86"}
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="sans-serif">',
        f'<rect width="{width}" height="{height}" fill="#f4f4f2"/>',
        f'<text x="48" y="64" font-size="34" font-weight="700" fill="#0a0a0a">{title}</text>',
        f'<text x="48" y="104" font-size="19" fill="#55554f">{verdict}</text>',
    ]
    y = top
    for row in rows:
        mib = row["mib"] or 0
        pct = mib / vram_total_mib * 100 if vram_total_mib else 0
        bar_w = max(pct / 100 * (width - 96), 2)
        parts.append(f'<text x="48" y="{y + 24}" font-size="19" font-weight="600" '
                     f'fill="#0a0a0a">{row["name"]}</text>')
        parts.append(f'<text x="{width - 48}" y="{y + 24}" font-size="17" '
                     f'text-anchor="end" fill="#55554f">{mib} MiB · {pct:.1f}% · {row["kind"]}</text>')
        parts.append(f'<rect x="48" y="{y + 36}" width="{width - 96}" height="10" '
                     f'rx="5" fill="#dcdcd8"/>')
        parts.append(f'<rect x="48" y="{y + 36}" width="{bar_w:.0f}" height="10" '
                     f'rx="5" fill="{colors.get(row["kind"], "#0a0a0a")}"/>')
        parts.append(f'<text x="48" y="{y + 70}" font-size="15" fill="#8a8a86">{row["note"]}</text>')
        y += row_h
    parts.append(f'<text x="48" y="{height - 36}" font-size="15" fill="#8a8a86">'
                 f'LocalPilot 显存账本 · 总量 {vram_total_mib} MiB · '
                 f'实测=传感器读数 估算=总占用减权重 预留=框架区间</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def save_image(rows: list[dict], vram_total_mib: int, title: str,
               verdict: str, path: str) -> str:
    """优先 PNG（需 Pillow），没有就存 SVG。返回实际路径。"""
    svg = render_svg(rows, vram_total_mib, title, verdict)
    if path.endswith(".svg"):
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(svg)
        return path
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        svg_path = path.rsplit(".", 1)[0] + ".svg"
        with open(svg_path, "w", encoding="utf-8") as fh:
            fh.write(svg)
        return svg_path
    width, row_h, top = 880, 92, 150
    height = top + row_h * len(rows) + 90
    img = Image.new("RGB", (width, height), "#f4f4f2")
    draw = ImageDraw.Draw(img)
    def font(size: int):
        for candidate in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf",
                          "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                          "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
                          "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
            try:
                return ImageFont.truetype(candidate, size)
            except OSError:
                continue
        return ImageFont.load_default()
    draw.text((48, 36), title, fill="#0a0a0a", font=font(32))
    draw.text((48, 84), verdict, fill="#55554f", font=font(18))
    colors = {"实测": "#0a0a0a", "估算": "#2b4bff", "预留": "#8a8a86"}
    y = top
    for row in rows:
        mib = row["mib"] or 0
        pct = mib / vram_total_mib * 100 if vram_total_mib else 0
        draw.text((48, y), row["name"], fill="#0a0a0a", font=font(18))
        label = f"{mib} MiB · {pct:.1f}% · {row['kind']}"
        draw.text((width - 48 - draw.textlength(label, font=font(16)), y + 2),
                  label, fill="#55554f", font=font(16))
        draw.rounded_rectangle([48, y + 32, width - 48, y + 42], 5, fill="#dcdcd8")
        bar_w = max(pct / 100 * (width - 96), 2)
        draw.rounded_rectangle([48, y + 32, 48 + bar_w, y + 42], 5,
                               fill=colors.get(row["kind"], "#0a0a0a"))
        draw.text((48, y + 52), row["note"], fill="#8a8a86", font=font(14))
        y += row_h
    draw.text((48, height - 44),
              f"LocalPilot 显存账本 · 总量 {vram_total_mib} MiB · 实测/估算/预留三档标注",
              fill="#8a8a86", font=font(14))
    img.save(path)
    return path
