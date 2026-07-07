def _scale(values, left, top, width, height):
    lo = min(values)
    hi = max(values)
    if abs(hi - lo) < 1e-9:
        hi = lo + 1.0
    return [top + height - (v - lo) * height / (hi - lo) for v in values]


def save_forecast_svg(path, times, actual, ridge, gbdt):
    left, top, width, height = 68, 34, 880, 410
    all_values = actual + ridge + gbdt
    y_actual = _scale(actual, top=top, left=left, width=width, height=height)
    y_ridge = _scale(ridge, top=top, left=left, width=width, height=height)
    y_gbdt = _scale(gbdt, top=top, left=left, width=width, height=height)

    def x_at(i):
        return left + width * i / max(len(times) - 1, 1)

    def line(points, color, stroke_width):
        joined = " ".join(f"{x_at(i):.1f},{y:.1f}" for i, y in enumerate(points))
        return f'<polyline points="{joined}" fill="none" stroke="{color}" stroke-width="{stroke_width}" />'

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1020" height="540" viewBox="0 0 1020 540">',
        '<rect width="1020" height="540" fill="#f8fafc"/>',
        '<text x="68" y="25" font-family="Arial" font-size="18" fill="#111827">Forecast comparison on test period</text>',
        '<line x1="68" y1="444" x2="948" y2="444" stroke="#6b7280"/>',
        '<line x1="68" y1="34" x2="68" y2="444" stroke="#6b7280"/>',
        line(y_actual, "#111827", 2.2),
        line(y_ridge, "#2563eb", 2.0),
        line(y_gbdt, "#dc2626", 2.3),
        '<text x="68" y="493" font-family="Arial" font-size="13" fill="#111827">black: actual    blue: ridge    red: GBDT</text>',
        f'<text x="68" y="515" font-family="Arial" font-size="12" fill="#475569">value range: {min(all_values):.1f} to {max(all_values):.1f}</text>',
        "</svg>",
    ]
    path.write_text("\n".join(svg), encoding="utf-8")


def save_importance_svg(path, importances):
    top_items = importances[:12]
    width, height = 980, 520
    left, top = 230, 44
    bar_width, bar_gap = 690, 30
    max_gain = max([value for _, value in top_items] or [1.0])
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f'<rect width="{width}" height="{height}" fill="#f8fafc"/>',
        '<text x="42" y="26" font-family="Arial" font-size="18" fill="#111827">GBDT feature importance</text>',
    ]
    for i, (name, value) in enumerate(top_items):
        y = top + i * (bar_gap + 6)
        current_width = bar_width * value / max_gain if max_gain > 0 else 0
        svg.extend(
            [
                f'<text x="42" y="{y + 20}" font-family="Arial" font-size="13" fill="#111827">{name}</text>',
                f'<rect x="{left}" y="{y}" width="{current_width:.1f}" height="{bar_gap}" fill="#dc2626" opacity="0.86"/>',
                f'<text x="{left + current_width + 8:.1f}" y="{y + 20}" font-family="Arial" font-size="12" fill="#475569">{value:.1f}</text>',
            ]
        )
    svg.append("</svg>")
    path.write_text("\n".join(svg), encoding="utf-8")
