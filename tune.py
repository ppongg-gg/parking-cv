"""
Diagnostic tool for tuning detector.py constants.

Shows each pipeline stage AND every contour candidate colour-coded by which
filter rejected it. Use this when nothing is detected to see where it breaks.

Usage:
    uv run python tune.py image/6.jpg
    uv run python tune.py image/6.jpg --stages   # also show intermediate images
"""
import argparse
import os
import sys

import cv2
import numpy as np
from rich.console import Console
from rich.table import Table

console = Console()

# ── thresholds (mirror detector.py) ──────────────────────────────────────────
MIN_CAR_AREA_RATIO = 0.006
MAX_CAR_AREA_RATIO = 0.025
MIN_ASPECT         = 0.3
MAX_ASPECT         = 2.5
MIN_SOLIDITY       = 0.4

# ── display colours (BGR) ─────────────────────────────────────────────────────
C_PASS   = (  0, 200,   0)
C_ASPECT = (  0, 165, 255)
C_SOLID  = (  0,   0, 220)
C_AREA   = (160, 160, 160)

MAX_DISPLAY    = 1200
MIN_SHOW_RATIO = 0.00005   # hide truly microscopic contours from the table


def _resize(img, max_dim=MAX_DISPLAY):
    h, w = img.shape[:2]
    scale = min(1.0, max_dim / max(h, w))
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)))
    return img


def _pipeline_stages(frame_bgr):
    """Run the full pipeline and return every intermediate image."""
    gray    = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    smooth  = cv2.bilateralFilter(gray, 9, 75, 75)
    edges   = cv2.Canny(smooth, 30, 90)
    kernel  = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    dilated = cv2.dilate(edges, kernel, iterations=1)
    # Use RETR_CCOMP to find dark holes (car interiors) inside white edge rings
    contours, hierarchy = cv2.findContours(dilated, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    holes = []
    if hierarchy is not None:
        for i, c in enumerate(contours):
            if hierarchy[0][i][3] >= 0:   # level-1 = hole inside a white blob
                holes.append(c)
    return gray, smooth, edges, dilated, dilated, holes


def _analyse(frame_bgr):
    h, w     = frame_bgr.shape[:2]
    img_area = h * w
    *_, holes = _pipeline_stages(frame_bgr)
    rows = []

    for c in holes:
        area       = cv2.contourArea(c)
        area_ratio = area / img_area
        if area_ratio < MIN_SHOW_RATIO:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        aspect   = bw / max(bh, 1)
        solidity = area / max(bw * bh, 1)

        if not (MIN_CAR_AREA_RATIO <= area_ratio <= MAX_CAR_AREA_RATIO):
            reason, color = "area", C_AREA
        elif not (MIN_ASPECT <= aspect <= MAX_ASPECT):
            reason, color = "aspect", C_ASPECT
        elif solidity < MIN_SOLIDITY:
            reason, color = "solidity", C_SOLID
        else:
            reason, color = "—", C_PASS

        rows.append(dict(
            x=x, y=y, w=bw, h=bh,
            area_ratio=area_ratio,
            aspect=aspect,
            solidity=solidity,
            detected=(reason == "—"),
            reason=reason,
            color=color,
        ))

    return sorted(rows, key=lambda r: r["area_ratio"], reverse=True)


def _draw_results(frame_bgr, rows):
    out = frame_bgr.copy()
    for r in rows:
        x, y, bw, bh = r["x"], r["y"], r["w"], r["h"]
        cv2.rectangle(out, (x, y), (x + bw, y + bh), r["color"], 2)
        if r["detected"]:
            label = f"ar={r['area_ratio']:.4f} asp={r['aspect']:.1f} sol={r['solidity']:.2f}"
            cv2.putText(out, label, (x, max(y - 4, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, r["color"], 1, cv2.LINE_AA)

    legend = [
        (C_PASS,   "detected (car)"),
        (C_ASPECT, "rejected: aspect"),
        (C_SOLID,  "rejected: solidity"),
        (C_AREA,   "rejected: area"),
    ]
    for i, (col, text) in enumerate(legend):
        y0 = 12 + i * 22
        cv2.rectangle(out, (8, y0 - 10), (24, y0 + 4), col, -1)
        cv2.putText(out, text, (30, y0 + 1),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 240), 1, cv2.LINE_AA)

    return out


def _show_stages(frame_bgr):
    """Open a window for each pipeline stage so the user can see where it fails."""
    gray, smooth, edges, dilated, closed, contours = _pipeline_stages(frame_bgr)

    console.print("\n[bold]Pipeline stages[/bold] (press any key to step through each):")

    stages = [
        ("1 — original",         frame_bgr),
        ("2 — grayscale",        gray),
        ("3 — bilateral filter", smooth),
        ("4 — Canny edges",      edges),
        ("5 — dilated",          dilated),
        ("6 — closed (blobs)",   closed),
    ]

    # Annotate the blob stage with contour count
    blob_annotated = cv2.cvtColor(closed.copy(), cv2.COLOR_GRAY2BGR)
    cv2.drawContours(blob_annotated, contours, -1, (0, 200, 0), 1)
    cv2.putText(blob_annotated, f"{len(contours)} contours found",
                (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 0), 2)
    stages[-1] = ("6 — closed + contours", blob_annotated)

    for title, img in stages:
        display = img if len(img.shape) == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        cv2.imshow(title, _resize(display))
        console.print(f"  [cyan]{title}[/cyan]")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    # Print raw contour stats (no filtering at all)
    h, w     = frame_bgr.shape[:2]
    img_area = h * w
    if contours:
        areas = sorted([cv2.contourArea(c) / img_area for c in contours], reverse=True)
        console.print(f"\n[bold]Raw contours found:[/bold] {len(contours)}")
        console.print(f"  Largest area_ratio:  {areas[0]:.5f}")
        console.print(f"  Smallest area_ratio: {areas[-1]:.5f}")
        console.print(f"  Median area_ratio:   {float(np.median(areas)):.5f}")
        console.print(
            f"\n  Your MIN_CAR_AREA_RATIO = {MIN_CAR_AREA_RATIO} — "
            f"{'[green]OK, some contours are above it[/green]' if any(a >= MIN_CAR_AREA_RATIO for a in areas) else '[red]ALL contours are below it — lower MIN_CAR_AREA_RATIO[/red]'}"
        )
        console.print(
            f"  Your MAX_CAR_AREA_RATIO = {MAX_CAR_AREA_RATIO} — "
            f"{'[green]OK, some contours are below it[/green]' if any(a <= MAX_CAR_AREA_RATIO for a in areas) else '[red]ALL contours exceed it — raise MAX_CAR_AREA_RATIO or reduce morphology iterations[/red]'}"
        )
    else:
        console.print("\n[red bold]No contours at all after morphology.[/red bold]")
        console.print("The Canny edges are likely empty — the image may have very low contrast.")
        console.print("Try lowering the Canny thresholds in detector.py: [bold]Canny(smooth, 15, 45)[/bold]")


def _print_table(rows):
    n_det = sum(1 for r in rows if r["detected"])
    n_rej = len(rows) - n_det

    if not rows:
        console.print("\n[red bold]No contour candidates found above the minimum size threshold.[/red bold]")
        console.print("Run with [bold]--stages[/bold] to see where the pipeline breaks:\n")
        console.print("  uv run python tune.py image/6.jpg --stages\n")
        return

    table = Table(
        title=f"Contour candidates  —  [green]{n_det} detected[/green]  [red]{n_rej} rejected[/red]",
        show_lines=False,
    )
    table.add_column("#",           style="dim",     justify="right")
    table.add_column("area_ratio",  style="cyan",    justify="right")
    table.add_column("aspect",      style="yellow",  justify="right")
    table.add_column("solidity",    style="magenta", justify="right")
    table.add_column("detected",    justify="center")
    table.add_column("rejected by", style="dim")

    for i, r in enumerate(rows, 1):
        table.add_row(
            str(i),
            f"{r['area_ratio']:.5f}",
            f"{r['aspect']:.2f}",
            f"{r['solidity']:.2f}",
            "[green]yes[/green]" if r["detected"] else "[red]no[/red]",
            r["reason"],
        )
    console.print(table)

    console.print("\nCurrent thresholds in [bold]detector.py[/bold]:")
    console.print(f"  area_ratio  [{MIN_CAR_AREA_RATIO}, {MAX_CAR_AREA_RATIO}]")
    console.print(f"  aspect      [{MIN_ASPECT}, {MAX_ASPECT}]")
    console.print(f"  solidity    >= {MIN_SOLIDITY}")


def main():
    parser = argparse.ArgumentParser(
        description="Visualise contour measurements to tune detector.py thresholds"
    )
    parser.add_argument("path", help="Parking lot image to analyse")
    parser.add_argument("--stages", action="store_true",
                        help="Step through each pipeline stage (use when nothing is detected)")
    args = parser.parse_args()

    if not os.path.exists(args.path):
        console.print(f"[red]File not found:[/red] {args.path}")
        sys.exit(1)
    frame = cv2.imread(args.path)
    if frame is None:
        console.print(f"[red]Cannot read image:[/red] {args.path}")
        sys.exit(1)

    h, w = frame.shape[:2]
    console.print(f"\nImage: [bold]{os.path.basename(args.path)}[/bold]  {w}×{h} px  "
                  f"(total {w*h:,} pixels)")

    if args.stages:
        _show_stages(frame)

    rows = _analyse(frame)
    _print_table(rows)

    if rows:
        result = _draw_results(frame, rows)
        cv2.imshow("tune.py  |  green=car  orange=bad aspect  red=bad solidity  grey=bad area",
                   _resize(result))
        console.print("\nPress any key to close.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

        out_path = os.path.splitext(args.path)[0] + "_tune.jpg"
        cv2.imwrite(out_path, result)
        console.print(f"Annotated image saved to [cyan]{out_path}[/cyan]")


if __name__ == "__main__":
    main()
