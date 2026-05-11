"""
Car Counter — Parking Lot — main entry point.

Modes:
  image <path>   Detect and count cars in a static parking lot image
"""
import argparse
import os
import sys
import cv2
from rich.console import Console

from parking_cv.detector import detect_cars
from parking_cv.utils import draw_cars, draw_count_hud

console = Console()


def cmd_image(args):
    if not os.path.exists(args.path):
        console.print(f"[red]File not found:[/red] {args.path}")
        sys.exit(1)
    frame = cv2.imread(args.path)
    if frame is None:
        console.print(f"[red]Could not read image:[/red] {args.path}")
        sys.exit(1)

    boxes = detect_cars(frame)

    annotated = frame.copy()
    draw_cars(annotated, boxes)
    draw_count_hud(annotated, len(boxes))

    console.print(f"\nCars detected: [bold green]{len(boxes)}[/bold green]\n")
    for i, (x, y, w, h) in enumerate(boxes, 1):
        console.print(f"  Car {i:>2}: x={x:4}, y={y:4}, w={w:4}, h={h:4}")

    out_dir = os.path.join(os.path.dirname(args.path), "result")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, os.path.splitext(os.path.basename(args.path))[0] + "_result.jpg")
    cv2.imwrite(out_path, annotated)
    console.print(f"\nResult saved to: [cyan]{out_path}[/cyan]")

    cv2.imshow("Car Counter", annotated)
    console.print("Press any key to close.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(
        description="Car Counter — Computer Vision project",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)
    img_p = sub.add_parser("image", help="Count cars in a static parking lot image")
    img_p.add_argument("path", help="Path to image file")

    args = parser.parse_args()
    {"image": cmd_image}[args.command](args)


if __name__ == "__main__":
    main()
