"""Save every Nth frame of one class video into a class folder."""
import argparse
import os

import cv2


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video")
    p.add_argument("output_dir", help="e.g. data/A")
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--max-images", type=int, default=2160)
    args = p.parse_args()
    video = cv2.VideoCapture(args.video)
    if not video.isOpened():
        raise SystemExit(f"Cannot open {args.video}")
    os.makedirs(args.output_dir, exist_ok=True)
    saved = frame_number = 0
    while saved < args.max_images:
        ok, frame = video.read()
        if not ok:
            break
        if frame_number % args.stride == 0:
            cv2.imwrite(os.path.join(args.output_dir, f"image_{saved}.jpg"), frame)
            saved += 1
        frame_number += 1
    video.release()
    print(f"Saved {saved} images to {args.output_dir}")


if __name__ == "__main__":
    main()
