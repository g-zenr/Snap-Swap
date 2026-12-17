import argparse

import cv2
import numpy as np

from faces import FaceEngine, _normalize, load_faces, save_faces


def main():
    ap = argparse.ArgumentParser(description="Enroll faces from images. Images are read only, never copied or saved.")
    ap.add_argument("--name", default=None)
    ap.add_argument("--image", action="append", default=[])
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--delete", default=None)
    args = ap.parse_args()

    if args.list:
        names, _feats = load_faces()
        if not names:
            print("no enrolled faces", flush=True)
        else:
            for name in names:
                print(name, flush=True)
        return 0

    if args.delete:
        names, feats = load_faces()
        if args.delete in names:
            idx = names.index(args.delete)
            names = names[:idx] + names[idx + 1 :]
            if feats.size:
                feats = np.delete(feats, idx, axis=0)
            save_faces(names, feats)
            print(f"deleted {args.delete}", flush=True)
        else:
            print(f"not enrolled: {args.delete}", flush=True)
        return 0

    if not args.name or not args.image:
        ap.error("--name and at least one --image are required (or use --list / --delete)")

    engine = FaceEngine(load_templates=False)
    collected = []
    for path in args.image:
        print(path, flush=True)
        try:
            img = cv2.imread(path)
        except Exception:
            img = None
        face = engine.detect_largest(img) if img is not None else None
        if face is None:
            print("face found: no", flush=True)
            continue
        try:
            feat = engine.embed(img, face)
        except Exception:
            print("face found: no", flush=True)
            continue
        print("face found: yes", flush=True)
        collected.append(feat)

    if not collected:
        print(f"no faces found for {args.name}; not enrolled", flush=True)
        return 1

    mean = _normalize(np.mean(np.stack(collected, axis=0), axis=0))
    names, feats = load_faces()
    if feats.size == 0:
        feats = np.zeros((0, 128), dtype=np.float32)
    if args.name in names:
        idx = names.index(args.name)
        feats[idx] = mean
    else:
        names.append(args.name)
        feats = np.vstack([feats, mean[None, :]]) if len(feats) else mean[None, :].astype(np.float32)
    save_faces(names, feats)
    print(f"enrolled {args.name} from {len(collected)} face(s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
