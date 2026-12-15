import argparse
from pathlib import Path

from ViTexSZ.utils.config import load_yaml


def main():
    parser = argparse.ArgumentParser(description="Render previously prepared EEG windows.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--src_root", type=Path, required=True)
    parser.add_argument("--dst_root", type=Path, required=True)
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    if cfg["dataset"] == "Dual-CS":
        from ViTexSZ.preprocessing.dual_cs.image_render import run
    elif cfg["dataset"] == "CHB-MIT":
        from ViTexSZ.preprocessing.CHB_MIT.image_render import run
    else:
        parser.error("Unknown dataset")
    if not args.src_root.is_dir():
        parser.error("Input root is missing")
    if not any(
        next((args.src_root / folder).glob("*/*.h5"), None)
        for folder in cfg["preprocessing"]["target_dirs"]
    ):
        parser.error("Expected HDF5 windows in class/subject subdirectories")
    run(args.src_root, args.dst_root, cfg["preprocessing"])


if __name__ == "__main__":
    main()
