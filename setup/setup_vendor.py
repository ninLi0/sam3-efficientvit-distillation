"""Clone the pinned upstream repositories into vendor/.

Existing checkouts must match the pinned commits and have clean tracked files.
The project imports them directly through sys.path. Use the upstream GitHub
URLs for these partial clones.

Usage: python setup/setup_vendor.py          # clone missing repositories and check all
       python setup/setup_vendor.py --check  # verify existing checkouts
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPOS = {
    # name: (url, commit, note)
    "efficientvit": ("https://github.com/mit-han-lab/efficientvit.git", "bd2f02695c7c6da942a1a3177bdc89a417286fcf",
                     "EfficientViT-SAM-L0 (student); commit of 2024-05-20"),
    "sam2": ("https://github.com/facebookresearch/sam2", "2b90b9f5ceec907a1c18123530e92e794ad901a4",
             "SAM 2.1 (comparison); commit of 2024-12-15"),
    "sam-hq": ("https://github.com/SysCV/sam-hq", "e696978d60352dc9a26b12631cd91781502c6546",
               "HQ-SAM (reference implementation); commit of 2025-09-11"),
    "sam3": ("https://github.com/facebookresearch/sam3.git", "31cb7e624e4fe95301b1be1d4e809111593d2e45",
             "SAM 3 (teacher); commit of 2026-11-17"),
}


def git(*args, cwd=None):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    (ROOT / "vendor").mkdir(exist_ok=True)
    ok = True
    for name, (url, commit, note) in REPOS.items():
        d = ROOT / "vendor" / name
        if not d.exists():
            if args.check:
                print(f"MISSING  vendor/{name}")
                ok = False
                continue
            if not url.startswith("https://github.com/"):
                raise SystemExit(f"refusing to clone {url}: only GitHub URLs (see the docstring)")
            print(f"cloning  vendor/{name} from {url} ({note})", flush=True)
            subprocess.run(["git", "clone", "--quiet", "--filter=blob:none", url, str(d)], check=True)
            git("checkout", "--quiet", commit, cwd=d)
        head = git("rev-parse", "HEAD", cwd=d)
        dirty = git("status", "--porcelain", "--untracked-files=no", cwd=d)
        state = "ok" if head == commit and not dirty else ("WRONG COMMIT" if head != commit else "LOCAL CHANGES")
        ok &= state == "ok"
        print(f"{state:8s} vendor/{name} at {head[:12]} (expected {commit[:12]})")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
