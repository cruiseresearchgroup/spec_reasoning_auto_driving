#!/usr/bin/env python
import argparse, csv, os, sys
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="e.g. CRUISEResearchGroup/ReasonSpec-VLA")
    ap.add_argument("--folder", default=str(Path(__file__).resolve().parent), help="local checkpoints folder")
    ap.add_argument("--private", action="store_true", help="create the repo as private (recommended while under review)")
    ap.add_argument("--verify", action="store_true", help="only compare the remote repo with the local manifests")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", default=None, help="text file listing the release files to upload (one per line, # comments); "
                    "default: HF_SELECTION.txt next to this script if it exists, else every .pt")
    args = ap.parse_args()
    from huggingface_hub import HfApi, create_repo
    api = HfApi()
    folder = Path(args.folder)
    manifests = sorted(folder.glob("MANIFEST_*.tsv"))
    expected = {}
    for m in manifests:
        with open(m) as f:
            for row in csv.DictReader(f, delimiter="\t"):
                expected[row["release_file"]] = row["md5"]
    sel_path = Path(args.only) if args.only else (folder / "HF_SELECTION.txt")
    if sel_path.exists():
        selected = [l.strip() for l in sel_path.read_text().splitlines() if l.strip() and not l.startswith("#")]
        expected = {k: v for k, v in expected.items() if k in selected}
        missing_sel = [k for k in selected if k not in expected]
        if missing_sel:
            sys.exit(f"selection entries not in the manifests: {missing_sel}")
        print(f"selection {sel_path.name}: {len(selected)} files")
    local = sorted(p for p in folder.rglob("*.pt") if str(p.relative_to(folder)) in expected)
    print(f"{len(local)} local .pt files selected, {len(expected)} manifest rows")
    missing = [k for k in expected if not (folder / k).exists()]
    if missing:
        print("WARNING: manifest rows without a local file:", *missing, sep="\n  ")
    if args.verify:
        info = api.model_info(args.repo, files_metadata=True)
        remote = {s.rfilename: s.size for s in info.siblings}
        ok = 0
        for k in expected:
            lp = folder / k
            if k not in remote:
                print("MISSING remote:", k)
            elif lp.exists() and remote[k] != lp.stat().st_size:
                print("SIZE MISMATCH:", k, remote[k], lp.stat().st_size)
            else:
                ok += 1
        print(f"verified {ok}/{len(expected)} files present with matching size")
        return
    create_repo(args.repo, repo_type="model", private=args.private, exist_ok=True)
    card = folder / "HF_README.md"
    if card.exists():
        api.upload_file(path_or_fileobj=str(card), path_in_repo="README.md", repo_id=args.repo, repo_type="model")
    api.upload_large_folder(repo_id=args.repo, repo_type="model", folder_path=str(folder), num_workers=args.workers,
                            allow_patterns=sorted(expected) + ["MANIFEST_*.tsv", "HF_SELECTION.txt"], ignore_patterns=[".cache/*"])
    print("UPLOAD_DONE", f"https://huggingface.co/{args.repo}")

if __name__ == "__main__":
    main()
