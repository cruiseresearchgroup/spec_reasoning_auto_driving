import json, random, sys
from pathlib import Path
root = Path(sys.argv[1]); out = root / "data/a2e/clip_lists"; out.mkdir(parents=True, exist_ok=True)
pool = sorted(p.stem for p in (root / "data/target_coc_outputs_alpamayo15").glob("*.pt"))
val = json.load(open(root / "data/splits_v3/val_uuids_v3.json"))
test = json.load(open(root / "data/splits_v3/test_uuids_v3.json"))
off = sorted(p.stem for p in (root / "data/alpamayo_clips_offshelf").glob("*.pt"))
held = set(val) | set(test)
train = [c for c in pool if c not in held]
random.Random(0).shuffle(train)
for name, lst in (("val", val), ("test", test), ("offshelf", off), ("train", train)):
    json.dump(lst, open(out / f"{name}.json", "w"))
ordered = list(val) + list(test) + train
json.dump(ordered, open(out / "ordered_all.json", "w"))
print({"pool": len(pool), "val": len(val), "test": len(test), "offshelf": len(off), "train": len(train), "ordered": len(ordered)})
