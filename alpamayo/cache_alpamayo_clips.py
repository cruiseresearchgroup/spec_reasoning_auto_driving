import torch
from alpamayo_r1.load_physical_aiavdataset import load_physical_aiavdataset
from alpamayo_r1 import helper

clip_id = "030c760c-ae38-49aa-9ad8-f5650a545d26"
output_path = "/g/data/hn98/dd9648/cache/alpamayo_100clips.pt"

t0_values = list(range(1_000_000, 15_000_000, 140_000))[:100]

cached = []
for i, t0 in enumerate(t0_values):
    try:
        data = load_physical_aiavdataset(clip_id, t0_us=t0)
        messages = helper.create_message(data["image_frames"].flatten(0, 1))
        cached.append({"data": data, "messages": messages, "clip_id": clip_id, "t0_us": t0})
        if (i + 1) % 10 == 0:
            print(f"Cached {i+1}/100")
    except Exception as e:
        print(f"Skip t0={t0}: {e}")

torch.save(cached, output_path)
print(f"Saved {len(cached)} samples to {output_path}")
