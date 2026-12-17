import os
from pathlib import Path

HF_REPO = os.environ.get("SPEC_VLA_HF_REPO", "CRUISEResearchGroup/ReasonSpec-VLA")
HF_TARGETS = ("alpamayo_r1", "alpamayo_r15", "alpamayo2_edge", "autovla", "orion")


def resolve_checkpoint(path):
    if path is None:
        return path
    p = Path(os.fspath(path))
    if p.exists():
        return os.fspath(path)
    if p.parent.name not in HF_TARGETS or p.suffix not in (".pt", ".safetensors"):
        return os.fspath(path)
    filename = f"{p.parent.name}/{p.name}"
    try:
        from huggingface_hub import hf_hub_download
        local_dir = p.parent.parent if str(p.parent.parent) else Path(".")
        print(f"[hf_ckpt] {p} not found locally, downloading {filename} from https://huggingface.co/{HF_REPO}", flush=True)
        got = hf_hub_download(repo_id=HF_REPO, filename=filename, local_dir=str(local_dir))
        return os.fspath(got)
    except Exception as e:
        raise FileNotFoundError(
            f"{p} does not exist locally and {filename} could not be downloaded from "
            f"https://huggingface.co/{HF_REPO} ({type(e).__name__}: {e})") from e
