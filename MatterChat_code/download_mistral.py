"""Download Mistral-7B-Instruct-v0.3 via hf-mirror with retries."""
import os
import time
import requests

requests.packages.urllib3.disable_warnings()

OUT = os.path.join(os.path.dirname(__file__), "model_weight", "Mistral-7B-Instruct-v0.3")
BASE = "https://hf-mirror.com/mistralai/Mistral-7B-Instruct-v0.3/resolve/main/"
FILES = [
    "config.json",
    "generation_config.json",
    "model.safetensors.index.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "tokenizer.model.v3",
    "model-00001-of-00003.safetensors",
    "model-00002-of-00003.safetensors",
    "model-00003-of-00003.safetensors",
]
MAX_RETRIES = 20


def download(name: str) -> None:
    url = BASE + name
    path = os.path.join(OUT, name)
    os.makedirs(OUT, exist_ok=True)

    for attempt in range(1, MAX_RETRIES + 1):
        pos = os.path.getsize(path) if os.path.exists(path) else 0
        headers = {"Range": f"bytes={pos}-"} if pos else {}
        print(f"\n>>> {name} attempt {attempt}/{MAX_RETRIES} (from {pos} bytes)", flush=True)
        try:
            with requests.get(
                url,
                verify=False,
                timeout=(30, 600),
                stream=True,
                headers=headers,
                allow_redirects=True,
            ) as r:
                if r.status_code == 416:
                    print("    already complete", flush=True)
                    return
                r.raise_for_status()
                mode = "ab" if r.status_code == 206 else "wb"
                if r.status_code == 200:
                    pos = 0
                total_hdr = r.headers.get("Content-Length")
                total = int(total_hdr) + pos if total_hdr else None
                written = pos
                with open(path, mode) as f:
                    for chunk in r.iter_content(1024 * 1024):
                        if not chunk:
                            continue
                        f.write(chunk)
                        written += len(chunk)
                        if total:
                            pct = written * 100 / total
                            print(
                                f"\r    {written / 1e9:.2f}/{total / 1e9:.2f} GB ({pct:.1f}%)",
                                end="",
                                flush=True,
                            )
                        else:
                            print(f"\r    {written / 1e9:.2f} GB", end="", flush=True)
                print(f"\n    saved {os.path.getsize(path)} bytes", flush=True)
                return
        except Exception as e:
            print(f"\n    error: {e}", flush=True)
            time.sleep(min(2 * attempt, 30))
    raise RuntimeError(f"Failed to download {name} after {MAX_RETRIES} retries")


def main() -> None:
    for f in FILES:
        download(f)
    print("\nALL DONE", flush=True)
    for f in FILES:
        p = os.path.join(OUT, f)
        print(f"  {f}: {os.path.getsize(p)} bytes")


if __name__ == "__main__":
    main()
