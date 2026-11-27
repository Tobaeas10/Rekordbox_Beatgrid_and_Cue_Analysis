"""T8 (UNTESTED in the sandbox: no network): MERT-v1-95M embeddings per track for the genre classifier. Run on the user's machine.
Setup once:  pip install torch transformers   (CPU torch is fine; model downloads ~380 MB from Hugging Face on first run, licence CC-BY-NC 4.0: personal use)
Run:         python dev/tools/extract_genre_embeddings.py [--limit 20] [--windows 3] [--seconds 15]
Output:      debug/genre_training/genre_embeddings.npz  (ids, X = [mean(layer 6) | mean(layer 12)], 1536 floats per track, windows at 25/50/75 % of the track averaged)
Resumable: re-running skips ids already in the npz (saved every 25 tracks). Prints seconds per track: budget is ~10 s per track on CPU."""

import argparse, json, os, subprocess, sys, time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
GT = "debug/genre_training/"
OUT = GT + "genre_embeddings.npz"
RATE = 24000


def decode(path, start, seconds):
    cmd = ["ffmpeg", "-v", "error", "-ss", "%.2f" % start, "-t", "%.2f" % seconds, "-i", path, "-ac", "1", "-ar", str(RATE), "-f", "f32le", "-"]
    return np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, dtype=np.float32)


def duration(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path], capture_output=True, text=True, check=True).stdout
    return float(out.strip())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--windows", type=int, default=3)
    ap.add_argument("--seconds", type=float, default=15)
    a = ap.parse_args()
    import torch
    from transformers import AutoModel, Wav2Vec2FeatureExtractor

    model = AutoModel.from_pretrained("m-a-p/MERT-v1-95M", trust_remote_code=True).eval()
    processor = Wav2Vec2FeatureExtractor.from_pretrained("m-a-p/MERT-v1-95M", trust_remote_code=True)
    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 2))
    tracks = [t for t in json.load(open(GT + "labels.json")) if not t.get("excluded")]
    done = {}
    if os.path.exists(OUT):
        old = np.load(OUT, allow_pickle=True)
        done = dict(zip(old["ids"].tolist(), old["X"]))
    todo = [t for t in tracks if t["id"] not in done]
    if a.limit:
        todo = todo[: a.limit]
    print("%d done, %d to do" % (len(done), len(todo)))
    started = time.time()

    def save():
        ids = list(done)
        np.savez(OUT, ids=np.array(ids), X=np.array([done[i] for i in ids], dtype=np.float32))

    for n, t in enumerate(todo, 1):
        try:
            length = duration(t["path"])
            vectors = []
            for w in range(a.windows):
                centre = length * (w + 1) / (a.windows + 1)
                audio = decode(t["path"], max(0, centre - a.seconds / 2), a.seconds)
                if len(audio) < RATE * 3:
                    continue
                inputs = processor(audio, sampling_rate=RATE, return_tensors="pt")
                with torch.no_grad():
                    hidden = model(**inputs, output_hidden_states=True).hidden_states
                vectors.append(torch.cat([hidden[6][0].mean(0), hidden[12][0].mean(0)]).numpy())
            if vectors:
                done[t["id"]] = np.mean(vectors, 0)
        except Exception as error:
            print("FAILED %s: %s" % (t["id"], str(error)[:120]))
        if n % 25 == 0:
            save()
            print("%d/%d  %.1f s/track" % (n, len(todo), (time.time() - started) / n))
    save()
    print("finished, %d embeddings, %.1f s/track" % (len(done), (time.time() - started) / max(1, len(todo))))


main()
