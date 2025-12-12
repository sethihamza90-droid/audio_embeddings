import torch
import numpy as np
import onnxruntime as ort
from preprocess import process
from model import VGGish


WEIGHTS  = "weights/vggish_pytorch.pt"
ONNX     = "weights/vggish.onnx"


def run_pytorch(audio_path):
    model = VGGish()
    model.load_state_dict(torch.load(WEIGHTS, weights_only=True))
    model.eval()

    segments = process(audio_path)
    tensor   = torch.from_numpy(segments)

    with torch.no_grad():
        embeddings = model(tensor).numpy()

    return embeddings


def run_onnx(audio_path):
    sess     = ort.InferenceSession(ONNX)
    segments = process(audio_path)
    embeddings = sess.run(["embedding"], {"log_mel": segments})[0]
    return embeddings


def summarise(embeddings, backend):
    print(f"\n[{backend}]")
    print(f"  Segments   : {embeddings.shape[0]}")
    print(f"  Embedding  : {embeddings.shape[1]}-dim")
    print(f"  Mean norm  : {np.linalg.norm(embeddings, axis=1).mean():.4f}")
    print(f"  Sample     : {embeddings[0, :6].round(4)}")


if __name__ == "__main__":
    import sys

    audio = sys.argv[1] if len(sys.argv) > 1 else "audio/test.wav"
    print(f"Audio file : {audio}")

    pt_emb  = run_pytorch(audio)
    ort_emb = run_onnx(audio)

    summarise(pt_emb,  "PyTorch")
    summarise(ort_emb, "ONNX")

    # cosine similarity between the two backends
    def cosine(a, b):
        a = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-8)
        b = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-8)
        return (a * b).sum(axis=1)

    sims = cosine(pt_emb, ort_emb)
    print(f"\nCosine similarity (PyTorch vs ONNX)")
    for i, s in enumerate(sims):
        print(f"  segment {i+1}: {s:.8f}")
    print(f"\nMean : {sims.mean():.8f}")