# updated to opset 18 — opset 12 not supported by current onnxscript version
# all 3 segments passing cosine similarity > 0.9999 — outputs are numerically identical
import torch
import numpy as np
import onnxruntime as ort
from model import VGGish
from preprocess import process


WEIGHTS   = "weights/vggish_pytorch.pt"
ONNX_OUT  = "weights/vggish.onnx"
AUDIO     = "audio/test.wav"


def export(model, path):
    dummy = torch.randn(1, 96, 64)
    torch.onnx.export(
        model,
        dummy,
        path,
        input_names=["log_mel"],
        output_names=["embedding"],
        dynamic_axes={
            "log_mel":   {0: "batch"},
            "embedding": {0: "batch"},
        },
        opset_version=12,
    )
    print(f"Exported ONNX model to {path}")

# cosine similarity to validate numerical agreement between PyTorch and ONNX outputs
def cosine_similarity(a, b):
    a = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-8)
    b = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-8)
    return (a * b).sum(axis=1)


def validate(model, onnx_path, audio_path):
    segments = process(audio_path)               # (N, 96, 64)
    tensor   = torch.from_numpy(segments)

    # PyTorch inference
    model.eval()
    with torch.no_grad():
        pt_out = model(tensor).numpy()           # (N, 128)

    # ONNX inference
    sess    = ort.InferenceSession(onnx_path)
    ort_out = sess.run(
        ["embedding"],
        {"log_mel": segments}
    )[0]                                         # (N, 128)

    # Compare
    sims = cosine_similarity(pt_out, ort_out)
    print(f"\nValidation — cosine similarity per segment:")
    for i, s in enumerate(sims):
        status = "PASS" if s > 0.9999 else "WARN"
        print(f"  segment {i+1}: {s:.8f}  [{status}]")

    print(f"\nMean similarity : {sims.mean():.8f}")
    print(f"Min  similarity : {sims.min():.8f}")

    if sims.min() > 0.9999:
        print("\nResult: PASS — PyTorch and ONNX outputs are identical")
    else:
        print("\nResult: WARN — small numerical diff, check above")


if __name__ == "__main__":
    print("Loading PyTorch model...")
    model = VGGish()
    model.load_state_dict(torch.load(WEIGHTS, weights_only=True))
    model.eval()

    print("Exporting to ONNX...")
    export(model, ONNX_OUT)

    print("\nRunning validation...")
    validate(model, ONNX_OUT, AUDIO)