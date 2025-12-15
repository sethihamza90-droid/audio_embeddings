# audio-embeddings

Re-implementation of the VGGish audio embedding model in PyTorch, 
ported from the original TensorFlow checkpoint released by Google.
Includes ONNX export and numerical validation between both backends.

## What it does

- Converts raw audio to log-mel spectrograms (96×64) matching the 
  original VGGish input specification
- Re-implements the VGGish CNN architecture in PyTorch
- Ports all 18 layers of pre-trained weights from the TF checkpoint,
  handling axis transposition between frameworks
- Exports the model to ONNX for cross-platform deployment
- Validates numerical agreement between PyTorch and ONNX outputs
  using cosine similarity — mean score 1.0000 across test segments

## Results
[PyTorch]
Segments   : 3
Embedding  : 128-dim
Mean norm  : 2.9419
[ONNX]
Segments   : 3
Embedding  : 128-dim
Mean norm  : 2.9419
Cosine similarity (PyTorch vs ONNX)
segment 1: 0.99999994
segment 2: 0.99999988
segment 3: 1.00000012
Mean : 1.00000000

## Stack

Python · PyTorch · TensorFlow · ONNX · librosa · soundfile · NumPy

## Project structure
audio-embeddings/
├── preprocess.py     — log-mel spectrogram pipeline
├── model.py          — VGGish architecture in PyTorch
├── load_weights.py   — TF checkpoint to PyTorch weight loader
├── export.py         — ONNX export and cosine similarity validation
└── main.py           — full pipeline end to end

## Reference

- Hershey et al., CNN Architectures for Large-Scale Audio Classification, ICASSP 2017
- Original TF implementation: github.com/tensorflow/models/tree/master/research/audioset