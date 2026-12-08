# ML architectures from scratch (NumPy)

RNNs, CNNs, attention, Transformers and Vision Transformers, built by hand in plain NumPy: forward pass, backward pass and gradient checks. No PyTorch, no GPU, everything runs on a CPU in seconds.

I wrote these while studying how sequence models handle memory (RNN state vs attention's KV cache). Building each piece and checking its gradients numerically was the fastest way to understand it.

<p align="center">
  <img src="docs/spiral-decision-boundary.png" alt="A linear classifier reaches 54% on the 3-class spiral; the hand-written NumPy MLP reaches 99%" width="760">
</p>
<p align="center"><sub>P1: a linear classifier vs the MLP trained with hand-written backprop. Regenerate with <code>python docs/make_figure.py</code>.</sub></p>

## Capstone projects: [`capstone/`](capstone/)

Each project is a small model with a hand-written backward pass.

| Script | What it builds | Result you should see |
|---|---|---|
| [`p1_autograd_and_mlp.py`](capstone/p1_autograd_and_mlp.py) | A scalar autograd engine (micrograd-style), then a NumPy MLP on the 3-class spiral | MLP reaches ~99% training accuracy; a linear classifier stays at ~54% |
| [`p2_char_rnn.py`](capstone/p2_char_rnn.py) | A character-level RNN with BPTT, gradient clipping and Adagrad (trained on this repo's own code) | ~2.4 nats/char vs ~4.5 for uniform guessing |
| [`p3_numpy_cnn.py`](capstone/p3_numpy_cnn.py) | A CNN with im2col convolution, ReLU, max-pool and softmax, with weight and input gradient checks | ~99.8% test accuracy on noisy horizontal / vertical / diagonal bars |
| [`p4_tiny_gpt.py`](capstone/p4_tiny_gpt.py) | A decoder-only Transformer with a hand-written backward pass | 100% exact reversal of 4-digit sequences on unseen examples |
| [`p5_tiny_vit.py`](capstone/p5_tiny_vit.py) | A Vision Transformer that reuses the same blocks | ~99.5% test accuracy on the bars task |

[`np_layers.py`](capstone/np_layers.py) holds the shared layers (each `*_fwd` returns `(output, cache)`, each `*_bwd` takes the gradient and the cache).

```bash
cd capstone
python p1_autograd_and_mlp.py
python p4_tiny_gpt.py
```

## Lab scripts: [`lab/`](lab/)

Short, runnable explorations. Each prints the numbers so you can check your own derivation against them.

| Script | Topic |
|---|---|
| [`01_math_neuron_backprop.py`](lab/01_math_neuron_backprop.py) | Vectors, softmax, one neuron, backprop by hand, a 2-layer MLP learning XOR |
| [`02_rnn_lstm_gru.py`](lab/02_rnn_lstm_gru.py) | RNN forward pass, BPTT by hand, vanishing/exploding gradients, LSTM and GRU cells |
| [`03_seq2seq_rnn_attention.py`](lab/03_seq2seq_rnn_attention.py) | Seq2seq with attention over RNN states (Luong dot/general, Bahdanau additive) |
| [`04_cnn_resnet.py`](lab/04_cnn_resnet.py) | Convolution by loops, output-size formula, pooling, parameter counts, residual gradients |
| [`05_self_attention.py`](lab/05_self_attention.py) | Scaled dot-product attention, causal mask, multi-head attention, sinusoidal and rotary position encodings |
| [`06_transformer_blocks.py`](lab/06_transformer_blocks.py) | LayerNorm, FFN, residuals, Post-LN vs Pre-LN, encoder and decoder blocks, KV-cache memory accounting |
| [`07_vision_transformer.py`](lab/07_vision_transformer.py) | Patchify, patch embedding as a strided conv, class token, ViT-B/16 parameter count |
| [`08_tweak_lab.py`](lab/08_tweak_lab.py) | Change one thing at a time and watch what happens; linear attention as a fixed-size RNN memory |

[`labcore.py`](lab/labcore.py) has the shared helpers (stable softmax, activations, numerical gradients, an ASCII bar chart).

```bash
cd lab
python 05_self_attention.py
```

## Requirements

Python 3.9+ and NumPy (`pip install numpy`).

## License

[MIT](LICENSE).
