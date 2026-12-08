"""Day 5: seq2seq with attention over RNN encoder states (Luong dot / general, Bahdanau additive).

Run:  py 03_seq2seq_rnn_attention.py
"""
import numpy as np
from labcore import softmax, header, bar

Hs = np.array([[1, 0], [0, 1], [1, 1.]])     # encoder states h1, h2, h3 (one per source word)
s = np.array([2, 1.])                        # current decoder state

header("L1-1  Luong dot attention: score_j = s . h_j")
scores = Hs @ s
alpha = softmax(scores)
ctx = alpha @ Hs
print("scores =", scores, "| alpha =", alpha, "| context =", ctx)
bar(alpha, ["h1", "h2", "h3"])

header("L1-2  Luong 'general': score_j = s^T W h_j with W = [[1,0],[0,2]]")
Wg = np.array([[1, 0], [0, 2.]])
sc = np.array([s @ Wg @ h for h in Hs])
print("scores =", sc, "| alpha =", softmax(sc), "| context =", softmax(sc) @ Hs)

header("L2-3  Bahdanau additive: score_j = v^T tanh(W s + U h_j), W=U=I, v=[1,1]")
v = np.array([1, 1.])
sc_add = np.array([v @ np.tanh(s + h) for h in Hs])
a_add = softmax(sc_add)
print("tanh(s+h_j) rows:", [np.round(np.tanh(s + h), 4).tolist() for h in Hs])
print("scores =", sc_add, "| alpha =", a_add, "| context =", a_add @ Hs)
print("-> tanh saturates near 1, so the scores bunch together and attention is almost uniform.")
print("   Scaling v up (e.g. v=[5,5]) sharpens it:", softmax(5 * sc_add))

header("L2-4  shapes for a batch")
B, T, Hd = 4, 7, 16
enc = np.zeros((B, T, Hd)); dec = np.zeros((B, Hd))
sc_b = np.einsum("bth,bh->bt", enc, dec); ctx_b = np.einsum("bt,bth->bh", softmax(sc_b), enc)
print("encoder states", enc.shape, "| decoder state", dec.shape, "| scores", sc_b.shape, "| context", ctx_b.shape)

# --------------------------------------------------------------- a full tiny encoder-decoder forward pass
header("Full forward: RNN encoder -> attention at each decoder step (random weights)")
rng = np.random.default_rng(0)
D, H, T_src, T_tgt = 3, 4, 5, 3
Wxe, Whe = rng.normal(0, .6, (H, D)), rng.normal(0, .6, (H, H))
Wxd, Whd, Wc = rng.normal(0, .6, (H, D)), rng.normal(0, .6, (H, H)), rng.normal(0, .6, (H, 2 * H))
src = rng.normal(0, 1, (T_src, D)); tgt_in = rng.normal(0, 1, (T_tgt, D))
h = np.zeros(H); enc_states = []
for x in src:
    h = np.tanh(Wxe @ x + Whe @ h); enc_states.append(h)
enc_states = np.array(enc_states)
sdec = enc_states[-1]                         # decoder starts from the last encoder state
for t, y in enumerate(tgt_in):
    sdec = np.tanh(Wxd @ y + Whd @ sdec)      # decoder RNN step
    a = softmax(enc_states @ sdec)            # Luong dot attention over ALL encoder states
    c = a @ enc_states
    h_att = np.tanh(Wc @ np.concatenate([c, sdec]))   # Luong's "attentional hidden state"
    print(f"decoder step {t}: attention over source words ->", a)
print("Without attention the decoder sees only enc_states[-1]: one vector must hold the whole sentence.")
