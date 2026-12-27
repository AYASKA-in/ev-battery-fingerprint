"""Sequence models shared by the experiments (inputs: (B,128,C) snippet + (B,E) extra scalars)."""
import torch, torch.nn as nn

class LSTMReg(nn.Module):
    def __init__(s, c, extra, h=64):
        super().__init__(); s.rnn = nn.LSTM(c, h, 2, batch_first=True, dropout=0.1)
        s.head = nn.Sequential(nn.Linear(h + extra, 64), nn.ReLU(), nn.Linear(64, 1))
    def embed(s, x): return s.rnn(x)[0][:, -1]
    def forward(s, x, e): return s.head(torch.cat([s.embed(x), e], 1)).squeeze(1)

class _Inception(nn.Module):
    def __init__(s, cin, nf=32):
        super().__init__(); s.b = nn.Conv1d(cin, nf, 1)
        s.convs = nn.ModuleList([nn.Conv1d(nf, nf, k, padding=k // 2) for k in (9, 19, 39)])
        s.pool = nn.Sequential(nn.MaxPool1d(3, 1, 1), nn.Conv1d(cin, nf, 1)); s.bn = nn.BatchNorm1d(4 * nf)
    def forward(s, x):
        b = s.b(x); return torch.relu(s.bn(torch.cat([c(b) for c in s.convs] + [s.pool(x)], 1)))

class InceptionReg(nn.Module):
    def __init__(s, c, extra):
        super().__init__(); s.blocks = nn.Sequential(_Inception(c), _Inception(128), _Inception(128))
        s.head = nn.Sequential(nn.Linear(128 + extra, 64), nn.ReLU(), nn.Linear(64, 1))
    def embed(s, x): return s.blocks(x.transpose(1, 2)).mean(2)
    def forward(s, x, e): return s.head(torch.cat([s.embed(x), e], 1)).squeeze(1)

class PatchTSTReg(nn.Module):
    def __init__(s, c, extra, plen=16, d=64):
        super().__init__(); s.plen = plen; n = 128 // plen
        s.emb = nn.Linear(plen * c, d); s.pos = nn.Parameter(torch.zeros(1, n, d))
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 128, 0.1, batch_first=True, norm_first=True),
                                      3, enable_nested_tensor=False)
        s.head = nn.Sequential(nn.Linear(d + extra, 64), nn.ReLU(), nn.Linear(64, 1))
    def embed(s, x):
        B, T, C = x.shape; return s.enc(s.emb(x.reshape(B, T // s.plen, s.plen * C)) + s.pos).mean(1)
    def forward(s, x, e): return s.head(torch.cat([s.embed(x), e], 1)).squeeze(1)

MODELS = {"lstm": LSTMReg, "inception": InceptionReg, "patchtst": PatchTSTReg}
