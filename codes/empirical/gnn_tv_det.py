"""
gnn_tv_det.py — DETERMINISTIC time-varying GCN encoder for the REAL-DATA (COVID) model.

This ports codes/real_simulation/baysian_gcn_TV.py::DenseTemporalBayesGCN3_Min onto the
clean-build recipe already finalised for Fig 5a (see fig5a_clean_build/gnn_det.py), so the
real-data model is described by the SAME Methods as the synthetic figures:

  manuscript / old TV model            ->  this deterministic clean-build port
  ---------------------------------------  -------------------------------------------
  LayerNorm(h3)  (within-graph)        ->  BatchNorm1d(h3) across a batch of pooled graphs
                                            (preserves cross-outbreak magnitude = the r-signal)
  raw node counts                      ->  log1p(counts)   (applied in the trainer / dataio)
  VI/blitz BayesianLinear(8->1) head   ->  plain Linear(8->1), MSE-trained; the Bayesian last
                                            layer is added POST-HOC (Laplace/BLR on the frozen
                                            8-d features), exactly like Fig 5a.

The dense encoder itself (3 GCN layers over the time-varying mobility A_t, mean over time,
mean over nodes -> a single h3-vector per outbreak) is UNCHANGED from the manuscript.

BatchNorm subtlety.  The old TV model runs one graph at a time because A_t is dense and
time-varying (T,N,N), so it cannot use PyG batching.  But within a window the mobility A_t is
SHARED across every training outbreak, so we encode each outbreak to its pooled h3-vector and
then apply BatchNorm across a mini-batch of those vectors — the same batch statistics the
static Fig-5a model gets from global_mean_pool over a batch.  `encode_one` does the expensive
per-graph dense pass; `features` / `forward` batch the pooled vectors through the head.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def gcn_norm(A: torch.Tensor, add_self_loops: bool = True, eps: float = 1e-12) -> torch.Tensor:
    """Optional Kipf-GCN symmetric normalisation per time step: D^-1/2 (A+I) D^-1/2.  A: (T,N,N)."""
    T, N, _ = A.shape
    if add_self_loops:
        A = A + torch.eye(N, dtype=A.dtype, device=A.device).unsqueeze(0)
    deg = A.sum(dim=2).clamp_min(eps)          # (T, N)
    d_is = deg.pow(-0.5).unsqueeze(2)          # (T, N, 1)
    return d_is * A * d_is.transpose(1, 2)     # (T, N, N)


class TVGNNDet(nn.Module):
    """Deterministic 3-layer dense time-varying GCN with a BatchNorm bottleneck and a plain
    linear head (log r).  Interface mirrors fig5a_clean_build/gnn_det.py: `features()` returns
    the 8-d penultimate features that the post-hoc Laplace last layer is fit on."""

    def __init__(self,
                 h1: int = 64, h2: int = 64, h3: int = 32,
                 dropout: float = 0.5,
                 agg: str = "mean",              # "mean" or "attn" (time aggregation)
                 gcn_normalize: str = "none",    # "none" or "gcn"  (normalisation of A)
                 add_self_loops: bool = False,
                 post_norm: str = "batch",       # "batch" (clean-build) or "layer" (old MS)
                 out_dim: int = 1,               # 1 = log r; 2 = (log r_pre, log r_post)
                 time_split=None,                # None/() = shipped single mean over all T
                 feat_dim: int = 8):             # penultimate width the post-hoc BLR head reads
        super().__init__()
        # ★ PHASE-SPLIT TIME POOLING (2026-08-20, HANDOFF §10.30 fix 1 / §10.33d-1).
        # The shipped encoder does H3.mean(dim=0) over ALL T steps — i.e. it averages ACROSS the
        # changepoint tau — and then asks a head to read TWO parameters out of that one blended
        # vector.  A mean over the whole window cannot preserve the pre/post distinction that
        # (r_pre, r_post) *is*.  `time_split=(21,)` pools [0,21) and [21,T) separately and
        # concatenates; `time_split=(21,35)` adds the reporting-delay-contaminated middle as its
        # own segment (Gamma(4.270,3.250), applied mean 14.4 d, so observed days ~21-35 report
        # PHASE-1 infections — §10.8 mechanism 3).
        # ⚠ This is a STRICT GENERALISATION: averaging the concatenated segments back together
        # recovers the shipped vector exactly, so the split cannot be less expressive.
        self.time_split = tuple(int(b) for b in time_split) if time_split else ()
        self.n_seg = len(self.time_split) + 1
        # three dense "GCN" layers (pure matmul style, bias-free) — identical to the MS encoder
        self.lin1 = nn.Linear(1,  h1, bias=False)
        self.lin2 = nn.Linear(h1, h2, bias=False)
        self.lin3 = nn.Linear(h2, h3, bias=False)

        # post-pool normalisation: BatchNorm preserves between-outbreak magnitude (the r-signal);
        # LayerNorm (the old MS choice) normalises within each graph and strips it.
        assert post_norm in {"batch", "layer"}
        self.post_norm_kind = post_norm
        pool_dim = h3 * self.n_seg          # concatenated per-segment pooled vectors
        self.pool_dim = pool_dim
        self.post_norm = nn.BatchNorm1d(pool_dim) if post_norm == "batch" else nn.LayerNorm(pool_dim)
        self.dropout = nn.Dropout(dropout)

        assert agg in {"mean", "attn"}
        self.agg = agg
        if agg == "attn":
            self.time_att = nn.Sequential(
                nn.Linear(h3, max(2, h3 // 2)), nn.Tanh(),
                nn.Linear(max(2, h3 // 2), 1),
            )

        assert gcn_normalize in {"none", "gcn"}
        self.gcn_normalize = gcn_normalize
        self.add_self_loops = add_self_loops

        # ⚠ The 8-d bottleneck was only ever sized for ONE parameter (note below).  With a phase
        # split there are n_seg segments feeding two parameters, so `feat_dim` is now explicit.
        self.feat_dim = int(feat_dim)
        self.fc   = nn.Linear(pool_dim, self.feat_dim)
        # out_dim = 1 for the shipped single-r model; 2 for the two-phase (log r_pre, log r_post)
        # run (TWO_PHASE_PLAN §4).  The 8-d feature layer is UNCHANGED either way — the post-hoc
        # BLR head reads those same 8 features, which is why `evidence_blr_multi` can keep a full
        # 2x2 predictive covariance without touching the encoder.
        # ⚠ An 8-d bottleneck was only ever sized for ONE parameter; arm D of §9 tests 16.
        self.out_dim = int(out_dim)
        self.head = nn.Linear(self.feat_dim, self.out_dim)  # deterministic; Bayes-ified post-hoc (Laplace/BLR)

        for m in (self.lin1, self.lin2, self.lin3):
            nn.init.xavier_uniform_(m.weight)
        self.act = nn.ELU()
        self.A_buf = None               # plain attribute (NOT a persistent buffer -> not in state_dict)

    def set_A(self, A: torch.Tensor):
        """Store the shared window adjacency A_t (T,N,N).  Kept off the state_dict to avoid
        bloating checkpoints with the 0.8–2.2 GB mobility tensor; move it to the device yourself."""
        self.A_buf = A

    def encode_one(self, x: torch.Tensor, A: torch.Tensor = None) -> torch.Tensor:
        """One outbreak: x (N,T) -> pooled feature g (h3,).  Uses the shared A_buf unless A given.
        This is the expensive dense pass (3 bmms over A_t); the head is applied per mini-batch."""
        if A is None:
            A = self.A_buf
        assert x.dim() == 2 and A.dim() == 3, f"x(N,T), A(T,N,N) required, got {tuple(x.shape)}, {tuple(A.shape)}"
        N, T = x.shape
        assert A.shape == (T, N, N), f"A must be ({T},{N},{N}); got {tuple(A.shape)}"

        A_use = gcn_norm(A, self.add_self_loops) if self.gcn_normalize == "gcn" else A
        X = x.T.unsqueeze(-1)                                   # (T, N, 1)
        H1 = self.act(torch.bmm(A_use, F.linear(X,  self.lin1.weight)))   # (T, N, h1)
        H2 = self.act(torch.bmm(A_use, F.linear(H1, self.lin2.weight)))   # (T, N, h2)
        H3 = self.act(torch.bmm(A_use, F.linear(H2, self.lin3.weight)))   # (T, N, h3)
        H3 = self.dropout(H3)                                  # dropout before pooling (matches gnn_det node-dropout)

        # ---- time aggregation, per segment (one segment = the shipped behaviour) ----
        if not self.time_split:
            segs = [(0, T)]
        else:
            bs = [0] + [int(b) for b in self.time_split] + [T]
            bad = [b for b in self.time_split if not (0 < b < T)]
            if bad:
                raise ValueError(f"time_split {self.time_split} out of range for T={T} (need 0 < b < T)")
            if any(bs[i + 1] <= bs[i] for i in range(len(bs) - 1)):
                raise ValueError(f"time_split {self.time_split} must be strictly increasing; got segments {bs}")
            segs = [(bs[i], bs[i + 1]) for i in range(len(bs) - 1)]

        outs = []
        for a, b in segs:
            Hs = H3[a:b]                                       # (b-a, N, h3)
            if self.agg == "mean":
                H = Hs.mean(dim=0)                             # (N, h3)
            else:
                m_t = Hs.mean(dim=1)                           # (b-a, h3)
                alpha = torch.softmax(self.time_att(m_t).squeeze(-1), dim=0)
                H = (Hs * alpha.view(b - a, 1, 1)).sum(dim=0)  # (N, h3)
            outs.append(H.mean(dim=0))                         # (h3,)  [node pooling]
        return torch.cat(outs, dim=0) if len(outs) > 1 else outs[0]   # (h3 * n_seg,)

    def _head_from_g(self, G: torch.Tensor) -> torch.Tensor:
        """G: (B, h3*n_seg) pooled vectors -> (B, feat_dim) after BatchNorm + fc."""
        G = self.post_norm(G)                                  # BatchNorm across the batch (magnitude-preserving)
        return self.act(self.fc(G))

    def features(self, batch_x, A: torch.Tensor = None) -> torch.Tensor:
        """batch_x: list of (N,T) tensors (or a single (N,T)) -> penultimate features (B, feat_dim)."""
        if torch.is_tensor(batch_x) and batch_x.dim() == 2:
            batch_x = [batch_x]
        G = torch.stack([self.encode_one(x, A) for x in batch_x], dim=0)  # (B, h3)
        return self._head_from_g(G)

    def forward(self, batch_x, A: torch.Tensor = None) -> torch.Tensor:
        """-> (B, out_dim): predicted log r, or (log r_pre, log r_post) when out_dim = 2."""
        return self.head(self.features(batch_x, A))
