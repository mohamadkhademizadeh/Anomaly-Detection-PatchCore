import numpy as np
import torch, torch.nn.functional as F
from sklearn.neighbors import NearestNeighbors
from scipy.spatial.distance import cdist

def _concat_resize(feat_dict, out_h, out_w):
    ups = []
    for k, f in feat_dict.items():
        ups.append(F.interpolate(f, size=(out_h, out_w), mode='bilinear', align_corners=False))
    return torch.cat(ups, dim=1)

def _l2_normalize(x, dim=1, eps=1e-10):
    return x / (torch.norm(x, p=2, dim=dim, keepdim=True) + eps)

def embeddings_from_feats(feat_dict, normalize=True):
    # feat_dict: {name: BxCxHxW}; concat to Bx(Csum)xHxW
    sizes = [f.shape[-2:] for f in feat_dict.values()]
    H, W = sizes[-1]  # assume last is smallest stride
    Z = _concat_resize(feat_dict, H, W)
    if normalize:
        Z = _l2_normalize(Z, dim=1)
    # to patches: (B*H*W) x C
    B, C, H, W = Z.shape
    Z = Z.permute(0,2,3,1).reshape(B*H*W, C).contiguous()
    return Z, (H, W)

def kcenter_greedy(X, budget, seed=0):
    # X: NxD numpy array
    rng = np.random.default_rng(seed)
    N = X.shape[0]
    if budget >= N:
        return np.arange(N)
    centers = [rng.integers(0, N)]
    dist = cdist(X, X[centers], metric='euclidean').squeeze(-1)
    for _ in range(1, budget):
        idx = np.argmax(dist)
        centers.append(idx)
        dist = np.minimum(dist, cdist(X, X[[idx]], metric='euclidean').squeeze(-1))
    return np.array(centers, dtype=int)

class MemoryBank:
    def __init__(self, coreset_fraction=0.1, k=5):
        self.coreset_fraction = coreset_fraction
        self.k = k
        self.bank = None
        self.nn = None

    def build(self, feats_list):
        # feats_list: list of (N_i x D) tensors (from normal images)
        X = torch.cat(feats_list, dim=0).cpu().numpy()
        budget = max(1, int(len(X) * self.coreset_fraction))
        idx = kcenter_greedy(X, budget=budget, seed=7)
        Xc = X[idx]
        self.bank = Xc
        self.nn = NearestNeighbors(n_neighbors=self.k, algorithm='auto').fit(Xc)

    def score(self, Z):
        # Z: (P x D) tensor of query patches
        dists, _ = self.nn.kneighbors(Z.cpu().numpy(), n_neighbors=self.k, return_distance=True)
        # use mean distance to kNN
        s = dists.mean(axis=1)
        return s  # numpy vector length P
