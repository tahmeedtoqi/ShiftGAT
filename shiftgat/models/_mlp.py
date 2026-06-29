from shiftgat.common import *


def _mlp(in_dim, layers=(0.5, 0.25), dropout=0.1):
    dims = [in_dim] + [max(1, int(in_dim*f)) for f in layers] + [1]
    blk  = []
    for a, b in zip(dims[:-2], dims[1:-1]):
        blk += [Linear(a, b), nn.GELU(), LayerNorm(b), Dropout(dropout)]
    blk.append(Linear(dims[-2], dims[-1]))
    return nn.Sequential(*blk)
