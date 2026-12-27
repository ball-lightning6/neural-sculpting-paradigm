"""同一批真实测试 token 上比较预测：指标、逐篇损失、方法间与训练内部距离。"""
from itertools import combinations
import math

import numpy as np
import torch as t
import torch.nn.functional as F


def probe_inputs(archive, dev):
    stream, off = archive["test"], archive["test_offsets"]
    docs = np.stack([stream[a:a+96] for a,b in zip(off[:-1], off[1:]) if b-a>96])
    return t.as_tensor(docs, device=dev, dtype=t.long).split([64,32],1)


def spans(labels, hits):
    # 与早期验证脚本的正文口径相同；只在同一窗口内计分，不跨故事和切窗边界。
    ok = np.zeros_like(labels, dtype=bool)
    ok[labels!=0] = hits
    body = (labels!=0) & (labels!=2)
    body[:,:16] = False
    result = {}
    for k in (1,3,5):
        def count(x):
            return int(np.lib.stride_tricks.sliding_window_view(x, k, axis=1).all(-1).sum())
        result[k] = dict(hit=count(body & ok),total=count(body))
    return result


@t.no_grad()
def context(model, probes, pace):
    # 和原始 04_Match 一致：只替换前文，续段及绝对位置不变。
    prefix, suffix = probes
    scores = []
    for p in (prefix, prefix.roll(1, 0)):
        x = t.cat([t.ones_like(p[:,:1]), p, suffix[:,:-1]], 1)
        losses = []
        for b, y in zip(x.split(32), suffix.split(32)):
            z = model(b)[:,64:]
            ll = F.cross_entropy(z.flatten(0,1), y.flatten(), reduction="none")
            losses.append(ll.view_as(y).double().mean(1))
            pace.poll()
        scores.append(t.cat(losses))
    return dict(stories=len(prefix), correct=float(scores[0].mean()), swapped=float(scores[1].mean()),
                gain=float((scores[1]-scores[0]).mean()))


@t.no_grad()
def test_panel(models, data, offsets, pace):
    x, y, n = data
    labels = y.cpu().numpy()
    docs = {m: [] for m in models}
    entropy = {m:t.zeros((),device=x.device,dtype=t.float64) for m in models}
    pairs = {k: t.zeros(2, device=x.device, dtype=t.float64) for k in combinations(models,2)}
    for b, target in zip(x.split(16), y.split(16)):
        mask = target.flatten().ne(0)
        idx = mask.nonzero().flatten()
        ref = target.flatten().index_select(0,idx)
        probs, ent, top = {}, {}, {}
        for name, model in models.items():
            z = model(b).flatten(0,1).index_select(0,idx)
            ll = F.cross_entropy(z,ref,reduction="none")
            top[name] = z.argmax(1)
            docs[name].append(t.stack((ll,top[name].eq(ref)),1))
            p = probs[name] = z.softmax(-1)
            ent[name] = t.special.entr(p).sum(dtype=t.float64)
            entropy[name] += ent[name]
        for (i,j), total in pairs.items():
            # JS 以 nat 为单位。只比较各模型在同一个真实前文下的分布。
            mix = (probs[i]+probs[j])*.5
            total[0] += t.special.entr(mix).sum(dtype=t.float64) - .5*(ent[i]+ent[j])
            total[1] += top[i].eq(top[j]).sum()
        pace.poll()
    metrics, stories = {}, {}
    for name, records in docs.items():
        per_token = t.cat(records).cpu().numpy()
        assert len(per_token)==n==offsets[-1]
        per_doc = np.add.reduceat(per_token.astype(np.float64), offsets[:-1].astype(np.int64), axis=0)
        ce, acc = (per_doc.sum(0)/n).tolist()
        metrics[name] = dict(ce=ce, top1=acc, ppl=math.exp(ce),entropy=float(entropy[name]/n),
                             spans=spans(labels,per_token[:,1]))
        stories[name] = per_doc
    distances = []
    for (i,j), total in pairs.items():
        js, agreement = (total/n).tolist()
        assert -1e-7 <= js <= math.log(2)+1e-7 and 0<=agreement<=1
        distances.append(dict(a=i,b=j,js=js,agreement=agreement))
    return metrics, distances, stories
