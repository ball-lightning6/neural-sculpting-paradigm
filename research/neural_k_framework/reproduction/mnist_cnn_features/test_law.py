"""已知解析答案的高斯圆盘：质量递推、硬门矩、固定窗筛选和断点一致性。"""
from pathlib import Path
import math
from unittest.mock import patch
import numpy as np
import torch

import deliver
import sampler


class Circle:
    device=torch.device('cpu')
    scale=torch.ones(6,dtype=torch.float64)

    def ce(self,q):
        return .10*(q[:,:2]**2).sum(1)

    def __call__(self,q):
        grad=torch.zeros_like(q)
        grad[:,:2]=.20*q[:,:2]
        return self.ce(q),grad


def disk(seed,depth,savepoint=None):
    force=Circle()
    def create(rec):
        return sampler.Pool(force,256,seed,depth,lambda:None,rec)
    pool=create(None)
    seen=set()
    while pool.s['phase']!='done':
        row=pool.transition()
        if savepoint and row['phase'] not in seen:
            deliver.checkpoint(savepoint,pool.save())
            pool=create(deliver.restore(savepoint))
            seen.add(row['phase'])
    q=pool.q
    assert (pool.ce<=.01).all() and torch.allclose(pool.ce,force.ce(q))
    assert np.array_equal(pool.s['hard_anchor']['loss'].ravel()[pool.s['hard_anchor']['take']]<=.01,
                          np.ones(len(q),dtype=bool))
    return pool, [math.exp(pool.s['logZ']),q[:,:2].square().sum(1).mean().item(),q[:,2:].square().mean().item()]


def main():
    torch.set_num_threads(2)
    z=-math.expm1(-.05)
    expected=np.array([z,2-.1/math.expm1(.05),1.])
    with patch.object(sampler,'D',6):
        p,_=disk(11,1)
        import tempfile
        with tempfile.NamedTemporaryFile(suffix='.npz',dir=Path.cwd(),delete=False) as f:
            path=Path(f.name)
        try:
            r,_=disk(11,1,path)
            assert torch.equal(p.q,r.q)
            # JSON 中 tuple 与 list 均写作数组，比较实际发出的每个字符。
            assert deliver.dumps(p.s['trace'])==deliver.dumps(r.s['trace'])
            assert np.array_equal(p.ages['prior'],r.ages['prior'])
        finally:
            path.unlink(missing_ok=True)
        print('断点后粒子、家系和日志一致；理论',expected)
        for d in (1,2):
            values=np.array([disk(8107+177*i+d,d)[1] for i in range(16)])
            print('A' if d==1 else 'B','16池',values.mean(0),'池间标准差',values.std(0,ddof=1))
            assert np.all(np.abs(values.mean(0)-expected)<[.012,.006,.06])
    print('通过')


if __name__=='__main__':
    main()
