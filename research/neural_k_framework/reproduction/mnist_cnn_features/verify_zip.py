"""只读核对结果包，允许尚未跑满所有池，不读取 pickle。"""
from pathlib import Path
import argparse
import zipfile
import hashlib
import json
import io
import numpy as np


def decode(raw):
    return json.loads(raw.decode('utf8'))


def verify(path):
    with zipfile.ZipFile(path) as z:
        if z.testzip() or len(z.namelist())!=len(set(z.namelist())):raise ValueError('损坏或重名的 ZIP')
        config=decode(z.read('results/config.json'))
        status=decode(z.read('results/status.json'))
        n=config['particles']
        assert status['completed']<=config['pools'] and config['eps']==.01
        entries=[]
        for j in range(status['completed']):
            stem=f'results/pool_{j:02d}'
            r=decode(z.read(stem+'.json'))
            assert r['package']==config['package'] and r['id']==j and r['seed']==config['seeds'][j]
            assert r['arm']==('B' if config['depth'][j]==2 else 'A')
            raw=z.read(stem+'.npz')
            log=z.read(stem+'.jsonl')
            assert hashlib.sha256(raw).hexdigest()==r['sha256']
            assert hashlib.sha256(log).hexdigest()==r['log_sha256']
            lines=[decode(x) for x in log.splitlines()]
            assert lines[-1]['phase']=='hard' and lines[-1]['inside']==n
            assert abs(lines[-1]['bridge_bits']-r['K'])<1.e-7
            with np.load(io.BytesIO(raw),allow_pickle=False) as f:
                assert f['theta'].shape==(n,2410) and np.isfinite(f['theta']).all()
                assert f['ce'].shape==(n,) and np.isfinite(f['ce']).all()
                assert np.all(f['packed_ce']<=config['eps'])
                assert np.all(f['bank_ce'].ravel()[f['bank_pick']]<=config['eps'])
                assert np.array_equal(f['bank_pick']%n,f['lineage_hard'])
                assert int((f['ce']>config['eps']).sum())==r['n_above']
                assert f['predictions'].shape==(n,10000) and f['predictions'].max()<10
                for name,num in [('acc','acc'),('ce','mean_ce'),('centroid2','centroid2'),('neighbor','neighbor')]:
                    assert abs(f[name].mean()-r[num])<1e-7
                parent=np.arange(n)
                for row in f['parent']:
                    assert row.shape==(n,) and np.all((row>=0)&(row<n))
                    parent=parent[row]
                assert np.array_equal(f['root'],parent)
                assert np.unique(parent).size==r['roots']
            entries.append(r)
        assert len({r['seed'] for r in entries})==len(entries)
        assert len([a for a in z.namelist() if a.endswith('.npz')])==len(entries)
        return config,status,entries


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',nargs='?',default=Path(__file__).with_name('MNIST_CNN_results.zip'),type=Path)
    cfg,s,entries=verify(p.parse_args().archive)
    print(f"已核对 {len(entries)}/{cfg['pools']} 个完整池；状态：{s['status']}。仅验证归档与统计，不证明全局混合。")
    for r in entries:print(r['id'],r['arm'],'精度',round(r['acc'],5),'独立初始家系',r['roots'],r['flags'])
