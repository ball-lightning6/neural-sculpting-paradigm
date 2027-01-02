"""按 2026/11 的原始顺序，离线从 MNIST 四份 IDX（或 .gz）重建 2000 图划分。"""
import argparse
import gzip
import hashlib
from pathlib import Path
import struct

import numpy as np

ROOT = Path(__file__).resolve().parent
FILES = {
    'train-images-idx3-ubyte': 'ba891046e6505d7aadcbbe25680a0738ad16aec93bde7f9b65e87a2fc25776db',
    'train-labels-idx1-ubyte': '65a50cbbf4e906d70832878ad85ccda5333a97f0f4c3dd2ef09a8a9eef7101c5',
    't10k-images-idx3-ubyte': '0fa7898d509279e482958e8ce81c8e77db3f2f8254e26661ceb7762c4d494ce7',
    't10k-labels-idx1-ubyte': 'ff7bcfd416de33731a308c3f266cc351222c34898ecbeaf847f06e48f7ec33f2'}
TRAIN_HASH = 'ed570fd7d68e7dccb751a311d8622380ff73a9945006b555e377c813f8bb6d8b'
LABEL_HASH = '4e64a02568003d897e7b68ba22d98a34f324c87f72edef91cddc23d3c5cfeb56'


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def read(raw, name):
    p = raw/name
    b = p.read_bytes() if p.exists() else gzip.decompress((raw/(name+'.gz')).read_bytes())
    if digest(b) != FILES[name]:
        raise ValueError('IDX 哈希不符：'+name)
    magic,n = struct.unpack('>II',b[:8])
    return (np.frombuffer(b,offset=16,dtype='u1').reshape(n,28,28) if magic == 2051
            else np.frombuffer(b,offset=8,dtype='u1').astype('i8'))


def prepare(raw, dst):
    x,y,tx,ty = [read(raw,k) for k in FILES]
    reserved = set(row.tobytes() for row in tx)
    rng=np.random.default_rng(2026111401)
    ids=[]
    for d in range(10):
        good=[j for j in rng.permutation(np.flatnonzero(y==d)) if x[j].tobytes() not in reserved]
        ids.extend(good[:200])
    ids=np.array(ids,dtype='i8')
    x,y=x[ids],y[ids]
    if digest(x.tobytes())!=TRAIN_HASH or digest(y.tobytes())!=LABEL_HASH:
        raise ValueError('原始分组校验失败')
    first=x.reshape(10,200,28,28)[:,:50].reshape(500,28,28).astype('f8')/255
    # 固定与旧特征比较相同的面板。标号不参加调温、接受或停止。
    show=np.array([np.flatnonzero(ty==i)[0] for i in [8,3,4,9]])
    used={im.tobytes() for im in tx[show]}
    gen=np.random.default_rng(20270102)
    panel=[]
    for d in range(10):
        group=[]
        for j in gen.permutation(np.flatnonzero(ty==d)):
            if tx[j].tobytes() not in used:
                group.append(j)
                used.add(tx[j].tobytes())
            if len(group)==100:break
        panel.append(group)
    panel=np.array(panel).reshape(10,2,50).transpose(1,0,2).ravel()
    np.savez_compressed(dst,ids=ids,x=x,y=y,tx=tx,ty=ty,mean=first.mean(),
                        std=first.std(ddof=1),panel=panel,show=show)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('raw',type=Path,help='四份 IDX 所在目录')
    p.add_argument('--output',type=Path,default=ROOT/'mnist.npz')
    args=p.parse_args()
    prepare(args.raw,args.output)
