"""CPU 自检：不训练、不更新模型、不读取历史输出。请先运行 dataset.py。"""
import torch
import numpy as np

import analyze as a
import local_holdout
import model
import run
import train_init
import train_model as p
from train_reuse import batches


def main():
    run.manifest()
    model.configure()
    data = model.load('cpu')
    panel = local_holdout.Panel(False)
    assert panel.signature == 'aee0ff4373943ab21f06450fb677efab47b0f391f227d4b4b3f9d77ac0b1e5ab'
    with np.load(model.ROOT / 'mnist.npz', allow_pickle=False) as data_file:
        assert not set(panel.ids).intersection(data_file['ids'])
    q = p.init(4, 1.0, 'cpu', 2026111410)
    train_init.check_batch(q, data)
    orders = batches(torch.Generator().manual_seed(2027010233), 'cpu')
    assert orders.shape == (8, 2000) and torch.unique(orders, dim=0).shape[0] == 8
    x, y = data['x'][:16], data['y'][:16]
    one, two, z = a.forward(q, a.first_windows(x))
    for other in (
        p.logits(q, x),
        model.grouped(q, model.patches(x))[0],
        torch.stack([model.raw_forward(t, x) for t in q]),
    ):
        torch.testing.assert_close(z, other, rtol=3e-5, atol=1e-5)
    force = model.Force({'x': x, 'y': y}, 4)
    print('采样梯度与逆向核对：', force.test(), run.reversal(force))
    ce, acc = p.scores(q, x, y, 2)
    torch.testing.assert_close(ce, p.losses(z, y), atol=1e-5, rtol=3e-5)
    summary = panel.observe(q[:2], 2027010205)
    assert summary['gram'].shape == (2, 40000) and summary['heat'].shape == (2, 200, 25)
    print('原始数据、留出面板、初始化、CNN 前向、分组梯度、遮挡及表征核对通过。')


if __name__ == '__main__':
    main()
