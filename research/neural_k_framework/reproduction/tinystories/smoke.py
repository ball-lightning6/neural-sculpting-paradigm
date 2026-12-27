"""无需下载和断点的 CPU 小样；不写文件，不执行训练或正式采样。"""
import hashlib
import math
from types import SimpleNamespace

import numpy as np
import torch

import engine
import evaluate
import export
import fit
import metrics
import model
import prepare
import sample
import sgd
import sgd_eval
import summarize
import sweep
import weight_analysis


def main():
    torch.set_num_threads(1)
    torch.default_generator.manual_seed(20261224)
    seq = np.array([4]*270+[2]+[5]*100+[2], dtype=np.int32)
    raw = {"test": seq, "test_offsets": np.array([0,271,len(seq)])}
    spec = dict(targets=len(seq), stories=2, sha256=hashlib.sha256(seq.tobytes()).hexdigest())
    x, y, _ = engine._chunks(raw, "test", spec)
    data = model.chunks(raw, "test", "cpu")
    assert np.array_equal(x, data[0]) and np.array_equal(y, data[1])
    net = model.GPT().eval()
    mu, scale = fit.to_prior(net)
    assert len(mu) == 1_001_728 and scale.dtype == torch.float32
    pace = SimpleNamespace(poll=lambda force=False: None)
    score = model.evaluate(net, data, pace)
    scores, pairs, docs = metrics.test_panel({"a":net,"b":net}, data, raw["test_offsets"], pace)
    assert math.isclose(score["ce"], scores["a"]["ce"], abs_tol=1e-6)
    assert pairs[0]["agreement"] == 1 and abs(pairs[0]["js"]) < 1e-7
    assert docs["a"].shape == (2, 2)
    assert metrics.context(net, metrics.probe_inputs(raw,"cpu"), pace)["stories"] == 2
    logw = torch.full((16,), -math.log(16), dtype=torch.float64)
    beta, w, _ = sample.advance(logw, torch.arange(16,dtype=torch.float64), 0., 100.)
    assert beta > 0 and abs(float(w.exp().sum())-1) < 1.e-12
    assert sample.pick_slot({"logw":w},335) == sample.pick_slot({"logw":w},335)
    print("CPU 小样通过：切窗、参数量、完整 CE、逐篇计分、JS、前文错配、退火和抽签。")


if __name__ == "__main__":
    main()
