"""从公开 TinyStories V2 的固定片段生成独立的整篇故事集合和训练专用分词器。"""
import argparse
import io
import hashlib
import json
from pathlib import Path
import urllib.request
import re
import numpy as np
import tokenizers
from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders

from paths import DATA, HASHES

REV = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/" + REV + "/TinyStoriesV2-GPT4-{}.txt"
TOKENS, VOCAB, SEED = 1_000_000, 1408, 20261224
PROMPTS = [
    "Once upon a time, there was a little girl named Lily.",
    "Ben lost his red ball. He looked under the bed, but",
    "One rainy day, Tom and his little sister found a box. Inside the box was",
    "Lucy had two apples. She gave one to her brother. Now she had",
    "The sun was shining. Max wanted to go outside, but his mom said,",
    "Anna put a blue hat on her head. Then she looked in the mirror and said,",
]
metadata = dict(revision=REV, vocabulary=VOCAB, seed=SEED, tokenizers=tokenizers.__version__)
seen = set()


def fetch(split, length, raw_dir):
    if raw_dir is None:
        req = urllib.request.Request(URL.format(split), headers={"Range": f"bytes=0-{length-1}", "Accept-Encoding":"identity"})
        with urllib.request.urlopen(req, timeout=40) as stream:
            assert stream.status in (200, 206)
            if stream.status == 206:
                assert stream.headers["Content-Range"].startswith("bytes 0-")
            raw = stream.read(length)
    else:
        with (raw_dir / f"TinyStoriesV2-GPT4-{split}.txt").open("rb") as f:
            raw = f.read(length)
    assert len(raw) == length
    metadata[split + "_source"] = {"bytes": length, "sha256": hashlib.sha256(raw).hexdigest()}
    expected = {"train": "32789557b6dbd7e61e36b4b2903a09c7d152983d76418c6904055a0029f5bcc6",
                "valid": "4f407c6208e76d3bfa2bfc0904785c97db80108d1114bd3af49dd3e147f07fb7"}
    if metadata[split + "_source"]["sha256"] != expected[split]:
        raise ValueError(f"{split} 的原始字节与指定版本不符")
    texts = []
    # 两端可能截断；只收完整片段。保留原大小写与段落。
    for fragment in raw.split(b"<|endoftext|>")[1:-1]:
        s = fragment.decode("utf-8").strip().replace("\r", "")
        s = s.translate(str.maketrans("‘’“”", "''\"\""))
        key = re.sub("[^a-z0-9]", "", s.lower())
        if len(key) < 60 or key in seen:
            continue
        seen.add(key)
        texts.append(s)
    return texts


def exact_stories(rows):
    # 先取前缀，再用完整故事补满。训练分词器用的前 1000 篇必定入选。
    chosen = []
    remaining = TOKENS
    for i, row in enumerate(rows):
        if remaining <= 5000:
            break
        chosen.append(row)
        remaining -= len(row)
    assert len(chosen) >= 1000 and 0 <= remaining <= 5000
    sums = {0: []}
    for k in range(i, len(rows)):
        if remaining in sums:
            break
        for old in list(sums):
            new = old + len(rows[k])
            if new <= remaining and new not in sums:
                sums[new] = sums[old]+[k]
    return chosen + [rows[k] for k in sums[remaining]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--raw-dir", type=Path, help="本地 TinyStoriesV2-GPT4-{train,valid}.txt 所在目录")
    inputs.add_argument("--download", action="store_true", help="显式从公开固定版本读取两个前缀")
    args = parser.parse_args()
    if DATA.exists():
        parser.error("work/data 已存在，不覆盖")
    train = fetch("train", 12*2**20, args.raw_dir)
    held = fetch("valid", 4*2**20, args.raw_dir)
    rng = np.random.default_rng(SEED)
    rng.shuffle(train)
    rng.shuffle(held)
    assert len(held) >= 1024
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(train[:1000], trainers.BpeTrainer(
        vocab_size=VOCAB, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=["<pad>", "<bos>", "<eos>"], show_progress=False))
    assert tok.get_vocab_size() == VOCAB
    values = {}
    def encode(data):
        return [item.ids+[2] for item in tok.encode_batch(data)]
    splits = {"train":exact_stories(encode(train[:8500])),
              "val":encode(held[:512]), "test":encode(held[512:1024])}
    for name, docs in splits.items():
        seq = np.asarray([t for doc in docs for t in doc], dtype=np.int32)
        offsets = np.cumsum([0]+[len(r) for r in docs])
        assert (seq == 2).sum()==len(docs) and seq.min()==2
        values[name] = seq
        values[name+"_offsets"] = offsets
        metadata[name] = {"stories":len(docs), "targets":int(seq.size), "longest":max(map(len,docs)),
                          "sha256":hashlib.sha256(seq.tobytes()).hexdigest()}
    assert values["train"].size == TOKENS
    metadata["prompts"] = [{"text":s, "ids":[1]+tok.encode(s).ids} for s in PROMPTS]
    # 对应原打包器的重命名和元数据扩充，先校验再写入。
    metadata.update(context=256, params=1001728, layers=4, heads=2, width=128)
    archive = io.BytesIO()
    np.savez(archive, **values)
    files = {
        "manifest.json": json.dumps(metadata, indent=2, ensure_ascii=False).encode(),
        "stories.npz": archive.getvalue(),
        "tokenizer.json": tok.to_str(pretty=True).encode(),
    }
    hashes = {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}
    if hashes != HASHES:
        raise ValueError(f"与原始数据包不一致，请检查版本和字节序：{hashes}")
    files["million.json"] = json.dumps(hashes, indent=2).encode()
    DATA.mkdir(parents=True, exist_ok=False)
    for name, raw in files.items():
        with (DATA / name).open("xb") as f:
            f.write(raw)
    print(json.dumps({k:metadata[k] for k in splits}),flush=True)


if __name__ == "__main__":
    main()
