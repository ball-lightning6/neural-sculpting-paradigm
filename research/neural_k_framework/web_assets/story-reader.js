// 构建时把已公开的 JSON 作为参数接在函数表达式后。正文只按纯文本显示。
(function storyReader(data) {
  "use strict";
  const zh = document.documentElement.lang === "zh-CN";
  const by = key => document.getElementById("story-" + key);
  const el = (tag, text) => {
    const node = document.createElement(tag);
    node.textContent = text;
    return node;
  };
  function choices(key, values, current, label = String) {
    const field = by(key);
    for (const value of values) field.add(new Option(label(value), String(value)));
    field.value = String(current);
    return field;
  }

  const level = choices("level", data.pairs.map(p => p.mark.toFixed(2)), "3.35");
  const prompt = choices("prompt", data.prompts.map((_, i) => i), 0,
    i => (i + 1) + " · " + ["Lily", "Ben", "Tom", "Lucy", "Max", "Anna"][i]);
  const control = choices("control", data.trainSeeds, "sgd",
    k => k === "sgd" ? "SGD · 20261224" : "AdamW · " + k);
  const temp = choices("temperature", Object.keys(data.pairs[0].smc.samples), "0.4");
  const seed = choices("seed", data.decodeSeeds, "33");
  const blind = by("blind");
  blind.checked = false;
  let reversed = false;
  let reveal = false;

  function draw() {
    const p = data.pairs.find(x => x.mark.toFixed(2) === level.value);
    const ref = p.controls[control.value];
    const slot = (zh ? "第 " + p.stage + " 轮 · 粒子 " : "Round " + p.stage + " · Slot ") + p.index;
    const step = zh ? "第 " + ref.step + " 步" : "Step " + ref.step;
    const optimizer = control.value === "sgd" ? "SGD" : "AdamW";
    const sides = [["SMC", slot, p.smc], [optimizer, step, ref]];
    if (reversed) sides.reverse();
    by("opening").textContent = data.prompts[prompt.value];
    by("pair").replaceChildren(...sides.map(([method, detail, model], index) => {
      const side = document.createElement("div");
      const letter = index ? "B" : "A";
      if (blind.checked) {
        side.append(el("strong", (zh ? "样本 " : "Sample ") + letter));
      } else {
        side.dataset.method = method;
        side.append(el("strong", (reveal ? letter + " · " : "") + method), el("small", detail));
        const train = (zh ? "训练 CE " : "Train CE ") + model.train.toFixed(5);
        const test = (zh ? "测试 CE " : "Test CE ") + model.test.toFixed(4);
        side.append(el("div", train + " · " + test));
      }
      const text = model.samples[temp.value][seed.value][prompt.value];
      const sample = el("p", text || (zh ? "（立即结束）" : "(Immediate end)"));
      sample.lang = text ? "en" : document.documentElement.lang;
      side.append(sample);
      return side;
    }));
    const status = by("status");
    status.dataset.over = String(ref.over);
    const note = ref.over
      ? (zh ? "超出配对容差，仅供参考" : "Outside matching tolerance; illustrative only")
      : (zh ? "容差内" : "Within tolerance");
    status.textContent = (zh ? "训练 CE 绝对差 " : "Absolute train CE gap ") + ref.gap.toFixed(5)
      + " · " + note + " · Top-k 40 · " + (zh ? "最多 128 个新词元" : "Up to 128 new tokens");
  }

  for (const field of [level, prompt, control, temp, seed, blind]) {
    field.addEventListener("change", () => {
      // 退出盲读时保留刚才的排列，避免揭晓时左右反转。
      reveal = field === blind && !blind.checked;
      if (!reveal) reversed = blind.checked && Math.random() < 0.5;
      draw();
    });
  }
  draw();
  by("reader").hidden = false;
})
