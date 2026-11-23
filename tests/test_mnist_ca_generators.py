"""穷举局部规则并检查少量合成图片，不下载MNIST或启动训练。"""

import importlib.util
import itertools
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]


def load_generator(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


collage = load_generator("generate_mnist_ca_110")
routed = load_generator("generate_rulemnist_ca")

# 独立按111..000列出标准真值表，不复用生成器的移位构表表达式。
NEIGHBORHOODS = list(itertools.product((1, 0), repeat=3))
TRUTH = {
    30: dict(zip(NEIGHBORHOODS, (0, 0, 0, 1, 1, 1, 1, 0))),
    110: dict(zip(NEIGHBORHOODS, (0, 1, 1, 0, 1, 1, 1, 0))),
}


def reference_step(state, rule):
    n = len(state)
    return np.array([TRUTH[rule][tuple(int(state[j % n]) for j in (i - 1, i, i + 1))]
                     for i in range(n)], dtype=np.uint8)


def evolve(state, rule):
    for _ in range(3):
        state = reference_step(state, rule)
    return state


class GeneratorTests(unittest.TestCase):
    def test_all_eight_neighborhoods(self):
        for bits in NEIGHBORHOODS:
            state = np.array(bits, dtype=np.uint8)
            self.assertEqual(int(collage.rule110_step(state)[1]), TRUTH[110][bits])
            for rule in (30, 110):
                self.assertEqual(int(routed.rule_step(state, routed.RULES[rule])[1]), TRUTH[rule][bits])

    def test_periodic_multistep(self):
        rng = np.random.RandomState(19)
        for length in (1, 2, 3, 7, 36):
            for _ in range(20):
                initial = rng.randint(0, 2, length, dtype=np.uint8)
                actual = initial.copy()
                for _ in range(3):
                    actual = collage.rule110_step(actual)
                np.testing.assert_array_equal(actual, evolve(initial, 110))
                for rule in (30, 110):
                    actual = initial.copy()
                    for _ in range(3):
                        actual = routed.rule_step(actual, routed.RULES[rule])
                    np.testing.assert_array_equal(actual, evolve(initial, rule))

    def test_collage_generated_targets(self):
        images = np.stack([np.full((28, 28), value, dtype=np.uint8) for value in (30, 90)])
        saved = {}
        def capture(image, filename):
            saved[Path(filename)] = np.asarray(image).copy()
        with patch.object(collage.os, "makedirs"), patch.object(Image.Image, "save", capture):
            collage.build_split(np.random.RandomState(7), 3, images, np.array([0, 1]), "test")
            base = Path(collage.OUT_DIR) / "test"
            self.assertEqual(len(saved), 9)
            for i in range(3):
                name = f"{i:06d}.png"
                initial = (saved[base / "input_bin" / name][20::40, 20::40] == 0).astype(np.uint8).ravel()
                target = saved[base / "target_bin" / name][20::40, 20::40]
                np.testing.assert_array_equal(target.ravel(), 255 * (1 - evolve(initial, 110)))

    def test_routed_generated_targets(self):
        images = np.stack([np.full((28, 28), value, dtype=np.uint8) for value in (30, 90)])
        saved = {}
        def capture(image, filename):
            saved[Path(filename)] = np.asarray(image).copy()
        with patch.object(routed.os, "makedirs"), patch.object(Image.Image, "save", capture):
            routed.build_set(images, np.array([0, 1]), 6, "test", np.random.RandomState(7))
        base = Path("autodl-tmp/rulemnist_ca_standard_3step/test")
        labels = set()
        self.assertEqual(len(saved), 12)
        for i in range(6):
            name = f"{i:06d}.png"
            values = saved[base / "input" / name][20::40, 20::40].ravel()
            label = {30: 0, 90: 1}[int(values.min())]
            labels.add(label)
            intensity = (30, 90)[label]
            initial = (values != intensity).astype(np.uint8)
            final = evolve(initial, routed.RULE_MAP[label])
            expected = np.where(final, 255 - intensity, intensity)
            actual = saved[base / "output" / name][20::40, 20::40]
            np.testing.assert_array_equal(actual.ravel(), expected)
        self.assertEqual(labels, {0, 1})
        self.assertNotIn(Path("111.png"), saved)


if __name__ == "__main__":
    unittest.main()
