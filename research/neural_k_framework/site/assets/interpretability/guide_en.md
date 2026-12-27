# Two-reference networks: verification and reruns

This is a demonstration of an alternative local operation, not an attempt to improve accuracy or efficiency. We do not claim priority for distance units. Compare the absolute distances in [AdderNet](https://openaccess.thecvf.com/content_CVPR_2020/papers/Chen_AdderNet_Do_We_Really_Need_Multiplications_in_Deep_Learning_CVPR_2020_paper.pdf) and [infinity-norm distance networks](https://proceedings.mlr.press/v139/zhang21b.html).

## Entry points

Use Python 3.10 or later after extracting the archive. `python check.py` uses only the standard library to recompute statistics from the four published tables and enumerate the original fixed XOR readout example. `python plot.py` redraws both language versions with Matplotlib. `logpair.py` defines the units and wiring. `run.py` starts from initialization or raw images and requires PyTorch and NumPy. Historical versions: Python 3.13.5, PyTorch 2.11.0, NumPy 2.4.1, one RTX 3080, FP32.

```bash
python check.py
python run.py smoke --device cpu --out smoke
python run.py prior --device cuda:0 --out new_prior
python run.py rules --device cuda:0 --out new_rules
python run.py digits --device cuda:0 --idx ./MNIST/raw --out new_digits
```

Select an idle device explicitly; the number above is an example. Use a new directory for `--out`. A `STOP` file there stops the run at the next check. `smoke` uses random pixels and very few updates to check execution, not to measure performance. `all` generates all four tables and requires `--idx`. Use the four standard MNIST image and label IDX files, raw or gzipped, for example by downloading both train=True and train=False via torchvision.datasets.MNIST. The program records the device, versions, data hashes and ATen operations. Bitwise equality across machines is not guaranteed. `check.py` verifies the published tables, not arbitrary new runs.

## With training

Each unit sums absolute differences from each reference, applies the logarithm of one plus each distance, subtracts and doubles the result once or twice by addition. Fixed indices select inputs inside each window. The implementation uses no matrix multiply, linear classification head or convolution operator. Algebraically equivalent rewrites are possible. Pixel scaling, backpropagation and the optimizer include scalar multiplication and division. The runtime check covers common operators, not hardware instructions.

- `digits.csv`: each row counts predictions p0 through p9 for a true class in one run. Divide pixels by 255 and subtract 0.5. Use the first 50,000 training images for fitting, the last 10,000 for validation and the official 10,000 test images for evaluation. No identical image bytes occurred across splits. The four banks have 16, 32, 48 and 160 units with 16, 24, 32 and 48 ports, shared across positions, totaling 20,480 scalars. Batch size 80; AdamW with zero weight decay; peak learning rate 0.005; 80-step warmup and cosine decay. Select by validation CE over 6 epochs including the initial state. Seeds 17, 61 and 103 got 9,747, 9,791 and 9,772 correct. With seed 17, freezing the first three banks gave 9,251 and shuffling training labels gave 1,181. The test set did not select checkpoints.
- `votes.csv`: for the first model, permute the 16 votes per class independently in 128 draws with seed 420. Keep each subset fixed across all test images. Column k counts correct predictions using the first k votes. Double precision, without retraining or recalibration. Removing votes does not establish that any one unit is indispensable.
- `rules.csv`: two steps of Rule 30 and Rule 110 on a ring of length 30. Seed 19071 generates 128 training and 4,096 test strings without replacement. Per rule: 3 initializations, 400 updates, batch size 32, learning rate 0.012, final labels only. The first two layers read left, center and right. The last reads one position. exact counts correct strings. Bit i from the low end of center_hex records the central answer for local five-bit input i. Training covers all local patterns, so this does not demonstrate extrapolation to unseen local cases.

## Before training

Each row of `prior.csv` is a fresh initialization, seed 280417, batch size 128. References are independent uniform draws on $[-1/2,1/2]$. Enumerate local inputs for the same cellular network. unit_hex holds the 8 signs of a fixed first-layer unit and ring_hex the 32 central output signs. The least significant bit corresponds to the all-zero input. No gradients or training labels are used.

Why do certain rules occur so often? Set $x_i=s_i/2$ with $s_i\in\{-1,1\}$. Since $|x_i-a_i|=1/2-s_i a_i$, the sign equals that of $\sum_i s_i(a_i-b_i)$. If one absolute reference difference exceeds the sum of the other two, the sign copies or inverts that bit. The other inputs can still influence the magnitude passed on. This argument is specific to the binary inputs and the initialization range.

Each absolute difference has density $2(1-u)$ on the unit interval. The three dominance events are disjoint and their total probability is

$$
3\int_0^1\int_0^{1-u}4(1-u)(1-v)(1-u-v)^2\,dv\,du=\frac{19}{30}.
$$

The single-unit prediction was 63.33%; the observed rate was 41,628 / 65,536 or 63.52%. The network statistic of 12.76% uses a different denominator, the 6,629 balanced outputs. For uniform balanced tables the corresponding probability is $10/\binom{32}{16}$. On the observed balanced outputs, flipping a random bit changed the answer 32.35% of the time. A uniform permutation of each table's addresses gives an expectation of 16/31 or 51.61%. These statistics measure preferences at initialization, not training success.
