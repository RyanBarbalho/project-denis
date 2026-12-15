# ML environment setup (lab GPU server)

Environment for the teacher side (PretrainedSED). Python 3.9 because that is what upstream pins.

## 1. Conda

The server has a shared miniconda whose `base` runs Python 3.14. Do not use or modify `base`; create the env with a prefix in your home.

```bash
source <miniconda>/etc/profile.d/conda.sh      # without this, `conda activate` fails silently
conda create -p ~/denis/envs/ptsed -c conda-forge --override-channels python=3.9 cython ffmpeg -y
conda activate ~/denis/envs/ptsed
which python pip                                # must point to ~/denis/envs/ptsed/bin
export PYTHONNOUSERSITE=1                        # ignore ~/.local site-packages
```

Why:
- `-c conda-forge --override-channels`: recent conda blocks the `defaults` channel until its terms of service are accepted.
- `ffmpeg` from conda-forge: the server has no system ffmpeg, and phone recordings (`.m4a`) need it. No sudo required.
- If `pip` is not the env's, it falls back to `base` and installs into `~/.local` ("Defaulting to user installation"). Always check `which python` and use `python -m pip`.

## 2. Packages

```bash
git clone https://github.com/fschmid56/PretrainedSED.git ~/denis/PretrainedSED
cd ~/denis/PretrainedSED
python -m pip install --no-cache-dir torch torchvision torchaudio
python -m pip install --no-cache-dir numpy cython
python -m pip install --no-cache-dir --no-build-isolation -r requirements.txt
CFLAGS='-O3 -march=native' python -m pip install --no-cache-dir https://github.com/f0k/minimp3py/archive/master.zip
```

Why:
- `--no-cache-dir`: the server disk is shared and nearly full.
- `sed_scores_eval` (in `requirements.txt`) imports numpy in its `setup.py`. With pip's default build isolation the build env has no numpy and the install fails, so install numpy first and disable isolation.
- Plain `pip install torch` on Python 3.9 resolves to the newest release with 3.9 wheels; its CUDA 12.x build runs on the server's driver (CUDA 13.2).

## 3. GPU check

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=3,4,5
python ml/tools/gpu_check.py
```

Expected: 3 visible GPUs, `mem20GiB=ok`, `max_err` around 1e-3 or lower, similar fp16 TFLOPS on all three. `P2P=False` is expected (no NVLink, different PCIe branches); copies still work through the host.

## 4. Upstream inference (E0.2)

```bash
export CUDA_VISIBLE_DEVICES=4
cd ~/denis/PretrainedSED
python inference.py --cuda --model_name="BEATs" \
  --audio_file="test_files/752547__iscence__milan_metro_coming_in_station.wav"
```
