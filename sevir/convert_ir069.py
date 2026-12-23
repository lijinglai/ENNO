"""Conversion of SEVIR IR069 (GOES-16 channel 9, 6.9 um water vapour) to .npy.

Training and validation events: the first n_train + n_val clean events of the first 8 files; test events: the first
n_test clean events of the last 2 files. Native grid 192 x 192 (2 km, 384 km box), frames 0..48, 5 min apart, values as
stored (int16, brightness temperature in units of 0.01 deg C). Clean = at least 49 frames and no fill value (<= -32000).

Outputs of the command below (in --out):
  train_val_192_ir069_full_obs2.npy : (10840, 25, 192, 192) int16, frames 0, 2, ..., 48 (10-min observations)
  test_192_ir069_full.npy           : (2439, 49, 192, 192) int16, all frames
  ir069_full_norm.json              : mean and std of the training events (raw units), u = (x - mean) / std
  ir069_full_index.json             : file, index and event id of every event

    python sevir/convert_ir069.py --src RAW --out data/sevir --n-train 10340 --n-val 500 --n-test 2439 --tag full \\
        --tv-stride 2
RAW contains the folders 2018/ and 2019/ with the ten IR069 files of the public bucket
https://sevir.s3.amazonaws.com/data/ir069/ (45.6 GB).
"""
import argparse
import json
import os
import time

import h5py
import numpy as np

NAMES = ['2018/SEVIR_IR069_RANDOMEVENTS_2018_0101_0430.h5', '2018/SEVIR_IR069_RANDOMEVENTS_2018_0501_0831.h5',
         '2018/SEVIR_IR069_RANDOMEVENTS_2018_0901_1231.h5', '2018/SEVIR_IR069_STORMEVENTS_2018_0101_0630.h5',
         '2018/SEVIR_IR069_STORMEVENTS_2018_0701_1231.h5', '2019/SEVIR_IR069_STORMEVENTS_2019_0101_0630.h5',
         '2019/SEVIR_IR069_RANDOMEVENTS_2019_0101_0430.h5', '2019/SEVIR_IR069_RANDOMEVENTS_2019_0501_0831.h5',
         '2019/SEVIR_IR069_STORMEVENTS_2019_0701_1231.h5', '2019/SEVIR_IR069_RANDOMEVENTS_2019_0901_1231.h5']
NT, N, FILL = 49, 192, -32000

p = argparse.ArgumentParser()
p.add_argument('--src', required=True, help='folder with 2018/ and 2019/ IR069 h5 files')
p.add_argument('--out', default='data')
p.add_argument('--n-train', type=int, default=2000)
p.add_argument('--n-val', type=int, default=150)
p.add_argument('--n-test', type=int, default=500)
p.add_argument('--count-all', action='store_true', help='also count clean events in every file (reads all data)')
p.add_argument('--tag', default='', help='suffix of the output names (empty = the original files)')
p.add_argument('--tv-stride', type=int, default=1,
               help='keep every tv-stride-th frame of the train/val events (2 = 10-min observations); test: all frames')
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
SUF = f'_{a.tag}' if a.tag else ''
TV_SUF = SUF + (f'_obs{a.tv_stride}' if a.tv_stride > 1 else '')


def clean(v):
    return v.shape[-1] >= NT and v[..., :NT].min() > FILL


def convert(names, n_events, tag, suf, stride=1):
    fr = np.arange(0, NT, stride)
    arr = np.lib.format.open_memmap(os.path.join(a.out, f'{tag}_192_ir069{suf}.tmp.npy'), mode='w+', dtype=np.int16,
                                    shape=(n_events, len(fr), N, N))
    index, skipped, t0 = [], 0, time.time()
    for name in names:
        with h5py.File(os.path.join(a.src, name), 'r') as hf:
            key = 'ir069'
            for i in range(hf[key].shape[0]):
                v = hf[key][i]                                     # (192, 192, T) int16
                if not clean(v):
                    skipped += 1
                    continue
                arr[len(index)] = np.transpose(v[..., fr], (2, 0, 1))
                eid = hf['id'][i]
                index.append(dict(file=name, idx=int(i), id=eid.decode() if isinstance(eid, bytes) else str(eid)))
                if len(index) % 200 == 0:
                    print(f'{tag}: {len(index)}/{n_events} ({skipped} skipped, {time.time() - t0:.0f} s)', flush=True)
                if len(index) == n_events:
                    break
        if len(index) == n_events:
            break
    if len(index) < n_events:
        raise SystemExit(f'{tag}: only {len(index)} clean events found')
    arr.flush()
    del arr
    os.replace(os.path.join(a.out, f'{tag}_192_ir069{suf}.tmp.npy'), os.path.join(a.out, f'{tag}_192_ir069{suf}.npy'))
    print(f'{tag}: done, {n_events} events, {skipped} skipped, {time.time() - t0:.0f} s', flush=True)
    return index


meta = dict(n_train=a.n_train, n_val=a.n_val, n_test=a.n_test, frames=NT, tv_stride=a.tv_stride,
            train_val=convert(NAMES[:8], a.n_train + a.n_val, 'train_val', TV_SUF, a.tv_stride),
            test=convert(NAMES[-2:], a.n_test, 'test', SUF))

tv = np.load(os.path.join(a.out, f'train_val_192_ir069{TV_SUF}.npy'), mmap_mode='r')
s1 = s2 = cnt = 0.0
for e in range(a.n_train):
    x = tv[e].astype(np.float64)
    s1, s2, cnt = s1 + x.sum(), s2 + (x ** 2).sum(), cnt + x.size
mean = s1 / cnt
std = float(np.sqrt(s2 / cnt - mean ** 2))
json.dump(dict(mean=mean, std=std, units='0.01 deg C', n_train=a.n_train, tv_stride=a.tv_stride),
          open(os.path.join(a.out, f'ir069{SUF}_norm.json'), 'w'), indent=1)
print(f'training mean {mean / 100:.2f} C, std {std / 100:.2f} C', flush=True)

if a.count_all:
    counts = {}
    for name in NAMES:
        with h5py.File(os.path.join(a.src, name), 'r') as hf:
            n, c = hf['ir069'].shape[0], 0
            for i in range(n):
                c += int(clean(hf['ir069'][i]))
            counts[name] = dict(events=int(n), clean=c)
            print(f'{name}: {n} events, {c} clean', flush=True)
    meta['counts'] = counts
json.dump(meta, open(os.path.join(a.out, f'ir069{SUF}_index.json'), 'w'), indent=1)
print('saved', a.out, flush=True)
