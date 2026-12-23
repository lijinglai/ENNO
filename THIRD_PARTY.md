# Third-party code

| Part | Source | Licence | Changes |
|---|---|---|---|
| `third_party/koopmanlab/` | KoopmanLab, <https://github.com/Koopman-Laboratory/KoopmanLab> | GPL-3.0 (`third_party/koopmanlab/LICENSE`) | reduced copy, see the README in the folder |
| `third_party/due/` | DUE, <https://github.com/AI4Equations/due> | LGPL-2.1 (`third_party/due/LICENSE`) | reduced copy, see the README in the folder |
| `third_party/convlstm.py` | MTLCC-pytorch, <https://github.com/TUM-LMF/MTLCC-pytorch> | MIT (below) | only the class `ConvLSTMCell`, unchanged |

Installed as packages: APEBench, Exponax, trainax and pdequinox (MIT), JAX, Optax and Equinox (Apache-2.0), PyTorch, NumPy,
SciPy and pysteps (BSD), Matplotlib.

The TI-DeepONet and NOMAD baselines are our own PyTorch implementations, following the networks and training settings of the
authors; E-WSINDy is our own implementation of the published method.

## Licence of `third_party/convlstm.py`

MIT License

Copyright (c) 2019 Marc Rußwurm

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation
files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy,
modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software
is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES
OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE
LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR
IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
