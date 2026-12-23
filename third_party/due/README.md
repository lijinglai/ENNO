# DUE: Deep Unknown Equations (reduced copy)

Source: <https://github.com/AI4Equations/due>, licence LGPL-2.1 (`LICENSE` in this folder).

Used for the two-dimensional FNO and OSG-FNO baselines (`osg_fno2d`). `networks/fno.py`, `networks/nn.py` and `utils.py` are
unchanged; the two `__init__.py` files import only these modules, the rest of the package is not included.

Note: importing `networks/fno.py` calls `torch.manual_seed(0)`; the scripts here set their own seed afterwards.
