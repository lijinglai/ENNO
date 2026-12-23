# KoopmanLab (reduced copy)

Source: <https://github.com/Koopman-Laboratory/KoopmanLab>, licence GPL-3.0 (`LICENSE` in this folder).

Used for the KNO baselines. `models/kno.py` and `utils.py` are unchanged. `model.py` keeps the class `koopman` and drops
the vision-transformer variant `koopman_vit`; `__init__.py` and `models/__init__.py` import only what is left. The data
loaders and the ViT model of the original package are not included.

Note: importing `models/kno.py` calls `torch.manual_seed(0)`; the scripts here set their own seed afterwards.
