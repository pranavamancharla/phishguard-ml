# Data

This folder is filled by `python -m src.data_preprocessing`. Everything except this file is ignored by Git.

| Path | Content |
|---|---|
| `raw/` | Original dataset files, checked against SHA-256 hashes |
| `processed/train.csv`, `test.csv` | URL, label (1 = phishing), domain and features |

> ⚠️ The files contain **real phishing URLs**. Treat them as text and never open them. Antivirus software may warn about these files.

## Source and licence

**DEPHIDES, small_dataset** by O. K. Sahingoz, E. Buber and E. Kugu, IEEE Access 12 (2024), [doi:10.1109/ACCESS.2024.3352629](https://doi.org/10.1109/ACCESS.2024.3352629). Downloaded from [the authors' repository](https://github.com/ebubekirbbr/dephides) at a fixed commit. MIT licence, Copyright (c) 2023 ebubekirbbr.

`src/experiments.py` also downloads the dataset of [Sahingoz et al. (2019)](https://doi.org/10.1016/j.eswa.2018.09.029) from [its repository](https://github.com/ebubekirbbr/pdd). That repository states **no licence**, so do not redistribute the file.

## Cleaning

| Step | Rows |
|---|---|
| Raw lines | 520,288 |
| Missing or unlabelled | −3 |
| Not usable as a URL | −2 |
| Same URL with both labels | 0 |
| Duplicates (ignoring `http(s)://`, `www.` and a final `/`) | −1,775 |
| **Clean** | **518,508** |

## Why not UCI PhiUSIIL?

It is the best-known choice, but [a published audit](https://thesai.org/Downloads/Volume17No11/Paper_97-Does_Phishing_Detection_Transfer_A_Cross_Dataset_Audit.pdf) found that after cleaning, every legitimate URL in it starts with `https://www.` and has no path. A model can score almost perfectly by checking the format, and learn nothing about phishing.
