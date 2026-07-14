# Data

Four datasets (Iris, Wine, Breast Cancer Wisconsin, Digits) come from
`scikit-learn` and need no download.

The other seven are the original UCI releases and are **not bundled** in
this repository (too large for a code repo, and simplest to keep the repo
pointing at the canonical source). Download each one from its UCI page
below and place the files under `data/raw/<name>/` exactly as they come out
of the official archive, matching the layout shown.

| Dataset | UCI page | Expected files |
|---|---|---|
| Adult | https://archive.ics.uci.edu/dataset/2/adult | `data/raw/adult/adult.data`, `data/raw/adult/adult.test` |
| Bank Marketing | https://archive.ics.uci.edu/dataset/222/bank-marketing | `data/raw/bank_marketing/bank-additional/bank-additional-full.csv` (from the `bank-additional.zip` inside the download) |
| Skin Segmentation | https://archive.ics.uci.edu/dataset/229/skin+segmentation | `data/raw/skin_segmentation/Skin_NonSkin.txt` |
| SGEMM GPU Kernel Performance | https://archive.ics.uci.edu/dataset/440/sgemm+gpu+kernel+performance | `data/raw/sgemm_gpu/sgemm_product.csv` |
| Census-Income (KDD) | https://archive.ics.uci.edu/dataset/117/census-income-kdd | `data/raw/census_income_kdd/census-income.data`, `data/raw/census_income_kdd/census-income.test` (from `census.tar.gz`) |
| Appliances Energy Prediction | https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction | `data/raw/appliances_energy/energydata_complete.csv` |
| Online Video Characteristics and Transcoding Time | https://archive.ics.uci.edu/dataset/335/online+video+characteristics+and+transcoding+time+dataset | `data/raw/video_transcoding/transcoding_mesurment.tsv` |

After downloading, `data/raw/` should look like:

```
data/raw/
├── adult/
│   ├── adult.data
│   └── adult.test
├── bank_marketing/
│   └── bank-additional/
│       └── bank-additional-full.csv
├── skin_segmentation/
│   └── Skin_NonSkin.txt
├── sgemm_gpu/
│   └── sgemm_product.csv
├── census_income_kdd/
│   ├── census-income.data
│   └── census-income.test
├── appliances_energy/
│   └── energydata_complete.csv
└── video_transcoding/
    └── transcoding_mesurment.tsv
```

If you'd rather keep the data elsewhere, set the `TAYLOR_DATA_ROOT`
environment variable to point at your own `raw/`-equivalent directory
instead of editing the loader code.

Run `python -m src.data.uci_datasets` (or `python src/data/uci_datasets.py`)
after downloading to sanity-check that all seven load with the shapes
reported in the paper (Table I):

```
adult                n=  8000 d= 15
bank_marketing       n=  8000 d= 15
skin_segmentation    n=  8000 d=  3
sgemm_gpu            n=  8000 d= 14
census_income_kdd    n=  8000 d= 20
appliances_energy    n=  8000 d= 27
video_transcoding    n=  8000 d= 24
```
