# Data

Every dataset is a folder `<GGTH_DATA>/<name>/` with `prepared.npz` and `meta.json`. `prepared.npz` holds the Boolean inputs (`Btr`, `Bva`, `Bte`, uint8) and
the labels (`ytr`, `yva`, `yte`, int64) of the training, validation and test parts. The datasets are not part of this repository.

| Name | Dataset | Bits | Classes | Train / validation / test | Preparation |
|---|---|---|---|---|---|
| `wos` | WOS-46985 | 2000 | 133 | 33,829 / 3,759 / 9,397 | `data_prep/prep_wos_alerce.py` |
| `alerce` | ALeRCE labeled set | 1172 | 15 | 88,916 / 9,880 / 24,700 | `data_prep/prep_wos_alerce.py` |
| `r52` | Reuters-21578, R52 | 2000 | 52 | see `meta.json` | `data_prep/prep_text.py` |
| `sector`, `rcv1`, `news20` | LIBSVM multiclass collection | 2000 | 105, 51, 20 | see `meta.json` | `data_prep/prep_text.py` |
| `k49` | Kuzushiji-49 | 784 | 49 | 209,128 / 23,237 / 38,547 | `data_prep/prep_image.py` |
| `gtsrb` | GTSRB traffic signs | 1024 | 43 | 35,219 / 3,990 / 12,630 | `data_prep/prep_gtsrb.py` |

## WOS and ALeRCE

```bash
python data_prep/prep_wos_alerce.py wos <wos_dir>
python data_prep/prep_wos_alerce.py alerce <alerce_dir>
```

- **WOS:** Web of Science WOS-46985 (Kowsari et al., ICMLA 2017), [Mendeley Data](https://doi.org/10.17632/9rw3vkcfy4.6), CC BY 4.0. `<wos_dir>` holds the files
  `X.txt`, `YL1.txt` and `YL2.txt` of the folder `WOS46985`. Binary bag of words, the 2000 most frequent words of the training part, English stop words removed.
- **ALeRCE:** labeled set of the light curve classifier (Sánchez-Sáez et al., AJ 2021), [Zenodo](https://doi.org/10.5281/zenodo.4279623), CC BY 4.0. `<alerce_dir>` holds
  the extracted files `features_for_lc_classifier_20200609.csv` and `labeled_set_lc_classifier_SanchezSaez_2020.csv`. Thermometer code over seven quantile levels, and
  bits for missing values.

Both use stratified splits, 20 % for the test, then 10 % of the rest for validation (seed 0). The script compares the SHA-256 of its result with the data of the paper.

## R52, Sector, RCV1 and 20NG

```bash
python data_prep/prep_text.py <dl_dir> <raw_dir> r52 sector rcv1 news20
```

`<raw_dir>` holds the extracted NLTK corpora `reuters/` and `stopwords/`, from
[reuters.zip](https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/reuters.zip) and
[stopwords.zip](https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/stopwords.zip). `<dl_dir>` holds the files of the
[LIBSVM multiclass collection](https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass.html) in one folder. With all downloads in `<dl_dir>`,
`(cd <dl_dir> && sha256sum -c <repository>/data_prep/SHA256SUMS_text)` checks them.

## Kuzushiji-49

```bash
python data_prep/prep_image.py <dl_dir>
```

`<dl_dir>` holds the four files `k49-{train,test}-{imgs,labels}.npz` of https://github.com/rois-codh/kmnist (Clanuwat et al., arXiv:1812.01718, CC BY-SA 4.0). One bit per pixel.

## GTSRB

```bash
python data_prep/prep_gtsrb.py <dl_dir>
```

`<dl_dir>` holds `GTSRB_Final_Training_Images.zip`, `GTSRB_Final_Test_Images.zip` and `GTSRB_Final_Test_GT.zip` of the German Traffic Sign Recognition Benchmark
(Stallkamp et al., Neural Networks 32 (2012) 323-332, https://benchmark.ini.rub.de/). One bit per pixel of the 32 x 32 gray image. The validation part holds complete tracks.

## FPTM

`python fptm/export_bin.py <names>` writes the raw binaries of the Julia driver to `GGTH_BIN` (default `data/bin/`).
