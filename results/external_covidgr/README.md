# Per-image COVIDGR-1.0 predictions of the trained models

`covidgr_predictions.csv`: one row per model and COVIDGR image (92 models x 852 images).

| Column | Meaning |
|---|---|
| run | model name, <backbone>_<guidance>_<input>[_tag]_s<seed>; raddino_probe_full / _crop are the frozen RAD-DINO linear probes; _pdisj are the patient-disjoint models; _cos_s0 is the cosine-schedule check |
| image_id | COVIDGR-1.0 file name without the .jpg extension |
| p_COVID-19, p_Non-COVID, p_Normal | softmax class probabilities (6 significant digits) |

No COVIDGR images or labels are included. To regenerate the external tables, download COVIDGR-1.0 from its authors (https://github.com/ari-dasci/OD-covidgr), take the label of each image from its folder (P = COVID-19 positive, N = negative), join on image_id, and score p_COVID-19 against that label (COVID-19 versus rest AUC). The analysis scripts are in results/revision3.
