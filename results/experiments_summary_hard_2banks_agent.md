| Level | Detector | Banks | Precision | Recall | Avg. precision | Innocents accused per bank | Cost per bank |
|---|---|---|---|---|---|---|---|
| hard | Isolation Forest | 2 | 60% ± 0% | 100% ± 0% | 88% ± 12% | 2.0 | $0.00 |
| hard | Autoencoder | 2 | 0% ± 0% | 0% ± 0% | 18% ± 2% | 5.0 | $0.00 |
| hard | Isolation Forest + Claude agent | 2 | 100% ± 0% | 100% ± 0% | n/a | 0.0 | $0.67 |

Innocent customers wrongly accused, by kind (total over all banks):

- hard, Isolation Forest: traveller 2, night_owl 1, big_payer 1
- hard, Autoencoder: new_device 5, night_owl 4, big_payer 1
- hard, Isolation Forest + Claude agent: none
