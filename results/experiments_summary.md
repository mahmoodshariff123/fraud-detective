| Level | Detector | Banks | Precision | Recall | Avg. precision | Innocents accused per bank | Cost per bank |
|---|---|---|---|---|---|---|---|
| easy | Isolation Forest | 10 | 60% ± 0% | 100% ± 0% | 76% ± 7% | 2.0 | $0.00 |
| easy | Autoencoder | 10 | 58% ± 6% | 97% ± 10% | 75% ± 20% | 2.1 | $0.00 |
| hard | Isolation Forest | 10 | 58% ± 6% | 97% ± 10% | 84% ± 12% | 2.1 | $0.00 |
| hard | Autoencoder | 10 | 8% ± 10% | 13% ± 16% | 25% ± 11% | 4.6 | $0.00 |

Innocent customers wrongly accused, by kind (total over all banks):

- easy, Isolation Forest: traveller 20
- easy, Autoencoder: traveller 20, normal customer 1
- hard, Isolation Forest: traveller 11, big_payer 7, night_owl 3
- hard, Autoencoder: new_device 21, big_payer 14, night_owl 10, traveller 1
