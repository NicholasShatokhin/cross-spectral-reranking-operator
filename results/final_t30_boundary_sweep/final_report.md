# Calibrated T30 boundary sweep

Completeness gate: all paper-run methods have 10 repeats per condition.

|   target_t30_s |   measured_t30_s |   nominal_rt60_s |   rir_order | method_label                  |   repeats |   f1_5_mean |   f1_5_ci95_low |   f1_5_ci95_high |   matched_mae_deg_mean |   pmae5_deg_mean |
|---------------:|-----------------:|-----------------:|------------:|:------------------------------|----------:|------------:|----------------:|-----------------:|-----------------------:|-----------------:|
|          0     |         0        |             0    |           0 | CNN + cross-spectral operator |        10 |    0.921792 |        0.918911 |         0.924672 |                7.76164 |          7.53674 |
|          0     |         0        |             0    |           0 | CNN-plain                     |        10 |    0.860497 |        0.857174 |         0.863819 |                6.52773 |         18.1563  |
|          0     |         0        |             0    |           0 | SRP + cross-spectral operator |        10 |    0.9194   |        0.917252 |         0.921548 |                7.17181 |          7.74762 |
|          0     |         0        |             0    |           0 | SRP-PHAT                      |        10 |    0.869546 |        0.867342 |         0.87175  |               11.1314  |         12.4643  |
|          0     |         0        |             0    |           0 | SRP×consistency               |        10 |    0.889537 |        0.887412 |         0.891663 |                4.61309 |         15.0535  |
|          0     |         0        |             0    |           0 | consistency-only              |        10 |    0.920007 |        0.918261 |         0.921752 |                6.83253 |          8.04334 |
|          0.1   |         0.101544 |             0.15 |           3 | CNN + cross-spectral operator |        10 |    0.807158 |        0.803763 |         0.810553 |               17.7536  |         18.3884  |
|          0.1   |         0.101544 |             0.15 |           3 | CNN-plain                     |        10 |    0.739627 |        0.736864 |         0.74239  |               14.83    |         30.3555  |
|          0.1   |         0.101544 |             0.15 |           3 | SRP + cross-spectral operator |        10 |    0.802633 |        0.799332 |         0.805935 |               17.0631  |         18.7728  |
|          0.1   |         0.101544 |             0.15 |           3 | SRP-PHAT                      |        10 |    0.741974 |        0.73964  |         0.744308 |               20.6659  |         24.578   |
|          0.1   |         0.101544 |             0.15 |           3 | SRP×consistency               |        10 |    0.768977 |        0.76772  |         0.770234 |               16.5485  |         24.2445  |
|          0.1   |         0.101544 |             0.15 |           3 | consistency-only              |        10 |    0.775736 |        0.774053 |         0.77742  |               18.435   |         21.4363  |
|          0.15  |         0.146334 |             0.18 |           5 | CNN + cross-spectral operator |        10 |    0.719208 |        0.716597 |         0.721819 |               23.5343  |         26.2592  |
|          0.15  |         0.146334 |             0.18 |           5 | CNN-plain                     |        10 |    0.690372 |        0.686672 |         0.694073 |               18.3347  |         34.5862  |
|          0.15  |         0.146334 |             0.18 |           5 | SRP + cross-spectral operator |        10 |    0.711133 |        0.708455 |         0.713812 |               22.5014  |         26.9642  |
|          0.15  |         0.146334 |             0.18 |           5 | SRP-PHAT                      |        10 |    0.689881 |        0.687396 |         0.692367 |               24.1975  |         29.1671  |
|          0.15  |         0.146334 |             0.18 |           5 | SRP×consistency               |        10 |    0.70572  |        0.703787 |         0.707653 |               21.7703  |         29.0603  |
|          0.15  |         0.146334 |             0.18 |           5 | consistency-only              |        10 |    0.706567 |        0.704323 |         0.708811 |               22.6871  |         28.0854  |
|          0.175 |         0.174105 |             0.2  |           4 | CNN + cross-spectral operator |        10 |    0.657483 |        0.654576 |         0.660391 |               27.2206  |         31.7745  |
|          0.175 |         0.174105 |             0.2  |           4 | CNN-plain                     |        10 |    0.655386 |        0.652168 |         0.658604 |               20.8638  |         37.2598  |
|          0.175 |         0.174105 |             0.2  |           4 | SRP + cross-spectral operator |        10 |    0.647342 |        0.644856 |         0.649827 |               26.2862  |         32.6565  |
|          0.175 |         0.174105 |             0.2  |           4 | SRP-PHAT                      |        10 |    0.65143  |        0.648009 |         0.65485  |               26.6697  |         32.442   |
|          0.175 |         0.174105 |             0.2  |           4 | SRP×consistency               |        10 |    0.660155 |        0.657797 |         0.662514 |               25.1457  |         32.6892  |
|          0.175 |         0.174105 |             0.2  |           4 | consistency-only              |        10 |    0.658653 |        0.657207 |         0.660099 |               25.7859  |         32.2923  |
|          0.2   |         0.200362 |             0.22 |           4 | CNN + cross-spectral operator |        10 |    0.600192 |        0.596829 |         0.603554 |               30.4553  |         36.8793  |
|          0.2   |         0.200362 |             0.22 |           4 | CNN-plain                     |        10 |    0.619786 |        0.616524 |         0.623049 |               23.561   |         39.8032  |
|          0.2   |         0.200362 |             0.22 |           4 | SRP + cross-spectral operator |        10 |    0.589775 |        0.586051 |         0.593499 |               29.5296  |         37.7855  |
|          0.2   |         0.200362 |             0.22 |           4 | SRP-PHAT                      |        10 |    0.611515 |        0.60863  |         0.614401 |               29.0906  |         35.9318  |
|          0.2   |         0.200362 |             0.22 |           4 | SRP×consistency               |        10 |    0.614044 |        0.612231 |         0.615856 |               27.9265  |         36.6291  |
|          0.2   |         0.200362 |             0.22 |           4 | consistency-only              |        10 |    0.611552 |        0.609675 |         0.613429 |               28.3643  |         36.5742  |
|          0.225 |         0.223432 |             0.24 |           4 | CNN + cross-spectral operator |        10 |    0.549158 |        0.545417 |         0.552899 |               33.1539  |         41.4263  |
|          0.225 |         0.223432 |             0.24 |           4 | CNN-plain                     |        10 |    0.584874 |        0.581805 |         0.587942 |               26.4711  |         42.2195  |
|          0.225 |         0.223432 |             0.24 |           4 | SRP + cross-spectral operator |        10 |    0.540575 |        0.537537 |         0.543613 |               32.2493  |         42.1708  |
|          0.225 |         0.223432 |             0.24 |           4 | SRP-PHAT                      |        10 |    0.572138 |        0.570104 |         0.574171 |               31.3733  |         39.386   |
|          0.225 |         0.223432 |             0.24 |           4 | SRP×consistency               |        10 |    0.571444 |        0.569463 |         0.573425 |               30.852   |         39.9995  |
|          0.225 |         0.223432 |             0.24 |           4 | consistency-only              |        10 |    0.56805  |        0.565938 |         0.570162 |               30.995   |         40.3339  |
|          0.3   |         0.296409 |             0.3  |           5 | CNN + cross-spectral operator |        10 |    0.438067 |        0.435771 |         0.440362 |               39.0714  |         51.3098  |
|          0.3   |         0.296409 |             0.3  |           5 | CNN-plain                     |        10 |    0.490445 |        0.487863 |         0.493027 |               33.8282  |         48.716   |
|          0.3   |         0.296409 |             0.3  |           5 | SRP + cross-spectral operator |        10 |    0.43015  |        0.425636 |         0.434664 |               38.1489  |         51.9943  |
|          0.3   |         0.296409 |             0.3  |           5 | SRP-PHAT                      |        10 |    0.468195 |        0.465914 |         0.470476 |               36.944   |         48.5945  |
|          0.3   |         0.296409 |             0.3  |           5 | SRP×consistency               |        10 |    0.462055 |        0.459643 |         0.464467 |               36.6609  |         49.5964  |
|          0.3   |         0.296409 |             0.3  |           5 | consistency-only              |        10 |    0.458213 |        0.456082 |         0.460343 |               36.9858  |         49.8816  |

## Primary paired differences (target − reference)

| condition_tag   |   measured_t30_s | comparison             | target                              | reference     | metric          |   repeats |   mean_difference |     ci95_low |     ci95_high | significant   |
|:----------------|-----------------:|:-----------------------|:------------------------------------|:--------------|:----------------|----------:|------------------:|-------------:|--------------:|:--------------|
| t30_0.000       |         0        | operator gain over CNN | cnn_srp_plain_cross_spectral_rerank | cnn_srp_plain | f1_5            |        10 |        0.0612949  |   0.0579177  |   0.0646721   | True          |
| t30_0.000       |         0        | operator gain over CNN | cnn_srp_plain_cross_spectral_rerank | cnn_srp_plain | matched_mae_deg |        10 |        1.23391    |   0.822963   |   1.64486     | True          |
| t30_0.000       |         0        | operator gain over CNN | cnn_srp_plain_cross_spectral_rerank | cnn_srp_plain | pmae5_deg       |        10 |      -10.6196     | -11.1035     | -10.1357      | True          |
| t30_0.000       |         0        | operator gain over SRP | srp_cross_spectral_rerank           | srp_phat_fair | f1_5            |        10 |        0.0498537  |   0.0469474  |   0.05276     | True          |
| t30_0.000       |         0        | operator gain over SRP | srp_cross_spectral_rerank           | srp_phat_fair | matched_mae_deg |        10 |       -3.95958    |  -4.31872    |  -3.60045     | True          |
| t30_0.000       |         0        | operator gain over SRP | srp_cross_spectral_rerank           | srp_phat_fair | pmae5_deg       |        10 |       -4.71672    |  -4.9507     |  -4.48274     | True          |
| t30_0.100       |         0.101544 | operator gain over CNN | cnn_srp_plain_cross_spectral_rerank | cnn_srp_plain | f1_5            |        10 |        0.0675313  |   0.0628465  |   0.0722161   | True          |
| t30_0.100       |         0.101544 | operator gain over CNN | cnn_srp_plain_cross_spectral_rerank | cnn_srp_plain | matched_mae_deg |        10 |        2.92362    |   2.42338    |   3.42385     | True          |
| t30_0.100       |         0.101544 | operator gain over CNN | cnn_srp_plain_cross_spectral_rerank | cnn_srp_plain | pmae5_deg       |        10 |      -11.9671     | -12.4348     | -11.4994      | True          |
| t30_0.100       |         0.101544 | operator gain over SRP | srp_cross_spectral_rerank           | srp_phat_fair | f1_5            |        10 |        0.0606592  |   0.0564409  |   0.0648776   | True          |
| t30_0.100       |         0.101544 | operator gain over SRP | srp_cross_spectral_rerank           | srp_phat_fair | matched_mae_deg |        10 |       -3.6028     |  -4.14455    |  -3.06104     | True          |
| t30_0.100       |         0.101544 | operator gain over SRP | srp_cross_spectral_rerank           | srp_phat_fair | pmae5_deg       |        10 |       -5.80513    |  -6.35718    |  -5.25308     | True          |
| t30_0.150       |         0.146334 | operator gain over CNN | cnn_srp_plain_cross_spectral_rerank | cnn_srp_plain | f1_5            |        10 |        0.028836   |   0.0244434  |   0.0332285   | True          |
| t30_0.150       |         0.146334 | operator gain over CNN | cnn_srp_plain_cross_spectral_rerank | cnn_srp_plain | matched_mae_deg |        10 |        5.19959    |   4.55583    |   5.84334     | True          |
| t30_0.150       |         0.146334 | operator gain over CNN | cnn_srp_plain_cross_spectral_rerank | cnn_srp_plain | pmae5_deg       |        10 |       -8.32699    |  -8.85752    |  -7.79645     | True          |
| t30_0.150       |         0.146334 | operator gain over SRP | srp_cross_spectral_rerank           | srp_phat_fair | f1_5            |        10 |        0.021252   |   0.016848   |   0.0256559   | True          |
| t30_0.150       |         0.146334 | operator gain over SRP | srp_cross_spectral_rerank           | srp_phat_fair | matched_mae_deg |        10 |       -1.69612    |  -2.07356    |  -1.31867     | True          |
| t30_0.150       |         0.146334 | operator gain over SRP | srp_cross_spectral_rerank           | srp_phat_fair | pmae5_deg       |        10 |       -2.20287    |  -2.70981    |  -1.69593     | True          |
| t30_0.175       |         0.174105 | operator gain over CNN | cnn_srp_plain_cross_spectral_rerank | cnn_srp_plain | f1_5            |        10 |        0.00209756 |  -0.00106332 |   0.00525845  | False         |
| t30_0.175       |         0.174105 | operator gain over CNN | cnn_srp_plain_cross_spectral_rerank | cnn_srp_plain | matched_mae_deg |        10 |        6.35683    |   5.83835    |   6.87531     | True          |
| t30_0.175       |         0.174105 | operator gain over CNN | cnn_srp_plain_cross_spectral_rerank | cnn_srp_plain | pmae5_deg       |        10 |       -5.48534    |  -5.87146    |  -5.09923     | True          |
| t30_0.175       |         0.174105 | operator gain over SRP | srp_cross_spectral_rerank           | srp_phat_fair | f1_5            |        10 |       -0.00408808 |  -0.00852242 |   0.000346264 | False         |
| t30_0.175       |         0.174105 | operator gain over SRP | srp_cross_spectral_rerank           | srp_phat_fair | matched_mae_deg |        10 |       -0.383463   |  -0.830278   |   0.0633523   | False         |
| t30_0.175       |         0.174105 | operator gain over SRP | srp_cross_spectral_rerank           | srp_phat_fair | pmae5_deg       |        10 |        0.214513   |  -0.202489   |   0.631516    | False         |
| t30_0.200       |         0.200362 | operator gain over CNN | cnn_srp_plain_cross_spectral_rerank | cnn_srp_plain | f1_5            |        10 |       -0.0195946  |  -0.0218997  |  -0.0172896   | True          |
| t30_0.200       |         0.200362 | operator gain over CNN | cnn_srp_plain_cross_spectral_rerank | cnn_srp_plain | matched_mae_deg |        10 |        6.8943     |   6.36022    |   7.42839     | True          |
| t30_0.200       |         0.200362 | operator gain over CNN | cnn_srp_plain_cross_spectral_rerank | cnn_srp_plain | pmae5_deg       |        10 |       -2.92383    |  -3.39643    |  -2.45124     | True          |
| t30_0.200       |         0.200362 | operator gain over SRP | srp_cross_spectral_rerank           | srp_phat_fair | f1_5            |        10 |       -0.0217405  |  -0.0260874  |  -0.0173935   | True          |
| t30_0.200       |         0.200362 | operator gain over SRP | srp_cross_spectral_rerank           | srp_phat_fair | matched_mae_deg |        10 |        0.438929   |   0.0299202  |   0.847939    | True          |
| t30_0.200       |         0.200362 | operator gain over SRP | srp_cross_spectral_rerank           | srp_phat_fair | pmae5_deg       |        10 |        1.85377    |   1.43248    |   2.27505     | True          |
| t30_0.225       |         0.223432 | operator gain over CNN | cnn_srp_plain_cross_spectral_rerank | cnn_srp_plain | f1_5            |        10 |       -0.0357153  |  -0.0378296  |  -0.0336011   | True          |
| t30_0.225       |         0.223432 | operator gain over CNN | cnn_srp_plain_cross_spectral_rerank | cnn_srp_plain | matched_mae_deg |        10 |        6.68284    |   6.14822    |   7.21745     | True          |
| t30_0.225       |         0.223432 | operator gain over CNN | cnn_srp_plain_cross_spectral_rerank | cnn_srp_plain | pmae5_deg       |        10 |       -0.793213   |  -1.23538    |  -0.351046    | True          |
| t30_0.225       |         0.223432 | operator gain over SRP | srp_cross_spectral_rerank           | srp_phat_fair | f1_5            |        10 |       -0.0315625  |  -0.0346289  |  -0.0284962   | True          |
| t30_0.225       |         0.223432 | operator gain over SRP | srp_cross_spectral_rerank           | srp_phat_fair | matched_mae_deg |        10 |        0.875958   |   0.526199   |   1.22572     | True          |
| t30_0.225       |         0.223432 | operator gain over SRP | srp_cross_spectral_rerank           | srp_phat_fair | pmae5_deg       |        10 |        2.7848     |   2.48152    |   3.08809     | True          |
| t30_0.300       |         0.296409 | operator gain over CNN | cnn_srp_plain_cross_spectral_rerank | cnn_srp_plain | f1_5            |        10 |       -0.0523784  |  -0.0536512  |  -0.0511057   | True          |
| t30_0.300       |         0.296409 | operator gain over CNN | cnn_srp_plain_cross_spectral_rerank | cnn_srp_plain | matched_mae_deg |        10 |        5.24328    |   4.79103    |   5.69554     | True          |
| t30_0.300       |         0.296409 | operator gain over CNN | cnn_srp_plain_cross_spectral_rerank | cnn_srp_plain | pmae5_deg       |        10 |        2.59375    |   2.27873    |   2.90878     | True          |
| t30_0.300       |         0.296409 | operator gain over SRP | srp_cross_spectral_rerank           | srp_phat_fair | f1_5            |        10 |       -0.0380452  |  -0.0416464  |  -0.034444    | True          |
| t30_0.300       |         0.296409 | operator gain over SRP | srp_cross_spectral_rerank           | srp_phat_fair | matched_mae_deg |        10 |        1.20488    |   0.751701   |   1.65806     | True          |
| t30_0.300       |         0.296409 | operator gain over SRP | srp_cross_spectral_rerank           | srp_phat_fair | pmae5_deg       |        10 |        3.39973    |   3.07574    |   3.72373     | True          |

For precision/recall/F1, positive differences are better. For MAE metrics, negative differences are better.