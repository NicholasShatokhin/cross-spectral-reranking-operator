# Anechoic SNR sweep

Completeness gate: all paper-run methods have 10 repeats per condition.

|   snr_db | method_label                  |   repeats |   f1_5_mean |   f1_5_ci95_low |   f1_5_ci95_high |   matched_mae_deg_mean |   pmae5_deg_mean |
|---------:|:------------------------------|----------:|------------:|----------------:|-----------------:|-----------------------:|-----------------:|
|      -10 | CNN + cross-spectral operator |        10 |    0.220933 |        0.218053 |         0.223813 |               49.1156  |         70.648   |
|      -10 | CNN-plain                     |        10 |    0.191028 |        0.188505 |         0.193552 |               51.6053  |         73.3284  |
|      -10 | SRP + cross-spectral operator |        10 |    0.212717 |        0.209832 |         0.215601 |               49.2532  |         71.3516  |
|      -10 | SRP-PHAT                      |        10 |    0.163224 |        0.161016 |         0.165431 |               53.0922  |         75.7033  |
|      -10 | SRP×consistency               |        10 |    0.160781 |        0.158971 |         0.162591 |               53.27    |         75.9231  |
|      -10 | consistency-only              |        10 |    0.16037  |        0.158538 |         0.162201 |               53.2847  |         75.9553  |
|       -5 | CNN + cross-spectral operator |        10 |    0.355783 |        0.352396 |         0.359171 |               42.4182  |         58.7816  |
|       -5 | CNN-plain                     |        10 |    0.289908 |        0.286613 |         0.293203 |               46.1551  |         64.7013  |
|       -5 | SRP + cross-spectral operator |        10 |    0.345767 |        0.344199 |         0.347334 |               43.0562  |         59.5905  |
|       -5 | SRP-PHAT                      |        10 |    0.242036 |        0.239041 |         0.24503  |               49.118   |         68.7324  |
|       -5 | SRP×consistency               |        10 |    0.23994  |        0.237278 |         0.242603 |               49.1453  |         68.9507  |
|       -5 | consistency-only              |        10 |    0.237937 |        0.235307 |         0.240567 |               49.2173  |         69.1271  |
|        0 | CNN + cross-spectral operator |        10 |    0.55415  |        0.550828 |         0.557472 |               32.4012  |         41.2038  |
|        0 | CNN-plain                     |        10 |    0.458049 |        0.45455  |         0.461548 |               37.388   |         50.3619  |
|        0 | SRP + cross-spectral operator |        10 |    0.561225 |        0.558894 |         0.563556 |               32.4368  |         40.3445  |
|        0 | SRP-PHAT                      |        10 |    0.409355 |        0.406545 |         0.412164 |               40.8082  |         53.9295  |
|        0 | SRP×consistency               |        10 |    0.404872 |        0.4022   |         0.407545 |               40.579   |         54.5031  |
|        0 | consistency-only              |        10 |    0.40153  |        0.398467 |         0.404592 |               40.7419  |         54.747   |
|        5 | CNN + cross-spectral operator |        10 |    0.785583 |        0.782513 |         0.788654 |               18.4921  |         20.3299  |
|        5 | CNN-plain                     |        10 |    0.710633 |        0.707002 |         0.714263 |               21.5735  |         29.1308  |
|        5 | SRP + cross-spectral operator |        10 |    0.811242 |        0.808326 |         0.814157 |               16.0508  |         17.7393  |
|        5 | SRP-PHAT                      |        10 |    0.691053 |        0.687822 |         0.694283 |               23.7433  |         29.2479  |
|        5 | SRP×consistency               |        10 |    0.702195 |        0.698688 |         0.705702 |               22.9664  |         28.2348  |
|        5 | consistency-only              |        10 |    0.701555 |        0.698096 |         0.705014 |               22.8682  |         28.4669  |
|       10 | CNN + cross-spectral operator |        10 |    0.897775 |        0.89476  |         0.90079  |               10.1633  |          9.99196 |
|       10 | CNN-plain                     |        10 |    0.868949 |        0.865952 |         0.871946 |                9.65127 |         14.8498  |
|       10 | SRP + cross-spectral operator |        10 |    0.916942 |        0.915041 |         0.918843 |                7.60598 |          8.06701 |
|       10 | SRP-PHAT                      |        10 |    0.868598 |        0.866488 |         0.870708 |               10.9018  |         13.0134  |
|       10 | SRP×consistency               |        10 |    0.907148 |        0.905754 |         0.908542 |                6.76604 |         10.4954  |
|       10 | consistency-only              |        10 |    0.918089 |        0.916766 |         0.919411 |                7.02793 |          8.36722 |
|       20 | CNN + cross-spectral operator |        10 |    0.931458 |        0.929082 |         0.933834 |                6.98752 |          6.88319 |
|       20 | CNN-plain                     |        10 |    0.933607 |        0.931946 |         0.935269 |                4.25029 |          8.63231 |
|       20 | SRP + cross-spectral operator |        10 |    0.945408 |        0.943926 |         0.946891 |                5.08018 |          5.44913 |
|       20 | SRP-PHAT                      |        10 |    0.930238 |        0.928491 |         0.931984 |                5.7742  |          7.28528 |
|       20 | SRP×consistency               |        10 |    0.959805 |        0.95919  |         0.960421 |                1.48698 |          6.55444 |
|       20 | consistency-only              |        10 |    0.985936 |        0.985121 |         0.986751 |                1.60651 |          1.8966  |
|       30 | CNN + cross-spectral operator |        10 |    0.934308 |        0.932094 |         0.936523 |                6.64056 |          6.63519 |
|       30 | CNN-plain                     |        10 |    0.940627 |        0.938967 |         0.942286 |                3.80888 |          7.81471 |
|       30 | SRP + cross-spectral operator |        10 |    0.948075 |        0.946411 |         0.949739 |                4.88413 |          5.2067  |
|       30 | SRP-PHAT                      |        10 |    0.936516 |        0.935058 |         0.937973 |                5.21794 |          6.77386 |
|       30 | SRP×consistency               |        10 |    0.962975 |        0.962432 |         0.963519 |                1.22886 |          6.27924 |
|       30 | consistency-only              |        10 |    0.989914 |        0.989288 |         0.99054  |                1.25486 |          1.54282 |

## Primary paired differences (target − reference)

| condition_tag   |   snr_db | comparison             | target                              | reference     | metric          |   repeats |   mean_difference |     ci95_low |     ci95_high | significant   |
|:----------------|---------:|:-----------------------|:------------------------------------|:--------------|:----------------|----------:|------------------:|-------------:|--------------:|:--------------|
| snr_-10         |      -10 | operator gain over CNN | cnn_srp_plain_cross_spectral_rerank | cnn_srp_plain | f1_5            |        10 |        0.0299049  |   0.0270484  |   0.0327614   | True          |
| snr_-10         |      -10 | operator gain over CNN | cnn_srp_plain_cross_spectral_rerank | cnn_srp_plain | matched_mae_deg |        10 |       -2.48962    |  -2.8742     |  -2.10503     | True          |
| snr_-10         |      -10 | operator gain over CNN | cnn_srp_plain_cross_spectral_rerank | cnn_srp_plain | pmae5_deg       |        10 |       -2.68034    |  -2.91331    |  -2.44737     | True          |
| snr_-10         |      -10 | operator gain over SRP | srp_cross_spectral_rerank           | srp_phat_fair | f1_5            |        10 |        0.0494931  |   0.0474046  |   0.0515816   | True          |
| snr_-10         |      -10 | operator gain over SRP | srp_cross_spectral_rerank           | srp_phat_fair | matched_mae_deg |        10 |       -3.839      |  -4.24006    |  -3.43794     | True          |
| snr_-10         |      -10 | operator gain over SRP | srp_cross_spectral_rerank           | srp_phat_fair | pmae5_deg       |        10 |       -4.35169    |  -4.53666    |  -4.16671     | True          |
| snr_-5          |       -5 | operator gain over CNN | cnn_srp_plain_cross_spectral_rerank | cnn_srp_plain | f1_5            |        10 |        0.0658752  |   0.0624359  |   0.0693145   | True          |
| snr_-5          |       -5 | operator gain over CNN | cnn_srp_plain_cross_spectral_rerank | cnn_srp_plain | matched_mae_deg |        10 |       -3.73684    |  -4.14266    |  -3.33102     | True          |
| snr_-5          |       -5 | operator gain over CNN | cnn_srp_plain_cross_spectral_rerank | cnn_srp_plain | pmae5_deg       |        10 |       -5.91969    |  -6.23544    |  -5.60393     | True          |
| snr_-5          |       -5 | operator gain over SRP | srp_cross_spectral_rerank           | srp_phat_fair | f1_5            |        10 |        0.103731   |   0.101277   |   0.106185    | True          |
| snr_-5          |       -5 | operator gain over SRP | srp_cross_spectral_rerank           | srp_phat_fair | matched_mae_deg |        10 |       -6.06177    |  -6.31744    |  -5.8061      | True          |
| snr_-5          |       -5 | operator gain over SRP | srp_cross_spectral_rerank           | srp_phat_fair | pmae5_deg       |        10 |       -9.14186    |  -9.35865    |  -8.92507     | True          |
| snr_0           |        0 | operator gain over CNN | cnn_srp_plain_cross_spectral_rerank | cnn_srp_plain | f1_5            |        10 |        0.0961012  |   0.0925972  |   0.0996051   | True          |
| snr_0           |        0 | operator gain over CNN | cnn_srp_plain_cross_spectral_rerank | cnn_srp_plain | matched_mae_deg |        10 |       -4.98675    |  -5.48033    |  -4.49318     | True          |
| snr_0           |        0 | operator gain over CNN | cnn_srp_plain_cross_spectral_rerank | cnn_srp_plain | pmae5_deg       |        10 |       -9.15806    |  -9.52656    |  -8.78955     | True          |
| snr_0           |        0 | operator gain over SRP | srp_cross_spectral_rerank           | srp_phat_fair | f1_5            |        10 |        0.15187    |   0.150186   |   0.153555    | True          |
| snr_0           |        0 | operator gain over SRP | srp_cross_spectral_rerank           | srp_phat_fair | matched_mae_deg |        10 |       -8.37135    |  -8.50521    |  -8.23749     | True          |
| snr_0           |        0 | operator gain over SRP | srp_cross_spectral_rerank           | srp_phat_fair | pmae5_deg       |        10 |      -13.585      | -13.7656     | -13.4044      | True          |
| snr_5           |        5 | operator gain over CNN | cnn_srp_plain_cross_spectral_rerank | cnn_srp_plain | f1_5            |        10 |        0.0749507  |   0.0736676  |   0.0762338   | True          |
| snr_5           |        5 | operator gain over CNN | cnn_srp_plain_cross_spectral_rerank | cnn_srp_plain | matched_mae_deg |        10 |       -3.08132    |  -3.39712    |  -2.76552     | True          |
| snr_5           |        5 | operator gain over CNN | cnn_srp_plain_cross_spectral_rerank | cnn_srp_plain | pmae5_deg       |        10 |       -8.80082    |  -9.02232    |  -8.57933     | True          |
| snr_5           |        5 | operator gain over SRP | srp_cross_spectral_rerank           | srp_phat_fair | f1_5            |        10 |        0.120189   |   0.116546   |   0.123832    | True          |
| snr_5           |        5 | operator gain over SRP | srp_cross_spectral_rerank           | srp_phat_fair | matched_mae_deg |        10 |       -7.69244    |  -8.32915    |  -7.05573     | True          |
| snr_5           |        5 | operator gain over SRP | srp_cross_spectral_rerank           | srp_phat_fair | pmae5_deg       |        10 |      -11.5087     | -12.26       | -10.7573      | True          |
| snr_10          |       10 | operator gain over CNN | cnn_srp_plain_cross_spectral_rerank | cnn_srp_plain | f1_5            |        10 |        0.0288258  |   0.0250904  |   0.0325612   | True          |
| snr_10          |       10 | operator gain over CNN | cnn_srp_plain_cross_spectral_rerank | cnn_srp_plain | matched_mae_deg |        10 |        0.512022   |   0.0447595  |   0.979284    | True          |
| snr_10          |       10 | operator gain over CNN | cnn_srp_plain_cross_spectral_rerank | cnn_srp_plain | pmae5_deg       |        10 |       -4.85785    |  -5.19496    |  -4.52074     | True          |
| snr_10          |       10 | operator gain over SRP | srp_cross_spectral_rerank           | srp_phat_fair | f1_5            |        10 |        0.0483435  |   0.0451028  |   0.0515842   | True          |
| snr_10          |       10 | operator gain over SRP | srp_cross_spectral_rerank           | srp_phat_fair | matched_mae_deg |        10 |       -3.29583    |  -3.86259    |  -2.72907     | True          |
| snr_10          |       10 | operator gain over SRP | srp_cross_spectral_rerank           | srp_phat_fair | pmae5_deg       |        10 |       -4.94643    |  -5.39228    |  -4.50058     | True          |
| snr_20          |       20 | operator gain over CNN | cnn_srp_plain_cross_spectral_rerank | cnn_srp_plain | f1_5            |        10 |       -0.00214909 |  -0.00463606 |   0.000337871 | False         |
| snr_20          |       20 | operator gain over CNN | cnn_srp_plain_cross_spectral_rerank | cnn_srp_plain | matched_mae_deg |        10 |        2.73723    |   2.45299    |   3.02146     | True          |
| snr_20          |       20 | operator gain over CNN | cnn_srp_plain_cross_spectral_rerank | cnn_srp_plain | pmae5_deg       |        10 |       -1.74912    |  -2.07671    |  -1.42154     | True          |
| snr_20          |       20 | operator gain over SRP | srp_cross_spectral_rerank           | srp_phat_fair | f1_5            |        10 |        0.0151704  |   0.0131933  |   0.0171476   | True          |
| snr_20          |       20 | operator gain over SRP | srp_cross_spectral_rerank           | srp_phat_fair | matched_mae_deg |        10 |       -0.694018   |  -0.874682   |  -0.513355    | True          |
| snr_20          |       20 | operator gain over SRP | srp_cross_spectral_rerank           | srp_phat_fair | pmae5_deg       |        10 |       -1.83616    |  -2.10142    |  -1.5709      | True          |
| snr_30          |       30 | operator gain over CNN | cnn_srp_plain_cross_spectral_rerank | cnn_srp_plain | f1_5            |        10 |       -0.00631852 |  -0.00819674 |  -0.00444031  | True          |
| snr_30          |       30 | operator gain over CNN | cnn_srp_plain_cross_spectral_rerank | cnn_srp_plain | matched_mae_deg |        10 |        2.83168    |   2.54681    |   3.11655     | True          |
| snr_30          |       30 | operator gain over CNN | cnn_srp_plain_cross_spectral_rerank | cnn_srp_plain | pmae5_deg       |        10 |       -1.17952    |  -1.43422    |  -0.924815    | True          |
| snr_30          |       30 | operator gain over SRP | srp_cross_spectral_rerank           | srp_phat_fair | f1_5            |        10 |        0.0115593  |   0.00961164 |   0.0135069   | True          |
| snr_30          |       30 | operator gain over SRP | srp_cross_spectral_rerank           | srp_phat_fair | matched_mae_deg |        10 |       -0.33381    |  -0.624783   |  -0.0428369   | True          |
| snr_30          |       30 | operator gain over SRP | srp_cross_spectral_rerank           | srp_phat_fair | pmae5_deg       |        10 |       -1.56716    |  -1.87329    |  -1.26104     | True          |

For precision/recall/F1, positive differences are better. For MAE metrics, negative differences are better.