# Attractiveness model evaluation

Generated 26 November 2026 23:01. Images: `C:\Users\Praveen Kumar\Downloads\SCUT-FBP5500_v2.1\SCUT-FBP5500_v2\Images`. Labels: `C:\Users\Praveen Kumar\Downloads\SCUT-FBP5500_v2.1\SCUT-FBP5500_v2\train_test_files\split_of_60%training and 40%testing\test.txt`.

The model predicts the **average rating of 60 raters** on a 1-5 scale. These results show how closely it
reproduces that group's ratings, not whether anyone "is" attractive.

## Results

| Group | Faces | MAE | RMSE | Pearson | Spearman | Exact | Within one | QWK | Macro F1 |
|---|---|---|---|---|---|---|---|---|---|
| All faces | 2200 | 0.267 | 0.343 | 0.872 | 0.844 | 73.2% | 99.9% | 0.686 | 0.416 |
| Asian women | 792 | 0.274 | 0.360 | 0.868 | 0.881 | 72.6% | 99.7% | 0.710 | 0.422 |
| Asian men | 811 | 0.228 | 0.296 | 0.898 | 0.849 | 75.1% | 100.0% | 0.703 | 0.552 |
| White women | 285 | 0.331 | 0.405 | 0.853 | 0.817 | 67.0% | 100.0% | 0.573 | 0.376 |
| White men | 312 | 0.291 | 0.355 | 0.860 | 0.773 | 75.6% | 100.0% | 0.591 | 0.424 |

- **MAE / RMSE:** average distance from the raters' average, in rating points (lower is better).
- **Pearson / Spearman:** how well the model follows / orders the faces like the raters (1 = perfectly).
- **Exact / Within one / QWK / Macro F1:** after rounding both to whole levels 1-5.

## Confusion matrix (rows = raters' level, columns = model's level)

| | Model 1 | Model 2 | Model 3 | Model 4 | Model 5 |
|---|---|---|---|---|---|
| Raters 1 | 0 | 11 | 1 | 0 | 0 |
| Raters 2 | 0 | 190 | 328 | 0 | 0 |
| Raters 3 | 0 | 36 | 1013 | 51 | 0 |
| Raters 4 | 0 | 0 | 144 | 408 | 0 |
| Raters 5 | 0 | 0 | 1 | 17 | 0 |

## How much the raters agree with each other

- **ICC(2,1)**, one rater against another: **0.519** (moderate).
- **ICC(2,k)**, the average of all 60 raters: **0.985** (excellent). This average is the label the model learned.
- **Krippendorff's alpha (ordinal):** **0.530**.

If single raters agree only moderately, no model can match every individual's taste; the fair target
is the group average.

## Notes

- A face was detected in 2200 of 2200 images; for the rest the whole picture was used.
- Groups come from the file names: AF/AM = Asian women/men, CF/CM = white women/men.
  Differences between groups show where the model is less reliable.
- Use the test list of a split. If the released weights saw some of these faces in training, the
  results are optimistic.
