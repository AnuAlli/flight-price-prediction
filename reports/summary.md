# Flight price analysis

Removed 123 rows (-51824–99128 IQR bounds); retained 300,030.

M1 R² 0.9126, adjusted R² 0.9126. M2 R² 0.9076, adjusted R² 0.9076.

Top standardized features: class_Economy, stops_zero, airline_Vistara, days_left, airline_Indigo.

| model | MAE | RMSE | R2 | Adjusted_R2 |
| --- | --- | --- | --- | --- |
| statsmodels_m1 | 4526.18 | 6664.38 | 0.912948 | 0.912633 |
| statsmodels_m2 | 4604.31 | 6856.85 | 0.907847 | 0.907644 |
| sklearn_linear_top5 | 4604.31 | 6856.85 | 0.907847 |  |
| polynomial_degree_2 | 18714.4 | 21653.6 | 0.0809941 |  |
| polynomial_degree_3 | 18719.5 | 21652.6 | 0.0810806 |  |
