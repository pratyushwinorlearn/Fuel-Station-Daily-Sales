# Drift Monitoring and Retraining

Population Stability Index (PSI) is used
to identify changes in feature distributions.

## Observed Drift

- Highest PSI feature: Price
- Price PSI: 2.7607
- Highest initial zone MAE: Industrial
- Industrial MAE: 3798.05 litres

## Retraining Results

| Model | MAE (Litres) |
|---|---:|
| Version 1 | 2136.21 |
| Version 2 | 1869.68 |

The retrained model achieved a 12.48% improvement,
exceeding the required 12% promotion threshold.

Version 2 was promoted to the champion alias.