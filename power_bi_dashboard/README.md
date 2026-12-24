# House Prices: Power BI dashboard

What goes with a higher house price? Slicers for quality and garage spaces update every number and chart.

**Status:** the project files pass Microsoft's published schemas. The dashboard has not yet been checked in Power BI Desktop.

## Open it

1. Install the free Power BI Desktop on Windows.
2. Open `AmesHousePrices.pbip`.
3. Select **Refresh**. The data is stored inside the project, so no connection or login is needed.

## Check the numbers

With no filters selected, the dashboard should show:

| Measure | Value |
| --- | ---: |
| Total Homes | 1,460 |
| Median Price | $163,000 |
| Average Price | $180,921 |
| Average Living Area | 1,515 sq ft |
| Price per Sq Ft | $119.38 |

## Source

Selected columns from [`data/raw/train.csv`](../data/raw/train.csv). This dashboard explores the data; the model results are in the [main README](../README.md).
