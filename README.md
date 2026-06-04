# Customer Segmentation Project

This project demonstrates customer segmentation using Python and scikit-learn.
The implementation includes data preprocessing, clustering, segment profiling, and visualization of customer behavior and demographics.

## Key Features

- Generate or load customer behavioral and demographic data
- Perform clustering with K-Means and analyze silhouette scores
- Visualize segments with PCA and scatter plots
- Create summary profiles for each customer segment

## Getting Started

1. Install required dependencies:

```bash
pip install -r requirements.txt
```

2. Run the segmentation script:

```bash
python customer_segmentation.py
```

4. Review the output charts and the generated `outputs/cluster_profiles.csv` and `outputs/customer_segments_powerbi.csv` files.

## Jupyter Notebook

A companion notebook is available at `customer_segmentation.ipynb` for interactive exploration, visualization, and Power BI export.

## Custom Dataset

If you have your own customer dataset, save it as `data/customer_data.csv` and the script will load it automatically. The expected columns are:

- `CustomerID`
- `Age`
- `AnnualIncome`
- `SpendingScore`
- `Frequency`
- `Recency`
- `Tenure`
- `Gender`
- `PreferredProductCategory`

## Expected Outcome

Use this starter project to gain experience in customer analytics, segmentation, and targeted insights. The script creates behavioral segments and provides a profile for each segment based on key characteristics.
