import xarray as xr
import pandas as pd
import numpy as np
from datetime import datetime, timedelta


def compress_argo_data(ds, target_rows=500):
    """
    Compress Argo float data from 100k+ rows to target_rows while preserving:
    - Temporal trends
    - Depth profiles
    - Significant changes
    - Curve shapes
    - All available measurement variables (TEMP, PSAL, DOXY, NITRATE, etc.)
    """

    # Step 1: Dynamically detect all measurement variables
    measurement_vars = []

    print("Scanning for measurement variables...")
    for var in ds.data_vars:
        # Check if this variable has the right dimensions (N_PROF, N_LEVELS)
        if (
            hasattr(ds[var], "dims")
            and "N_PROF" in ds[var].dims
            and "N_LEVELS" in ds[var].dims
        ):
            # Include measurement variables, exclude QC/metadata
            if (
                not var.endswith("_QC")
                and not var.endswith("_ADJUSTED")
                and not var.endswith("_ERROR")
                and var.isupper()
                and var not in ["PARAMETER"]
            ):  # Exclude non-numeric variables

                # Check if variable has actual data
                try:
                    data = ds[var].values.astype(float)
                    non_nan_count = np.sum(~np.isnan(data))
                    if non_nan_count > 0:  # Only include if has some data
                        measurement_vars.append(var)
                        data_availability = (non_nan_count / data.size) * 100
                        print(
                            f"  Found {var}: {data_availability:.1f}% data availability"
                        )
                except:
                    pass  # Skip variables that can't be converted to float

    print(f"Will extract these variables: {measurement_vars}")

    # Step 2: Extract base data with all available measurements
    df = ds[measurement_vars].to_dataframe().reset_index()

    # Add coordinate data
    lat = ds["LATITUDE"].values
    lon = ds["LONGITUDE"].values
    time = ds["JULD"].values

    df["LATITUDE"] = df["N_PROF"].map(dict(enumerate(lat)))
    df["LONGITUDE"] = df["N_PROF"].map(dict(enumerate(lon)))
    df["TIME"] = df["N_PROF"].map(dict(enumerate(time)))

    print(f"Initial data shape: {df.shape}")

    # Step 3: Clean data - remove rows with all NaN measurements
    # Use all measurement variables except PRES for NaN check
    measurement_cols = [col for col in measurement_vars if col != "PRES"]
    df_clean = df.dropna(subset=measurement_cols, how="all").copy()
    print(f"After cleaning NaN: {df_clean.shape}")

    # Step 4: Depth binning (group by depth bins)
    df_clean["depth_bin"] = (df_clean["PRES"] // 5) * 5  # 5m depth bins

    # Step 5: Profile-based aggregation (keep profile structure)
    # Dynamically create aggregation dictionary for all measurement variables
    agg_dict = {}
    for var in measurement_vars:
        agg_dict[var] = "mean"

    # Add coordinate variables
    agg_dict.update({"LATITUDE": "first", "LONGITUDE": "first", "TIME": "first"})

    # Group by profile and depth bin, taking mean of measurements
    df_binned = df_clean.groupby(["N_PROF", "depth_bin"]).agg(agg_dict).reset_index()

    print(f"After depth binning: {df_binned.shape}")

    # Step 6: Significant change detection
    # Keep only rows where any measurement variable changes significantly
    df_binned = df_binned.sort_values(["N_PROF", "PRES"])

    # Calculate differences within each profile for all measurement variables
    change_masks = []

    # Define thresholds for different variables
    thresholds = {
        "TEMP": 0.2,  # Temperature change > 0.2°C
        "PSAL": 0.05,  # Salinity change > 0.05 PSU
        "DOXY": 0.5,  # Dissolved oxygen change > 0.5 µmol/kg
        "NITRATE": 0.1,  # Nitrate change > 0.1 µmol/kg
        "CHLA": 0.05,  # Chlorophyll change > 0.05 mg/m³
        "PRES": 5.0,  # Pressure change > 5 dbar (fallback)
    }

    for var in measurement_vars:
        if var in df_binned.columns:
            diff_col = f"{var.lower()}_diff"
            df_binned[diff_col] = df_binned.groupby("N_PROF")[var].diff().abs()

            # Use specific threshold if available, otherwise use 1% of data range
            if var in thresholds:
                threshold = thresholds[var]
            else:
                data_range = df_binned[var].quantile(0.95) - df_binned[var].quantile(
                    0.05
                )
                threshold = data_range * 0.01  # 1% of data range

            change_masks.append(df_binned[diff_col] > threshold)

    # Also keep first row of each profile
    first_row_mask = df_binned.groupby("N_PROF").cumcount() == 0
    change_masks.append(first_row_mask)

    # Combine all masks with OR operation
    significant_mask = np.logical_or.reduce(change_masks)

    df_significant = df_binned[significant_mask].copy()
    print(f"After significant change filtering: {df_significant.shape}")

    # Step 6: If still too many rows, apply uniform sampling
    if len(df_significant) > target_rows:
        # Sample uniformly across the dataset
        sample_ratio = target_rows / len(df_significant)
        df_final = df_significant.sample(
            frac=sample_ratio, random_state=42
        ).sort_values(["N_PROF", "PRES"])
        print(f"After uniform sampling: {df_final.shape}")
    else:
        df_final = df_significant

    # Step 7: Clean up and prepare final columns
    # Start with coordinate columns
    final_columns = ["TIME", "LATITUDE", "LONGITUDE"]
    column_mapping = {"TIME": "time", "LATITUDE": "latitude", "LONGITUDE": "longitude"}

    # Add all available measurement variables with proper column names
    for var in measurement_vars:
        if var in df_final.columns:
            final_columns.append(var)
            # Create standardized column names
            if var == "PRES":
                column_mapping[var] = "depth"
            elif var == "TEMP":
                column_mapping[var] = "temperature"
            elif var == "PSAL":
                column_mapping[var] = "salinity"
            elif var == "DOXY":
                column_mapping[var] = "dissolved_oxygen"
            elif var == "NITRATE":
                column_mapping[var] = "nitrate"
            elif var == "CHLA":
                column_mapping[var] = "chlorophyll_a"
            else:
                # For other variables, convert to lowercase
                column_mapping[var] = var.lower()

    # Select and rename columns
    df_final = df_final[final_columns].copy()
    df_final = df_final.rename(columns=column_mapping)

    # Convert TIME from Julian day to datetime if it's not already converted
    if df_final["time"].dtype != "datetime64[ns]":
        # Argo uses days since 1950-01-01
        reference_date = datetime(1950, 1, 1)
        df_final["time"] = pd.to_datetime(
            df_final["time"], unit="D", origin=reference_date
        )
    else:
        # Time is already in datetime format, just ensure it's clean
        df_final["time"] = pd.to_datetime(df_final["time"])

    return df_final


# Load and compress the data
ds = xr.open_dataset(
    "/Users/shahidpatel/codes/hackathons/ingest-cdf-server/20250901_prof.nc"
)
compressed_df = compress_argo_data(ds, target_rows=500)

print(f"\nFinal compressed dataset shape: {compressed_df.shape}")
print("\nFirst 5 rows of compressed data:")
print(compressed_df.head())

print("\nData summary:")
print(compressed_df.describe())

# Save as Excel file
compressed_df.to_excel("argo_profiles_compressed.xlsx", index=False)
print(f"\nCompressed data saved to 'argo_profiles_compressed.xlsx'")

# Also save as CSV for backup
compressed_df.to_csv("argo_profiles_compressed.csv", index=False)
print(f"Compressed data also saved to 'argo_profiles_compressed.csv'")
