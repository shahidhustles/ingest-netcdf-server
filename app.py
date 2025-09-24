# app.py
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import requests
import tempfile
import os
from datetime import datetime
import logging
from dotenv import load_dotenv
import xarray as xr
import pandas as pd
import numpy as np
from supabase import create_client, Client

# Load environment variables
load_dotenv()

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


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

    logger.info("Scanning for measurement variables...")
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
                        logger.info(
                            f"  Found {var}: {data_availability:.1f}% data availability"
                        )
                except:
                    pass  # Skip variables that can't be converted to float

    logger.info(f"Will extract these variables: {measurement_vars}")

    # Step 2: Extract base data with all available measurements
    df = ds[measurement_vars].to_dataframe().reset_index()

    # Add coordinate data
    lat = ds["LATITUDE"].values
    lon = ds["LONGITUDE"].values
    time = ds["JULD"].values

    df["LATITUDE"] = df["N_PROF"].map(dict(enumerate(lat)))
    df["LONGITUDE"] = df["N_PROF"].map(dict(enumerate(lon)))
    df["TIME"] = df["N_PROF"].map(dict(enumerate(time)))

    logger.info(f"Initial data shape: {df.shape}")

    # Step 3: Clean data - remove rows with all NaN measurements
    # Use all measurement variables except PRES for NaN check
    measurement_cols = [col for col in measurement_vars if col != "PRES"]
    df_clean = df.dropna(subset=measurement_cols, how="all").copy()
    logger.info(f"After cleaning NaN: {df_clean.shape}")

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

    logger.info(f"After depth binning: {df_binned.shape}")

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
    logger.info(f"After significant change filtering: {df_significant.shape}")

    # Step 6: If still too many rows, apply uniform sampling
    if len(df_significant) > target_rows:
        # Sample uniformly across the dataset
        sample_ratio = target_rows / len(df_significant)
        df_final = df_significant.sample(
            frac=sample_ratio, random_state=42
        ).sort_values(["N_PROF", "PRES"])
        logger.info(f"After uniform sampling: {df_final.shape}")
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


def push_to_supabase(extracted_data: list, file_id: str) -> dict:
    """Push compressed Argo data to Supabase efficiently"""
    try:
        # Get Supabase configuration from environment
        supabase_url = os.getenv("SUPABASE_URL")
        supabase_key = os.getenv("SUPABASE_ANON_KEY")

        if not supabase_url or not supabase_key:
            logger.error("Supabase configuration missing in environment variables")
            return {"success": False, "error": "Supabase configuration not found"}

        # Initialize Supabase client
        supabase: Client = create_client(supabase_url, supabase_key)

        # Add metadata to each record
        enhanced_data = []
        for record in extracted_data:
            # Ensure datetime is properly formatted for PostgreSQL
            time_value = record.get("time")
            if isinstance(time_value, str):
                # Already formatted as string
                formatted_time = time_value
            else:
                # Convert pandas Timestamp to ISO format
                formatted_time = pd.to_datetime(time_value).isoformat()

            enhanced_record = {
                "time": formatted_time,
                "latitude": float(record.get("latitude", 0)),
                "longitude": float(record.get("longitude", 0)),
                "depth": float(record.get("depth", 0)),
                "temperature": (
                    float(record.get("temperature"))
                    if record.get("temperature") is not None
                    else None
                ),
                "salinity": (
                    float(record.get("salinity"))
                    if record.get("salinity") is not None
                    else None
                ),
                # Add optional fields that might be present
                "dissolved_oxygen": (
                    float(record.get("dissolved_oxygen"))
                    if record.get("dissolved_oxygen") is not None
                    else None
                ),
                "nitrate": (
                    float(record.get("nitrate"))
                    if record.get("nitrate") is not None
                    else None
                ),
                "chlorophyll_a": (
                    float(record.get("chlorophyll_a"))
                    if record.get("chlorophyll_a") is not None
                    else None
                ),
                "file_id": file_id,
                "created_at": datetime.utcnow().isoformat(),
            }
            enhanced_data.append(enhanced_record)

        logger.info(f"Pushing {len(enhanced_data)} records to Supabase...")

        # Use upsert for efficient bulk insert with duplicate handling
        result = (
            supabase.table("argo_profiles")
            .upsert(
                enhanced_data,
                on_conflict="time,latitude,longitude,depth",  # Prevent duplicates
            )
            .execute()
        )

        inserted_count = len(result.data) if result.data else 0
        logger.info(f"Successfully pushed {inserted_count} records to Supabase")

        return {
            "success": True,
            "inserted_count": inserted_count,
            "total_records": len(enhanced_data),
        }

    except Exception as e:
        error_msg = f"Supabase insert failed: {str(e)}"
        logger.error(error_msg)
        return {"success": False, "error": error_msg}


app = FastAPI(title="NetCDF Processing Server", version="1.0.0")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure properly for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ProcessFileRequest(BaseModel):
    fileId: str


class ProcessResponse(BaseModel):
    success: bool
    processed_records: int = 0
    message: str = ""
    error: str = ""
    fileId: str = ""
    supabase_inserted: int = 0  # Number of records inserted into Supabase
    supabase_success: bool = True  # Whether Supabase insertion succeeded


def get_file_from_convex(convex_url: str, file_id: str) -> dict:
    """Get file info and download URL from Convex"""
    try:
        response = requests.post(
            f"{convex_url}/api/query",
            json={
                "path": "files:getFileWithUrl",
                "args": {"fileId": file_id},
                "format": "json",
            },
            headers={"Content-Type": "application/json"},
            timeout=10,
        )

        if not response.ok:
            raise Exception(f"Failed to get file info from Convex: {response.text}")

        file_data = response.json()["value"]
        return file_data

    except Exception as e:
        logger.error(f"Error fetching file from Convex: {e}")
        raise e


def download_file_from_convex(download_url: str) -> str:
    """Download file from Convex and save to temporary file"""
    try:
        logger.info("Downloading file from Convex storage")
        file_response = requests.get(download_url, timeout=30)

        if not file_response.ok:
            raise Exception(f"Failed to download file: {file_response.text}")

        # Save to temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".nc") as temp_file:
            temp_file.write(file_response.content)
            temp_path = temp_file.name

        logger.info(f"File saved to temporary path: {temp_path}")
        return temp_path

    except Exception as e:
        logger.error(f"Error downloading file: {e}")
        raise e


def update_convex_status(
    convex_url: str,
    file_id: str,
    status: str,
    record_count: int = None,
    log: str = None,
):
    """Update file processing status in Convex"""
    try:
        payload = {
            "path": "files:updateFileStatus",
            "args": {"fileId": file_id, "status": status},
            "format": "json",
        }

        if record_count is not None:
            payload["args"]["recordCount"] = record_count
        if log is not None:
            payload["args"]["processingLog"] = log

        response = requests.post(
            f"{convex_url}/api/mutation",
            json=payload,
            headers={"Content-Type": "application/json"},
            timeout=10,
        )

        if not response.ok:
            logger.warning(f"Failed to update Convex status: {response.text}")
        else:
            logger.info(f"Updated Convex status to '{status}' for file {file_id}")

    except Exception as e:
        logger.error(f"Error updating Convex status: {e}")


@app.get("/")
async def root():
    return {"message": "NetCDF Processing Server", "status": "healthy"}


@app.get("/health")
async def health_check():
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}


@app.post("/ingestion/v1", response_model=ProcessResponse)
async def process_netcdf_convex(request: ProcessFileRequest):
    """Process NetCDF file from Convex storage"""
    convex_url = os.getenv("CONVEX_URL")
    if not convex_url:
        raise HTTPException(
            status_code=500, detail="CONVEX_URL environment variable not set"
        )

    temp_path = None

    try:
        logger.info(f"Processing file ID: {request.fileId}")

        # Step 1: Get file info from Convex
        file_data = get_file_from_convex(convex_url, request.fileId)
        download_url = file_data["url"]
        filename = file_data["filename"]
        logger.info(f"Retrieved file info for: {filename}")

        # Step 2: Update status to processing
        update_convex_status(
            convex_url, request.fileId, "processing", log="Starting NetCDF processing"
        )

        # Step 3: Download the file
        temp_path = download_file_from_convex(download_url)

        # Step 4: Process the NetCDF file - Extract and compress to 500 rows
        logger.info(f"Processing NetCDF file: {filename}")

        try:
            # Open the NetCDF file with xarray
            ds = xr.open_dataset(temp_path)
            logger.info(
                f"Successfully opened NetCDF file with dimensions: {dict(ds.dims)}"
            )

            # Compress the data using our extraction algorithm
            compressed_df = compress_argo_data(ds, target_rows=500)

            # Convert to list of dictionaries for JSON serialization
            extracted_data = compressed_df.to_dict("records")
            processed_records = len(extracted_data)

            logger.info(
                f"Successfully compressed data: {len(ds[list(ds.data_vars.keys())[0]].values.flatten())} original points → {processed_records} compressed rows"
            )

            # Close the dataset
            ds.close()

        except Exception as e:
            logger.error(f"Error processing NetCDF file: {str(e)}")
            raise HTTPException(
                status_code=500, detail=f"NetCDF processing failed: {str(e)}"
            )

        # Step 4.5: Push data to Supabase
        supabase_result = push_to_supabase(extracted_data, request.fileId)

        if not supabase_result["success"]:
            logger.warning(
                f"Supabase push failed: {supabase_result.get('error', 'Unknown error')}"
            )
            # Continue processing - don't fail the entire request if Supabase fails
        else:
            logger.info(
                f"Successfully inserted {supabase_result['inserted_count']} records into Supabase"
            )

        # Step 5: Clean up temp file
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)
            logger.info("Temporary file cleaned up")

        # Step 6: Update status to completed
        success_message = f"Successfully downloaded and processed {filename}"
        update_convex_status(
            convex_url, request.fileId, "completed", processed_records, success_message
        )

        logger.info(f"Processing completed successfully for file ID: {request.fileId}")

        return ProcessResponse(
            success=True,
            processed_records=processed_records,
            message=success_message,
            fileId=request.fileId,
            supabase_inserted=supabase_result.get("inserted_count", 0),
            supabase_success=supabase_result["success"],
        )

    except HTTPException:
        # Re-raise HTTP exceptions
        raise
    except Exception as e:
        error_msg = f"Error processing NetCDF file: {str(e)}"
        logger.error(error_msg)

        # Clean up temp file if it exists
        if temp_path and os.path.exists(temp_path):
            try:
                os.unlink(temp_path)
            except:
                pass

        # Update status to failed
        update_convex_status(convex_url, request.fileId, "failed", log=error_msg)

        return ProcessResponse(success=False, error=error_msg, fileId=request.fileId)


# Additional endpoint for monitoring
@app.get("/ingestion/status/{file_id}")
async def get_processing_status(file_id: str):
    """Get processing status of a file"""
    convex_url = os.getenv("CONVEX_URL")
    if not convex_url:
        raise HTTPException(status_code=500, detail="CONVEX_URL not configured")

    try:
        file_data = get_file_from_convex(convex_url, file_id)
        return {
            "fileId": file_id,
            "filename": file_data["filename"],
            "status": file_data["status"],
            "recordCount": file_data.get("recordCount"),
            "processingLog": file_data.get("processingLog"),
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
