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

# Load environment variables
load_dotenv()

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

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

        # Step 4: Process the NetCDF file (PLACEHOLDER - TO BE IMPLEMENTED LATER)
        logger.info("Processing NetCDF file - PLACEHOLDER")
        # TODO: Implement actual data extraction logic here
        # This is where you'll add:
        # - Opening the NetCDF file with xarray or netcdf4
        # - Extracting latitude, longitude, depth, temperature, salinity, time
        # - Processing and storing the data

        # For now, we'll simulate processing
        extracted_data = []  # Placeholder for extracted data
        processed_records = 0  # Placeholder count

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
