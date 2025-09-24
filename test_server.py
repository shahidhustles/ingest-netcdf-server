#!/usr/bin/env python3
"""
Quick test script to verify the server is working
"""
import requests
import json


def test_server():
    base_url = "http://localhost:8000"

    print("🧪 Testing NetCDF Processing Server...")

    # Test health endpoint
    try:
        response = requests.get(f"{base_url}/health", timeout=5)
        if response.status_code == 200:
            print("✅ Health check passed")
            print(f"   Response: {response.json()}")
        else:
            print(f"❌ Health check failed: {response.status_code}")
            return False
    except requests.exceptions.RequestException as e:
        print(f"❌ Could not connect to server: {e}")
        return False

    # Test root endpoint
    try:
        response = requests.get(f"{base_url}/", timeout=5)
        if response.status_code == 200:
            print("✅ Root endpoint working")
            print(f"   Response: {response.json()}")
        else:
            print(f"❌ Root endpoint failed: {response.status_code}")
    except requests.exceptions.RequestException as e:
        print(f"❌ Root endpoint error: {e}")

    print("\n🚀 Server is ready!")
    print("📍 Available endpoints:")
    print(f"   - GET  {base_url}/")
    print(f"   - GET  {base_url}/health")
    print(f"   - POST {base_url}/ingestion/v1")
    print(f"   - GET  {base_url}/ingestion/status/{{file_id}}")

    print("\n📝 Example usage:")
    print(f"curl -X POST '{base_url}/ingestion/v1' \\")
    print("     -H 'Content-Type: application/json' \\")
    print('     -d \'{"fileId": "your-convex-file-id"}\'')

    return True


if __name__ == "__main__":
    test_server()
