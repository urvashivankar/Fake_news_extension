import requests
import json

url = "http://127.0.0.1:8000/predict"
data = {"text": "Aliens have just landed in Times Square and are demanding pizza!"}

try:
    response = requests.post(url, json=data)
    print(f"Status Code: {response.status_code}")
    print(f"Response: {response.json()}")
except Exception as e:
    print(f"Error: {str(e)}")
