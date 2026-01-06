import requests
import json
import time

def test_chat():
    url = "http://localhost:8000/chat"
    payload = {
        "text": "Saya merasa sangat cemas akhir-akhir ini karena pekerjaan saya menumpuk."
    }
    
    print(f"Sending request to {url}...")
    try:
        response = requests.post(url, json=payload, timeout=600) # Long timeout for model inference
        if response.status_code == 200:
            print("Response received:")
            print(json.dumps(response.json(), indent=2))
        else:
            print(f"Error: {response.status_code}")
            print(response.text)
    except Exception as e:
        print(f"Failed to connect: {e}")

if __name__ == "__main__":
    # Simple retry mechanism if server is still starting
    for i in range(5):
        try:
            test_chat()
            break
        except Exception:
            print("Server might be starting, retrying in 5 seconds...")
            time.sleep(5)
