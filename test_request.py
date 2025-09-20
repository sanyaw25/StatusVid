import requests
files = {'file': open("C:\\Users\\sanya\\Downloads\\aina\\STEAD\\Normal_Videos158_x264.npy", "rb")}

response = requests.post("http://localhost:8000/predict", files=files)
print(response.json())
