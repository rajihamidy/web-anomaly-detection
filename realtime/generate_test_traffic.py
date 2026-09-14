import urllib.request
import time

TARGET = "http://127.0.0.1:8080/"
REQUESTS = 500

print("=" * 70)
print("CONTROLLED REAL-TIME TRAFFIC GENERATOR")
print("=" * 70)
print(f"Target   : {TARGET}")
print(f"Requests : {REQUESTS}")
print()

successful = 0
failed = 0

for i in range(REQUESTS):
    try:
        with urllib.request.urlopen(TARGET, timeout=2) as response:
            response.read()
        successful += 1

        if (i + 1) % 50 == 0:
            print(f"Requests completed: {i + 1}/{REQUESTS}")

    except Exception:
        failed += 1

print()
print("=" * 70)
print("TRAFFIC GENERATION COMPLETE")
print("=" * 70)
print(f"Successful requests : {successful}")
print(f"Failed requests     : {failed}")