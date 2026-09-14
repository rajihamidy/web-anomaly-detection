import os
import time

INTERFACE = "5"

OUTPUT_DIR = "../web-anomaly-detection/captures"

os.makedirs(OUTPUT_DIR, exist_ok=True)

while True:

    timestamp = int(time.time())

    output_file = f"{OUTPUT_DIR}/capture_{timestamp}.pcap"

    command = (
        f'tshark -i {INTERFACE} '
        f'-a duration:10 '
        f'-w "{output_file}"'
    )

    print(f"\nCapturing traffic: {output_file}")

    os.system(command)

    print("Capture completed.")