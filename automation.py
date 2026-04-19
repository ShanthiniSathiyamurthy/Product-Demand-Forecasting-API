import subprocess
import time

def sync_inventory():
    print(f"[{time.ctime()}] Inventory Sync: Updating product demand forecasts...")
    subprocess.run(["python", "demand_pipeline.py"])

if __name__ == "__main__":
    # Weekly sync for retail demand patterns
    while True:
        sync_inventory()
        time.sleep(604800)