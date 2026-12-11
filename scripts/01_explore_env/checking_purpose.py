# --- project setup (added when the project was reorganized): lets this file run from any folder.
# It finds the project folder, makes the core code in src/ importable, and works from the project folder,
# so paths such as models/... and results/... mean the same as before. ---
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)
# --- end of project setup ---
import inspect
from highway_env.vehicle.behavior import IDMVehicle

for name in ("DELTA", "TIME_WANTED", "DISTANCE_WANTED", "COMFORT_ACC_MAX", "COMFORT_ACC_MIN",
             "POLITENESS", "LANE_CHANGE_MIN_ACC_GAIN", "LANE_CHANGE_MAX_BRAKING_IMPOSED"):
    print(name, "=", getattr(IDMVehicle, name, "not found"))
print(inspect.getsource(IDMVehicle.acceleration))
print(inspect.getsource(IDMVehicle.desired_gap))
print(inspect.getsource(IDMVehicle.mobil))