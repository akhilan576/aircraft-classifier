import os
from pathlib import Path

# all 10 dataset folders (split_data needs the full list to remap correctly)
ALL_LABELS = {"B2":"B-2 Spirit", "EF2000":"Eurofighter Typhoon", "F14":"F-14 Tomcat", "F15":"F-15 Eagle", "F16":"F-16 Fighting Falcon", "F18":"F/A-18 Hornet family", "F22":"F-22 Raptor", "F35":"F-35 Lightning II", "JAS39":"Saab JAS 39 Gripen", "Rafale":"Dassault Rafale"}
# ^ the 5 classes we actually ship. F-14/F-22/F-35 were dropped earlier --
# too easily confused with the others at this data quality.
FIVE_LABELS = {key: ALL_LABELS[key] for key in ("B2", "F15", "F16", "F18", "EF2000")}
LABELS = ALL_LABELS if os.environ.get("AIRCRAFT_TEN_CLASSES") == "1" else FIVE_LABELS
# env overrides are only for experiments -- defaults are the real app settings
SIZE = int(os.environ.get("AIRCRAFT_IMAGE_SIZE", "320"))
DEFAULT_MODEL_DIR = "models" if LABELS is ALL_LABELS else "five-v17-models"
MODELS = Path(os.environ.get("AIRCRAFT_MODEL_DIR", Path(__file__).resolve().parent / DEFAULT_MODEL_DIR))
