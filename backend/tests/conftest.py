import os

# Keep API tests independent of the demo's persistent session database.
os.environ["SESSION_DB_PATH"] = ""
