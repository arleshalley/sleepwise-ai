"""Run locally with exactly one process and without HTTP access logs."""
import logging
import uvicorn
from .service import LOG

if __name__ == "__main__":
    logging.basicConfig(format="%(message)s",level=logging.WARNING)
    LOG.setLevel(logging.INFO)
    print("Sleepwise local API starting. Open http://127.0.0.1:8016/docs after startup.", flush=True)
    uvicorn.run("day16.api:app", host="127.0.0.1", port=8016, workers=1,
                access_log=False, proxy_headers=False, ws="none", log_level="warning")
