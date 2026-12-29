import sys
import time

from fastapi.testclient import TestClient

from raw_sr.core.superres import SuperResolution, load_raw_linear
from desktop.backend.server import app, manager


def main():
    fusion, output, *paths = sys.argv[1:]
    if fusion == "map":
        frames = [load_raw_linear(path, roi=(9, 11, 64, 52)) for path in paths]
        result = SuperResolution(ratio=2, fusion="map", use_gpu=False, use_opencl=False).run(frames)
        result.hr.astype("<f4").tofile(output)
        return
    assert fusion == "demosaic_drizzle"
    with TestClient(app, base_url="http://127.0.0.1") as client:
        response = client.post("/api/session/files", json={"paths": paths})
        response.raise_for_status()
        assert not response.json()["rejected"]
        response = client.post(
            "/api/process",
            json={"paths": paths, "target_roi": [9, 11, 64, 52], "sr_ratio": 2.0},
        )
        response.raise_for_status()
        job_id = response.json()["job_id"]
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            response = client.get(f"/api/jobs/{job_id}")
            response.raise_for_status()
            status = response.json()
            if status["state"] in ("done", "error", "cancelled"):
                break
            time.sleep(0.02)
        else:
            raise TimeoutError("Python default process did not finish")
        assert status["state"] == "done", status
        response = client.get(f"/api/jobs/{job_id}/result")
        response.raise_for_status()
        metrics = response.json()["report"]["metrics"]
        assert metrics["fusion"] == "demosaic_drizzle", metrics
        assert metrics["ibp_iterations"] == 1, metrics
        manager.get(job_id).data["hr"].astype("<f4").tofile(output)


if __name__ == "__main__":
    main()
