"""Tests for on-demand public PKLot image retrieval."""

from __future__ import annotations

import cv2
import numpy as np


def test_public_dataset_listing_and_selecting_one_image(api_client, media, monkeypatch):
    import parksense.api as api_module

    image = np.full((90, 160, 3), 127, dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok
    image_bytes = encoded.tobytes()

    class FakeResponse:
        def __init__(self, *, payload=None, content=b""):
            self._payload = payload
            self.content = content

        def raise_for_status(self):
            return None

        def json(self):
            return self._payload

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

        async def get(self, url, params=None):
            if url.endswith("/rows"):
                offset = int(params["offset"])
                return FakeResponse(payload={
                    "features": [{"name": "image", "type": {"_type": "Image"}}],
                    "rows": [{"row_idx": offset, "row": {
                        "image": {
                            "src": "https://datasets-server.huggingface.co/cached-assets/pklot/image.jpg",
                            "width": 160, "height": 90,
                        }
                    }}],
                    "num_rows_total": 12417,
                })
            return FakeResponse(content=image_bytes)

    monkeypatch.setattr(api_module.httpx, "AsyncClient", FakeClient)
    client, config_path, data_dir = api_client([])

    listing = client.get("/api/dataset/images?offset=0&limit=1")
    assert listing.status_code == 200
    assert listing.json()["dataset"] == "Voxel51/PKLot"
    assert listing.json()["images"][0]["row_index"] == 0

    selected = client.post("/api/dataset/select", json={"row_index": 0})
    assert selected.status_code == 200, selected.text
    assert selected.json()["image_size"] == [160, 90]
    assert (data_dir / "dataset_cache" / "pklot_selected.jpg").is_file()

    from parksense.config import load_config
    config = load_config(config_path)
    assert len(config.cameras) == 1
    assert config.cameras[0].source.type == "image"
    assert config.cameras[0].bays == []
