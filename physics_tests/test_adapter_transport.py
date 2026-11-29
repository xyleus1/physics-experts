"""Round-trip a complete physics proposal through an installed XPolicyLab WebSocket."""

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vendor/bagel/src"))


def test_xpolicylab_websocket_preserves_anchor(monkeypatch):
    server_module = pytest.importorskip("client_server.ws.model_server")
    client_module = pytest.importorskip("client_server.ws.model_client")
    pytest.importorskip("XPolicyLab.model_template")
    from bagel_robotics.inference.robodojo import Model

    engine = Model.__new__(Model)
    engine._ensemble_by_virtual = {}
    engine._physics_anchor_dir = None
    engine._active_client = None
    engine._seen_client_ids = False
    engine._request_context = {}
    engine._last_obs_by_client, engine._last_instruction_by_client = {}, {}
    engine._last_virtual_by_client = {}
    engine.last_obs, engine.last_instruction = {"env_idx": 0}, "push"
    engine.model_cfg = {"seed": 17, "task_name": "push_T", "checkpoint_identity": "synthetic"}
    empty_image = np.zeros((240, 416, 3), dtype=np.uint8)
    condition = np.stack([empty_image] * 9)
    condition[:, 0, 0, 0] = np.arange(9)
    rgb = np.zeros((4, 3, 3, 64, 96), dtype=np.uint8)
    valid = np.array([False, False, False, True])
    proposal = np.ones((32, 16), dtype=np.float32)

    def infer(obs, instruction, *, capture_anchor):
        assert capture_anchor and obs == engine.last_obs
        return proposal, {
            "cp_image": condition[-1],
            "cp_history": condition,
            "state": proposal[0],
            "instruction": instruction,
            "action_seed": 17,
            "video_seed": 1000020,
            "rgb": rgb,
            "rgb_valid": valid,
        }

    engine.model = SimpleNamespace(_infer_action_chunk=infer)
    wire_sizes = []
    encode = server_module.encode_frame

    def record(frame):
        encoded = encode(frame)
        result = frame.payload.get("result")
        if isinstance(result, dict) and "raw_chunk" in result:
            wire_sizes.append(len(encoded))
        return encoded

    monkeypatch.setattr(server_module, "encode_frame", record)

    def exercise(url):
        client = client_module.WsModelClient(url=url, evaluation_id="test", trial_id="1")
        try:
            assert client.call("physics_policy_info")["method"] == "stock"
            for i in range(2):
                result = client.call(
                    "get_action", obs={"_physics_proposal": True, "_vpp2_client_id": "cpu"}
                )
                assert result["rgb"].dtype == np.uint8 and result["rgb_valid"].dtype == np.bool_
                np.testing.assert_array_equal(result["rgb_valid"], valid)
                np.testing.assert_array_equal(result["cp_history"], condition)
                np.testing.assert_array_equal(result["raw_chunk"], proposal)
                np.testing.assert_array_equal(result["cp_image"], condition[-1])
                if i:
                    np.testing.assert_array_equal(result["previous_raw_chunk"], proposal)
                else:
                    assert result["previous_raw_chunk"] is None
                assert len(result["actions"]) == 16 and client._step == i + 1
        finally:
            client.close()

    async def roundtrip():
        server = server_module.PolicyServer(
            engine, server_module.PolicyServerConfig(host="127.0.0.1", port=0)
        )
        await server.start()
        try:
            await asyncio.to_thread(exercise, server.url)
        finally:
            await server.stop()

    asyncio.run(roundtrip())
    assert len(wire_sizes) == 2 and 3_000_000 < wire_sizes[0] < wire_sizes[1] < 4_000_000
    print("XPolicyLab proposal response bytes on first and second replan:", wire_sizes)
