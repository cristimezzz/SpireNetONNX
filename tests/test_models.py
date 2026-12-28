"""Optional integration checks with real weights and synthetic OBS frames."""

import importlib.util
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch

from spirenet_onnx.adapters import advisor
from spirenet_onnx.release import ROLES
from spirenet_onnx.validation import compare


@pytest.mark.skipif(
    not os.getenv("SPIRENET_MODELS"), reason="requires a completed local conversion"
)
@pytest.mark.parametrize("role", ROLES)
def test_game_frames(role):
    folder = Path(os.environ["SPIRENET_MODELS"])
    cache = Path("cache").resolve()
    tag = os.environ.get("SPIRENET_TAG", folder.name)
    weights = next((cache / tag).glob("*/" + role.upper() + "-*.pt"))
    torch.set_num_threads(2)
    with advisor.adapter(cache) as upstream:
        server = upstream[1].parent / "server"
        spec = importlib.util.spec_from_file_location(
            "fixtures", server / "tests" / "test_server.py"
        )
        fixtures = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fixtures)
        model = advisor.load(upstream, weights, role)
        schema = fixtures.S
        char = model.vocab.categories["character"].entries.index(model.character)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        session = ort.InferenceSession(
            str(folder / (role + ".onnx")), options, providers=["CPUExecutionProvider"]
        )
        for count in (1, 4, 10):
            actions = [
                (int(schema.Verb.PLAY_CARD), i, int(schema.Table.CARDS))
                for i in range(count)
            ]
            actions.append((int(schema.Verb.END_TURN), 0))
            payload = fixtures._pack_obs_frame(
                vocab_hash=model.vocab.hash,
                catalog_hash=model.catalog.hash,
                seats=[(0, char, 8)],
                map_nodes=3,
                cards=[(int(schema.Zone.HAND), i, 1, 30 + i, 0) for i in range(count)],
                actions=actions,
                include_calc=True,
                include_forecast=True,
                include_struct_ref=True,
                include_public_v2=True,
                include_calc5=True,
                include_calc6=True,
            )
            frame = fixtures.parse_frame(payload)
            samples = model.tok.encode_batch([frame], sort=True).samples()
            batch = model.tok.collate(samples)
            reference = model.net(batch)
            feed = {}
            for info in session.get_inputs():
                if info.name == "ban_card_ids" and info.name not in batch:
                    feed[info.name] = np.zeros(info.shape, dtype=np.int32)
                else:
                    x = batch[info.name]
                    feed[info.name] = (x.int() if x.dtype == torch.int16 else x).numpy()
            for node, value in zip(
                session.get_outputs(), session.run(None, feed), strict=True
            ):
                compare(node.name, reference[node.name].numpy(), value)
