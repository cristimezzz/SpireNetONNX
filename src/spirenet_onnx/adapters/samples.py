"""Single-state probes assembled with SpireAdvisor's own CPU collator."""

import numpy as np


def probe(model, i):
    from spire.tokenize import BatchShape, Ent, Sample

    n, actions = [(2, 1), (8, 4), (24, 11), (12, 7)][i]
    kids = [Ent.POWER, Ent.TURN, Ent.FOE, Ent.INTENT] if i else []
    variables = [Ent.VAR] * (i + 1) if i else []
    toks = [Ent.GLOBAL, Ent.DECISION]
    if i:
        toks += [Ent.SEAT, Ent.CREATURE, Ent.MAP_NODE, Ent.MAP_NODE]
        toks += [Ent.CARD] * (n - len(toks))
    types = np.array(toks + kids + variables + [Ent.ACTION] * actions, np.int8)
    raw = np.zeros((len(types), model.tok.width), np.int16)
    rel = np.full((len(types), 3), -1, np.int16)
    edges = np.array([[4, 5, 0], [5, 4, 1]] if i else [], np.int16).reshape(-1, 3)
    if i:
        rel[n : n + 4, 0] = [3, 0, 3, 3]
        rel[n + 4 : -actions, 0] = 6
        rel[-actions:, 0] = np.arange(actions) % (n - 6) + 6
        raw[-actions:, 0] = np.arange(actions) % 4
    char = model.vocab.categories["character"].entries.index(model.character)
    cond = np.array([10, 1, char, 0, 0, 0], np.int16)
    sample = Sample(
        types, raw, rel, edges, cond, (n, len(kids), len(variables), actions)
    )
    if model.net.config.random_ban_input:
        from spire.tokenize import MAX_RANDOM_BAN_CARDS

        sample.ban_cards = np.zeros(MAX_RANDOM_BAN_CARDS, np.int16)
        if i >= 2:
            sample.ban_cards[:2] = [2, 3]
    if i == 2:
        sample.history[-1] = 2
    shape = model.tok.shape_of([sample])
    if i == 3:
        shape = BatchShape(1, 32, 24, 80, 96, 88, len(types))
    return model.tok.collate([sample], shape=shape)


def combat_batches(model):
    """Exercise the upstream binary frame parser, tokenizer, and role features."""
    import importlib.util
    from pathlib import Path

    import infer
    from spire.tokenize import MAX_RANDOM_BAN_CARDS

    path = Path(infer.__file__).parent / "tests" / "test_server.py"
    spec = importlib.util.spec_from_file_location("advisor_fixtures", path)
    fixtures = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixtures)
    schema = fixtures.S
    char = model.vocab.categories["character"].entries.index(model.character)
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
        sample = model.tok.encode_batch([frame], sort=True).samples()[0]
        if model.net.config.random_ban_input:
            sample.ban_cards = np.zeros(MAX_RANDOM_BAN_CARDS, np.int16)
        yield model.tok.collate([sample])
