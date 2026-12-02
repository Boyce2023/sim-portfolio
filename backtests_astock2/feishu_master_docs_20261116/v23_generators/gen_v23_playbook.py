# -*- coding: utf-8 -*-
"""A股短线新策略标准开发手册 assembler."""
from v23_generators.gen_v23_playbook_a import build_playbook_part_a
from v23_generators.gen_v23_playbook_b import build_playbook_part_b


def build_playbook_v23():
    blocks_a = build_playbook_part_a()
    blocks_b, tables = build_playbook_part_b()
    return {
        "title": "A股短线新策略标准开发手册",
        "doc_id": None,
        "node_token": None,
        "blocks": blocks_a + blocks_b,
        "tables": tables,
        "img_paths": [],
    }
