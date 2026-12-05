"""Record of the MoE token dispatchers that a run built.

The config dump shows the dispatcher type and the flex dispatcher's backend, but these are settings: the backend
value is inert under any dispatcher type but flex. The line that this module gives names the classes of the objects
that a rank built: the token dispatcher of every MoE layer and, for the flex dispatcher, its communication manager
(``_HybridEPManager`` for the HybridEP backend). It is the engagement signature of the HybridEP lever.

Public names:
- ``describe_token_dispatchers``: the line for one rank's model chunks
"""

from __future__ import annotations

from collections import Counter

from megatron.core.transformer.moe.moe_layer import MoELayer
from megatron.core.transformer.moe.token_dispatcher import MoEFlexTokenDispatcher


def describe_token_dispatchers(model_chunks: list) -> str:
    """Describe the token dispatchers of a rank's model chunks in one line.

    For each chunk, the MoE layers are counted by the class of their token dispatcher and of that dispatcher's
    communication manager. Only the flex dispatcher has a manager, so the others read ``manager=none``. A chunk with no
    MoE layer reads ``moe_layers=0``.
    """
    parts = []
    for chunk_index, chunk in enumerate(model_chunks):
        classes: Counter = Counter()
        for module in chunk.modules():
            if isinstance(module, MoELayer):
                dispatcher = module.token_dispatcher
                manager = (
                    type(dispatcher._comm_manager).__name__
                    if isinstance(dispatcher, MoEFlexTokenDispatcher)
                    else "none"
                )
                classes[(type(dispatcher).__name__, manager)] += 1
        if not classes:
            parts.append(f"chunk{chunk_index} moe_layers=0")
        for (dispatcher_name, manager_name), count in sorted(classes.items()):
            parts.append(f"chunk{chunk_index} dispatcher={dispatcher_name} manager={manager_name} moe_layers={count}")
    return "; ".join(parts)
