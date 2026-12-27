# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownArgumentType=false, reportUnknownVariableType=false, reportArgumentType=false
# pyright: reportCallIssue=false
"""LangGraph behind one typed function: its signatures cannot be checked strictly."""

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from typing import cast

from langgraph.graph import END, START, StateGraph


@dataclass(frozen=True)
class Branch[S]:
    """`choose` returns one of `targets`, or `END`."""

    choose: Callable[[S], str]
    targets: tuple[str, ...]


def stream[S](
    schema: type[S],
    nodes: Mapping[str, Callable[[S], Mapping[str, object]]],
    edges: Mapping[str, str | Branch[S]],
    start: str,
    state: S,
) -> Iterator[S]:
    """Run the graph, yielding the whole state after each node.

    The caller keeps the last one, so that an exception from a node loses nothing before it.
    """
    builder = StateGraph(schema)
    for name, node in nodes.items():
        builder.add_node(name, node)
    builder.add_edge(START, start)
    for source, edge in edges.items():
        if isinstance(edge, str):
            builder.add_edge(source, edge)
        else:
            builder.add_conditional_edges(source, edge.choose, [*edge.targets, END])
    for values in builder.compile().stream(state, stream_mode="values"):
        yield cast("S", values)


__all__ = ["END", "Branch", "stream"]
