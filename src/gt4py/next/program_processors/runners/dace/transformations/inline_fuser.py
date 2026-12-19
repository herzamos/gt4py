# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import copy
import warnings
from typing import Final, Iterable, Optional, Sequence, TypeAlias
import ast as pyast

import dace
import sympy
from dace import data as dace_data, subsets as dace_sbs, symbolic as dace_sym
from dace.sdfg import graph as dace_graph, nodes as dace_nodes, propagation as dace_propagation
from dace.transformation import helpers as dace_helpers, dataflow as dace_dataflow

from ordered_set import OrderedSet

from gt4py.next.program_processors.runners.dace import (
    sdfg_utils as gtx_dace_utils,
    transformations as gtx_transformations,
)


UnstructuredInlineSpec: TypeAlias = tuple[
    dace_nodes.MapExit,
    dace_nodes.AccessNode,
    dace_nodes.MapEntry, # consumer map entry
    dace_nodes.MapEntry, # inner map entry (can be different if inlining inside a _neighbor map_)
    dace_sbs.Range,
    dict[str, dace_sym.SymbolicType],
    dace.Memlet, # the memlet for the unstructured index array
    dace_nodes.Tasklet, # the deref tasklet
    dace_nodes.AccessNode, # the target/output access node of the original deref tasklet
    str, # subscript used for indexing into the produced array
]
InlineSpec: TypeAlias = tuple[
    dace_nodes.MapExit,
    dace_nodes.AccessNode,
    dace_nodes.MapEntry,
    dace_sbs.Range,
    dict[str, dace_sym.SymbolicType],
]
"""Specify how the inlining has to be performed.

The information is computed by the `find_nodes_to_inline()` function and returned as
its second return value (the first return value is the set of nodes that must be
inlined). The user should see it as an opaque structure.
"""


def inline_dataflow_into_map(
    sdfg: dace.SDFG,
    state: dace.SDFGState,
    edge: dace_graph.MultiConnectorEdge[dace.Memlet],
) -> Optional[tuple[dace_nodes.NestedSDFG, dace_nodes.AccessNode]]:
    """Tries to perform the inlining of `edge`.

    The function replaces the transmission, i.e. reading, of data through `edge`
    with an on-the-fly computation of the same data. The term inlining is used
    because the dataflow, that computes the transmitted data is embedded/inlined
    into the scope of `edge`.

    This function performs inlining in a single step or returns `None` if that
    is not possible. It is also possible to perform these two steps separately,
    if and how inlining is possible, see `find_nodes_to_inline()` and perform the
    actual inlining accordingly, see `perform_dataflow_inlining()`, separately.
    For more information please consult the documentation of these two functions.

    Args:
        sdfg: The SDFG on which we operate.
        state: The state in which `edge` is located.
        edge: The `edge` whose dataflow should be inlined.
    """
    extracted_information = find_nodes_to_inline(sdfg, state, edge)
    if extracted_information is None:
        return None

    return perform_dataflow_inlining(
        sdfg=sdfg,
        state=state,
        edge=edge,
        nodes_to_inline=extracted_information[0],
        inline_spec=extracted_information[1],
    )


def inline_unstructured_dataflow_into_map(
    sdfg: dace.SDFG,
    state: dace.SDFGState,
    edge: dace_graph.MultiConnectorEdge[dace.Memlet],
) -> Optional[dace_nodes.NestedSDFG]:

    extracted_information = find_unstructured_nodes_to_inline(sdfg, state, edge)
    if extracted_information is None:
        return None

    return perform_dataflow_unstructured_inlining(
        sdfg=sdfg,
        state=state,
        edge=edge,
        nodes_to_inline=extracted_information[0],
        inline_spec=extracted_information[1],
    )


def perform_dataflow_unstructured_inlining(
    sdfg: dace.SDFG,
    state: dace.SDFGState,
    edge: dace_graph.MultiConnectorEdge[dace.Memlet],
    nodes_to_inline: OrderedSet[dace_nodes.Node],
    inline_spec: UnstructuredInlineSpec,
) -> Optional[tuple[dace_nodes.NestedSDFG, dace_nodes.AccessNode]]:
    """Performs the second step, i.e. the actual inlining, of the dataflow.

    The function will use the information of `nodes_to_inline` and `inline_spec`,
    which was computed by `find_nodes_to_inline()`, to perform the inlining. The
    inlining essentially works by creating a nested SDFG inside the Map, where `edge`
    is located and replicate the dataflow into it. The function will also create an
    AccessNode that is used as output of the nested SDFG. Furthermore, the function
    will adjust all dataflow, that was going through `edge` such that it will pass
    through that AccessNode. As a final step the Memlet path of `edge` will be removed.

    Returns:
        The function returns two values. First it will return the nested SDFG that
        contains the dataflow needed for the computation. The second value is an
        AccessNode that is used as output of the nested SDFG.

    Args:
        sdfg: The SDFG on which we operate.
        state: The state in which `edge` is located.
        edge: The `edge` whose dataflow should be inlined.
        nodes_to_inline: The set of nodes that create the dataflow that is needed.
            This is the first return value of `find_nodes_to_inline()`.
        inline_spec: Auxiliary information how the inlining has to happen. This is
            the second return value of `find_nodes_to_inline()`.
    """
    (
        first_map_exit,
        intermediate_node,
        second_map_entry,
        second_inner_map_entry,
        exchange_subset,
        first_map_param_mapping,
        index_edge,
        deref_tlet,
        deref_target_access_node,
        subscript,
    ) = inline_spec
    assert len(nodes_to_inline) > 0
    nsdfg, input_node_map, output_name = _populate_nested_sdfg(
        sdfg=sdfg,
        state=state,
        nodes_to_replicate=nodes_to_inline,
        first_map_exit=first_map_exit,
        exchange_subset=exchange_subset,
        intermediate_node=intermediate_node,
    )

    unstructured_index_root_access = state.memlet_tree(index_edge).root().edge.src
    assert isinstance(unstructured_index_root_access, dace_nodes.AccessNode)
    # FIXME(benweb): we should probably check that the root access is from outside the map
    input_node_map[index_edge.data.data] = unstructured_index_root_access

    assert nsdfg.num_states() == 1
    # breakpoint()
    unstructured_index_state = nsdfg.add_state_before(
        nsdfg.start_block,
        is_start_block=True,
        assignments=first_map_param_mapping,
        # assignments=second_map_entry,
        # assignments={"i": f"{index_edge.data.data}[{index_edge.data.subset}]"},
    )
    # breakpoint()

    unstructured_index_root_data = unstructured_index_root_access.data
    unstructured_index_root_data_descr = sdfg.arrays[unstructured_index_root_data].clone()
    if unstructured_index_root_data not in nsdfg.arrays:
        nsdfg.add_datadesc(unstructured_index_root_data, unstructured_index_root_data_descr)

    # unstructured_index_state.add_access(unstructured_index_root_data)
    #
    # consumed_index_array_name, consumed_index_array = nsdfg.add_array(
    #     f"consumed_{unstructured_index_root_data}",
    #     (1,),
    #     unstructured_index_root_data_descr.dtype,
    #     storage=dace.dtypes.StorageType.Register,
    #     # transient=True, # FIXME(benweb): is this correct? won't it be removed by dead dataflow elimination?
    # )
    # unstructured_index_state.add_access(consumed_index_array_name)

    # breakpoint()
    # nsdfg.view()

    x = _unstructured_insert_nested_sdfg(
        sdfg=sdfg,
        state=state,
        edge_to_replace=edge,
        second_map_entry=second_map_entry,
        second_inner_map_entry=second_inner_map_entry,
        nsdfg=nsdfg,
        input_node_map=input_node_map,
        output_name=output_name,
        deref_tlet=deref_tlet,
        outer_output_node=deref_target_access_node,
        # first_map_param_mapping=first_map_param_mapping,
        intermediate_node=intermediate_node,
    )
    # sdfg.view()
    return x


def perform_dataflow_inlining(
    sdfg: dace.SDFG,
    state: dace.SDFGState,
    edge: dace_graph.MultiConnectorEdge[dace.Memlet],
    nodes_to_inline: OrderedSet[dace_nodes.Node],
    inline_spec: InlineSpec,
) -> Optional[tuple[dace_nodes.NestedSDFG, dace_nodes.AccessNode]]:
    """Performs the second step, i.e. the actual inlining, of the dataflow.

    The function will use the information of `nodes_to_inline` and `inline_spec`,
    which was computed by `find_nodes_to_inline()`, to perform the inlining. The
    inlining essentially works by creating a nested SDFG inside the Map, where `edge`
    is located and replicate the dataflow into it. The function will also create an
    AccessNode that is used as output of the nested SDFG. Furthermore, the function
    will adjust all dataflow, that was going through `edge` such that it will pass
    through that AccessNode. As a final step the Memlet path of `edge` will be removed.

    Returns:
        The function returns two values. First it will return the nested SDFG that
        contains the dataflow needed for the computation. The second value is an
        AccessNode that is used as output of the nested SDFG.

    Args:
        sdfg: The SDFG on which we operate.
        state: The state in which `edge` is located.
        edge: The `edge` whose dataflow should be inlined.
        nodes_to_inline: The set of nodes that create the dataflow that is needed.
            This is the first return value of `find_nodes_to_inline()`.
        inline_spec: Auxiliary information how the inlining has to happen. This is
            the second return value of `find_nodes_to_inline()`.
    """
    (
        first_map_exit,
        intermediate_node,
        second_map_entry,
        exchange_subset,
        first_map_param_mapping,
    ) = inline_spec
    assert len(nodes_to_inline) > 0
    nsdfg, input_node_map, output_name = _populate_nested_sdfg(
        sdfg=sdfg,
        state=state,
        nodes_to_replicate=nodes_to_inline,
        first_map_exit=first_map_exit,
        exchange_subset=exchange_subset,
        intermediate_node=intermediate_node,
    )

    return _insert_nested_sdfg(
        sdfg=sdfg,
        state=state,
        edge_to_replace=edge,
        second_map_entry=second_map_entry,
        nsdfg=nsdfg,
        input_node_map=input_node_map,
        output_name=output_name,
        first_map_param_mapping=first_map_param_mapping,
        intermediate_node=intermediate_node,
    )


def find_nodes_to_inline(
    sdfg: dace.SDFG,
    state: dace.SDFGState,
    edge: dace_graph.MultiConnectorEdge[dace.Memlet],
) -> Optional[tuple[OrderedSet[dace_nodes.Node], InlineSpec]]:
    """First step of dataflow inlining, computing the inline specification.

    The inline specification describes how the inlining of dataflow has to be done.
    The values computed by this function must be passed to `perform_dataflow_inlining()`
    for actually inlining dataflow.
    The function will analyze how a read through `edge` can be replaced by direct
    computations. If this is not possible then the function returns `None`.

    Currently the following restrictions (not exhaustive) are imposed on the dataflow:
    - `edge` must be an outgoing edge of a top level MapEntry.
    - The generating dataflow, i.e. the one that is inlined, must be inside a Map.
    - The intermediate between the two Maps can only have one producer, i.e. incoming
        degree of 1. Note that in GT4Py this means that there is no other AccessNode
        that refers to the same data with an incoming edge.
    - All data dependencies must be met. This means that `edge` can only consume data
        that is generated by a single iteration of the first data.

    Return:
        The function returns two values. The first is a `set` that contains all nodes
        that have to be inlined (the two Map nodes of the generating Map are not
        included). The second value are auxiliary data for the inlining in an
        unspecified format.

    Args:
        sdfg: The SDFG on which we operate.
        state: The state in which `edge` is located.
        edge: The `edge` whose dataflow should be inlined.
    """
    scope_dict = state.scope_dict()

    # Must be connected to a top level MapEntry.
    if not isinstance(edge.src, dace_nodes.MapEntry):
        return None
    second_map_entry: dace_nodes.MapEntry = edge.src
    if scope_dict[edge.src] is not None:
        return None

    # Check the Memlet.
    if edge.data.get_src_subset(edge, state) is None:
        return None
    if edge.data.wcr is not None:
        return None

    # We require that every access in the edge is either a literal digit, such as
    #  `1` but also `1:3` or that exactly one symbol that is also map parameter is
    #  used to do the index. Note that this does allow accesses such as
    #  `a[map_index:(map_index + 4)]` but not accesses such as `a[map_index:(map_index + symb)]`
    #  or `a[some_other_symbol]`. Furthermore, we require that all parameters of the
    #  second Map are used for the access (exception see below). These rule are used
    #  to ensure that one iteration of the first Map is enough to satisfy all data
    #  dependencies of the second Map.
    avail_second_map_param = {param for param in second_map_entry.map.params}
    literal_index_access_dims: list[int] = []
    for dim, (start, stop, step) in enumerate(edge.data.src_subset):
        if (step != 1) == True:  # noqa: E712 [true-false-comparison]  # SymPy comparison
            return None

        if gtx_dace_utils.is_compile_time_size(start):
            # The start index is a digit, we require that the end is also a digit.
            if not gtx_dace_utils.is_compile_time_size(stop):
                return None

            # There is an access done using a literal.
            literal_index_access_dims.append(dim)

        else:
            # The start index is a symbol. We require that it is an unused parameter
            #  and that the stop is also that parameter.
            start_symbols = {str(sym) for sym in start.free_symbols}
            if len(start_symbols) != 1:
                return None
            elif start_symbols.issubset(avail_second_map_param):
                stop_symbols = {str(sym) for sym in stop.free_symbols}
                if start_symbols != stop_symbols:
                    return None
                avail_second_map_param.remove(next(iter(start_symbols)))

    # Usually we require that all parameters of the second Map are used for the
    #  access. The main reason is to prevent some slicing, i.e. to ensure that
    #  the access is not done later. However, this prevents the second Map to read
    #  from a Map that has less dimensions. Thus as an exception we allow that case
    #  if all accesses are done using parameters, then not all of them have
    #  to be used.
    if (len(literal_index_access_dims) != 0) and (len(avail_second_map_param) != 0):
        return None

    # We restrict the destination nodes to Taklets and AccessNodes because these node
    #  types are simple to modify. However, even the Tasklet could be hard to handle,
    #  in some cases (such as `deref` Tasklets).
    # TODO(phimuell): Allow more node types, especially NestedSDFGs in certain cases.
    for leave_edge in state.memlet_tree(edge).leaves():
        if not isinstance(leave_edge.dst, (dace_nodes.AccessNode, dace_nodes.Tasklet)):
            return None

    # There must be an intermediate that is only generated by a single source.
    #  NOTE: We omit the check that the intermediate is single use data here.
    intermediate_node: dace_nodes.Node = next(
        iter(state.in_edges_by_connector(edge.src, "IN_" + edge.src_conn[4:]))
    ).src
    if not isinstance(intermediate_node, dace_nodes.AccessNode):
        return None
    if state.in_degree(intermediate_node) != 1:
        return None

    # The producer must be a Map.
    producing_edge = next(iter(state.in_edges(intermediate_node)))
    if not isinstance(producing_edge.src, dace_nodes.MapExit):
        return None
    first_map_exit: dace_nodes.MapExit = producing_edge.src

    # Dynamic Map ranges are not yet supported.
    # TODO(phimuell): Lift this restriction.
    first_map_entry: dace_nodes.MapEntry = state.entry_node(first_map_exit)
    if any(
        iedge.dst_conn is None or (not iedge.dst_conn.startswith("IN_"))
        for iedge in state.in_edges(first_map_entry)
    ):
        return None

    # NOTE: On an `OUT_` connector of a MapExit node multiple edges can converge,
    #   we can not handle that thus we have to restrict that case.
    writing_edges = [
        iedge
        for iedge in state.in_edges_by_connector(
            first_map_exit, "IN_" + producing_edge.src_conn[4:]
        )
    ]
    if len(writing_edges) != 1:
        return None

    first_map_param_mapping = _get_first_map_parameter_to_second_map_mapping(
        state=state,
        first_map=first_map_exit.map,
        write_edge=writing_edges[0],
        second_map=edge.src.map,
        read_edge=edge,
    )

    # Check the data dependencies. It is a little bit different compared to classical
    #  MapFusionVertical, where the two iterations are coupled. Here the restriction
    #  is that there exists _one_ iteration of the first Map that, generates the data
    #  that _another_ iteration of the second Map needs. This is a much weaker restriction
    #  but also harder to check. As a first approximation we look at the shape of the
    #  data that is generated and consumed.
    #  To avoid dynamic allocation we require that the exchange set has a constant size.
    consumer_subset = edge.data.src_subset
    consumer_shape = consumer_subset.size()
    producer_subset = writing_edges[0].data.get_dst_subset(writing_edges[0], state)
    producer_shape = producer_subset.size()
    for cshp, pshp in zip(consumer_shape, producer_shape, strict=True):
        if not gtx_dace_utils.is_compile_time_size(pshp):
            return None
        if (cshp <= pshp) == True:  # noqa: E712 [true-false-comparison]  # SymPy comparison
            continue
        return None

    # If a dimension of the intermediate is accessed not by a Map parameter, we require
    #  that that range is known at generation time, see above. In addition to that we
    #  require that the range starts at zero. The only reason for that is that it makes
    #  computing the correction offset much simpler.
    # TODO(phimuell): Allow non-zero start index for intermediate access.
    for literal_index_access_dim in literal_index_access_dims:
        if producer_subset[literal_index_access_dim][0] != 0:
            return None

    # Collect all the nodes that give rise to the data.
    generating_nodes = gtx_transformations.utils.find_upstream_nodes(
        start=first_map_exit,
        state=state,
        start_connector="IN_" + producing_edge.src_conn[4:],
        limit_node=state.entry_node(first_map_exit),
    )
    assert first_map_exit not in generating_nodes
    assert state.entry_node(first_map_exit) not in generating_nodes
    assert len(generating_nodes) >= 1

    # For syntactical reasons we require that all outgoing edges of the nodes in
    #  `generating_nodes` must lead to nodes that are also in that set, or go to
    #  the MapExit node (in which case the outgoing edge must be `edge`). The only
    #  exceptions are AccessNode. Technically we could also handle Tasklets, but
    #  they would require a little bit more work in `_populated_nsdfg()`.
    for generating_node in generating_nodes:
        for oedge in state.out_edges(generating_node):
            if oedge.dst is first_map_exit:
                assert oedge is writing_edges[0]
            elif oedge.dst not in generating_nodes:
                if isinstance(oedge.src, dace_nodes.AccessNode) and (
                    not gtx_transformations.utils.is_view(oedge.src, sdfg)
                ):
                    continue
                return None

    return (
        generating_nodes,
        (
            first_map_exit,
            intermediate_node,
            edge.src,
            producer_shape,
            first_map_param_mapping,
        ),
    )


def find_unstructured_nodes_to_inline(
    sdfg: dace.SDFG,
    state: dace.SDFGState,
    edge: dace_graph.MultiConnectorEdge[dace.Memlet],
) -> Optional[tuple[OrderedSet[dace_nodes.Node], UnstructuredInlineSpec]]:
    """First step of dataflow inlining, computing the inline specification.

    The inline specification describes how the inlining of dataflow has to be done.
    The values computed by this function must be passed to `perform_dataflow_inlining()`
    for actually inlining dataflow.
    The function will analyze how a read through `edge` can be replaced by direct
    computations. If this is not possible then the function returns `None`.

    Currently the following restrictions (not exhaustive) are imposed on the dataflow:
    - `edge` must be an outgoing edge of a top level MapEntry.
    - The generating dataflow, i.e. the one that is inlined, must be inside a Map.
    - The intermediate between the two Maps can only have one producer, i.e. incoming
        degree of 1. Note that in GT4Py this means that there is no other AccessNode
        that refers to the same data with an incoming edge.
    - All data dependencies must be met. This means that `edge` can only consume data
        that is generated by a single iteration of the first data.

    Return:
        The function returns two values. The first is a `set` that contains all nodes
        that have to be inlined (the two Map nodes of the generating Map are not
        included). The second value are auxiliary data for the inlining in an
        unspecified format.

    Args:
        sdfg: The SDFG on which we operate.
        state: The state in which `edge` is located.
        edge: The `edge` whose dataflow should be inlined.
    """
    scope_dict = state.scope_dict()

    # Must be connected to a top level MapEntry.
    if not isinstance(edge.src, dace_nodes.MapEntry):
        return None
    second_map_entry: dace_nodes.MapEntry = edge.src
    if scope_dict[edge.src] is not None:
        return None

    # Check the Memlet.
    if edge.data.get_src_subset(edge, state) is None:
        return None
    if edge.data.wcr is not None:
        return None

    # FIXME(benweb): Is it really ok not to impose restrictions on `edge.data.src_subset`?
    # Generally, we can allow large ranges in the memlet, because the indirection might have a large _index space_.
    # However, we have to be careful, if, e.g., the subset could change the _index space_. 🤔
    # Maybe, we should just require that the full range is always used in the consumer, and
    # check the various relevant memlets between the producer/consumer nodes (including inside the maps).
    # See commented-out code from structured inlining below...

    # # We require that every access in the edge is either a literal digit, such as
    # #  `1` but also `1:3` or that exactly one symbol that is also map parameter is
    # #  used to do the index. Note that this does allow accesses such as
    # #  `a[map_index:(map_index + 4)]` but not accesses such as `a[map_index:(map_index + symb)]`
    # #  or `a[some_other_symbol]`. Furthermore, we require that all parameters of the
    # #  second Map are used for the access (exception see below). These rule are used
    # #  to ensure that one iteration of the first Map is enough to satisfy all data
    # #  dependencies of the second Map.
    # avail_second_map_param = {param for param in second_map_entry.map.params}
    # literal_index_access_dims: list[int] = []
    # for dim, (start, stop, step) in enumerate(edge.data.src_subset):
    #     if (step != 1) == True:  # noqa: E712 [true-false-comparison]  # SymPy comparison
    #         return None
    #
    #     # NOTE(benweb): modified here compared to the original version
    #
    #     if not gtx_dace_utils.is_compile_time_size(start):
    #         return None
    #     # The start index is a digit, we require that the end is also a digit.
    #     if not gtx_dace_utils.is_compile_time_size(stop):
    #         return None
    #
    #     # There is an access done using a literal.
    #     literal_index_access_dims.append(dim)
    #
    #     else:
    #         # The start index is a symbol. We require that it is an unused parameter
    #         #  and that the stop is also that parameter.
    #         start_symbols = {str(sym) for sym in start.free_symbols}
    #         if len(start_symbols) != 1:
    #             return None
    #         elif start_symbols.issubset(avail_second_map_param):
    #             stop_symbols = {str(sym) for sym in stop.free_symbols}
    #             if start_symbols != stop_symbols:
    #                 return None
    #             avail_second_map_param.remove(next(iter(start_symbols)))
    #
    # # Usually we require that all parameters of the second Map are used for the
    # #  access. The main reason is to prevent some slicing, i.e. to ensure that
    # #  the access is not done later. However, this prevents the second Map to read
    # #  from a Map that has less dimensions. Thus as an exception we allow that case
    # #  if all accesses are done using parameters, then not all of them have
    # #  to be used.
    # if (len(literal_index_access_dims) != 0) and (len(avail_second_map_param) == 0):
    #     return None

    # We restrict the destination nodes to Taklets and AccessNodes because these node
    #  types are simple to modify. However, even the Tasklet could be hard to handle,
    #  in some cases (such as `deref` Tasklets).
    # TODO(phimuell): Allow more node types, especially NestedSDFGs in certain cases.
    # FIXME(benweb): add support for map
    # FIXME(benweb): a `memlet_tree` seems overly aggressive, maybe just limit to `edge`
    # directly going into one of the supported nodes...
    for leave_edge in state.memlet_tree(edge).leaves():
        if not isinstance(leave_edge.dst, (dace_nodes.AccessNode, dace_nodes.Tasklet)):
            print(f"{sdfg.name}: Failed unstructured inlining because of unsupported node type in consumer '{type(leave_edge.dst)}'!")
            return None

    # There must be an intermediate that is only generated by a single source.
    intermediate_node: dace_nodes.Node = next(
        iter(state.in_edges_by_connector(edge.src, "IN_" + edge.src_conn[4:]))
    ).src
    if not isinstance(intermediate_node, dace_nodes.AccessNode):
        return None
    if state.in_degree(intermediate_node) != 1:
        return None
    # NOTE(benweb): maybe allow other consumers and add a flag for it
    if state.out_degree(intermediate_node) != 1:
        return None

    # The producer must be a Map.
    producing_edge = next(iter(state.in_edges(intermediate_node)))
    if not isinstance(producing_edge.src, dace_nodes.MapExit):
        return None
    first_map_exit: dace_nodes.MapExit = producing_edge.src

    # Dynamic Map ranges are not yet supported.
    # TODO(phimuell): Lift this restriction.
    first_map_entry: dace_nodes.MapEntry = state.entry_node(first_map_exit)
    if any(
        iedge.dst_conn is None or (not iedge.dst_conn.startswith("IN_"))
        for iedge in state.in_edges(first_map_entry)
    ):
        return None

    # NOTE: On an `OUT_` connector of a MapExit node multiple edges can converge,
    #   we can not handle that thus we have to restrict that case.
    writing_edges = [
        iedge
        for iedge in state.in_edges_by_connector(
            first_map_exit, "IN_" + producing_edge.src_conn[4:]
        )
    ]
    if len(writing_edges) != 1:
        return None

    second_inner_map = second_map = edge.src

    deref_tlet = edge.dst

    # the deref tasklet can be inside a map:
    if isinstance(deref_tlet, dace_nodes.MapEntry):
        second_inner_map = deref_tlet
        map_edge = next(filter(
            lambda e: edge.dst_conn.removeprefix("IN_") == e.src_conn.removeprefix("OUT_"),
            state.out_edges(deref_tlet)
        ))
        if edge.data.subset != map_edge.data.subset:
            assert False
            return None
        edge = map_edge
        deref_tlet = map_edge.dst

    if not isinstance(deref_tlet, dace.nodes.Tasklet):
        return None

    # deref tasklet only has one output and it's an access node
    out_edges = state.out_edges(deref_tlet)
    if 1 != len(out_edges):
        return None
    deref_target = out_edges[0].dst
    # TODO(benweb): should also check that it's actually an access node of a scalar
    if not isinstance(deref_target, dace_nodes.AccessNode):
        return None

    in_edges = state.in_edges(deref_tlet)
    if 2 != len(in_edges):
        return None
    index_edge = in_edges[1] if in_edges[0] == edge else in_edges[0]

    if deref_tlet.code.language != dace.Language.Python:
        return None

    match deref_tlet.code.code:
        case [
            pyast.Assign(
                targets=[pyast.Name()],
                value=pyast.Subscript(
                    value=pyast.Name(id=edge.dst_conn),
                    slice=pyast.expr() as deref_index,
                ),
            )
        ]:
            # FIXME(benweb): probably have to replace the connector with the memlet
            if isinstance(deref_index, pyast.Tuple):
                deref_index = tuple(map(pyast.unparse, deref_index.elts))
            else:
                deref_index = (pyast.unparse(deref_index),)
        case _:
            return None

    first_map_param_mapping = _get_unstructured_first_map_parameter_to_second_map_mapping2(
        state=state,
        first_map=first_map_exit.map,
        write_edge=writing_edges[0],
        second_map=second_map.map,
        read_edge=edge,
        deref_indices=deref_index,
        indices_edge=index_edge,
    )

    # Check the data dependencies. It is a little bit different compared to classical
    #  MapFusionVertical, where the two iterations are coupled. Here the restriction
    #  is that there exists _one_ iteration of the first Map that, generates the data
    #  that _another_ iteration of the second Map needs. This is a much weaker restriction
    #  but also harder to check. As a first approximation we look at the shape of the
    #  data that is generated and consumed.
    #  To avoid dynamic allocation we require that the exchange set has a constant size (1).
    producer_subset = writing_edges[0].data.get_dst_subset(writing_edges[0], state)
    producer_shape = producer_subset.size()
    for pshp in producer_shape:
        if not gtx_dace_utils.is_compile_time_size(pshp):
            return None
        # NOTE(benweb): we could technically allow more than one element to be produced in an iteration
        if (1 == pshp) == True:  # noqa: E712 [true-false-comparison]  # SymPy comparison
            continue
        return None

    # FIXME(benweb): not clear how to translate this, probably just require that the
    # consumer uses the full range in its memlets until the deref operation/tasklet?

    # If a dimension of the intermediate is accessed not by a Map parameter, we require
    #  that that range is known at generation time, see above. In addition to that we
    #  require that the range starts at zero. The only reason for that is that it makes
    #  computing the correction offset much simpler.
    # # TODO(phimuell): Allow non-zero start index for intermediate access.
    # for literal_index_access_dim in literal_index_access_dims:
    #     if producer_subset[literal_index_access_dim][0] != 0:
    #         return None

    # Collect all the nodes that give rise to the data.
    generating_nodes = gtx_transformations.utils.find_upstream_nodes(
        start=first_map_exit,
        state=state,
        start_connector="IN_" + producing_edge.src_conn[4:],
        limit_node=state.entry_node(first_map_exit),
    )
    assert first_map_exit not in generating_nodes
    assert state.entry_node(first_map_exit) not in generating_nodes
    assert len(generating_nodes) >= 1

    # For syntactical reasons we require that all outgoing edges of the nodes in
    #  `generating_nodes` must lead to nodes that are also in that set, or go to
    #  the MapExit node (in which case the outgoing edge must be `edge`). The only
    #  exceptions are AccessNode. Technically we could also handle Tasklets, but
    #  they would require a little bit more work in `_populated_nsdfg()`.
    for generating_node in generating_nodes:
        for oedge in state.out_edges(generating_node):
            if oedge.dst is first_map_exit:
                assert oedge is writing_edges[0]
            elif oedge.dst not in generating_nodes:
                if isinstance(oedge.src, dace_nodes.AccessNode) and (
                    not gtx_transformations.utils.is_view(oedge.src, sdfg)
                ):
                    continue
                return None

    return (
        generating_nodes,
        (
            first_map_exit,
            intermediate_node,
            second_map,
            second_inner_map,
            producer_shape,
            first_map_param_mapping,
            index_edge,
            deref_tlet,
            deref_target,
            deref_index,
        ),
    )


def _unstructured_insert_nested_sdfg(
    sdfg: dace.SDFG,
    state: dace.SDFGState,
    edge_to_replace: dace_graph.MultiConnectorEdge[dace.Memlet],
    second_map_entry: dace_nodes.MapEntry,
    second_inner_map_entry: dace_nodes.MapEntry,
    nsdfg: dace.SDFG,
    input_node_map: dict[str, dace_nodes.Node],
    output_name: str,
    deref_tlet: dace_nodes.AccessNode,
    outer_output_node: dace_nodes.AccessNode,
    # first_map_param_mapping: dict[str, dace_sym.SymbolicType],
    intermediate_node: dace_nodes.AccessNode,
) -> dace_nodes.NestedSDFG:
    """Helper function for the `perform_dataflow_inlining()` step.

    After `_populate_nested_sdfg()` has prepared the nested SDFG, this function
    is used to insert it into the second Map scope and to rewire the internal
    dataflow to actually use it. It will also remove the Memlet path of
    `edge_to_replace`.
    """

    # Find all data that is already inside Map.
    nodes_available_in_second_map: Final[dict[dace_nodes.AccessNode, str]] = {
        iedge.src: "OUT_" + iedge.dst_conn[3:]
        for iedge in state.in_edges(second_map_entry)
        # TODO(phimuell): Remove the view check once `_populate_nested_sdfg()` is able to handle them.
        if isinstance(iedge.src, dace_nodes.AccessNode)
        and (not gtx_transformations.utils.is_view(iedge.src, sdfg))
    }

    nsdfg_node = state.add_nested_sdfg(
        sdfg=nsdfg,
        inputs=input_node_map.keys(),
        outputs={output_name: None},
        # symbol_mapping=first_map_param_mapping,
    )

    if second_map_entry != second_inner_map_entry:
        second_inner_path = [second_map_entry, second_inner_map_entry, nsdfg_node]
    else:
        second_inner_path = [second_map_entry, nsdfg_node]

    for input_name, required_node in input_node_map.items():
        if required_node in nodes_available_in_second_map:
            conn_to_use = nodes_available_in_second_map[required_node]

            # Update the range to ensure that everything is mapped into it.
            memlet_path_to_widen = state.memlet_path(
                next(iter(state.in_edges_by_connector(second_map_entry, "IN_" + conn_to_use[4:])))
            )
            for edge in memlet_path_to_widen:
                edge.data.try_initialize(
                    sdfg, state, edge
                )  # There is not `Memlet::set_src_subset()`.
                edge.data.src_subset = dace_sbs.Range.from_array(sdfg.arrays[required_node.data])
                if edge.dst is second_map_entry:
                    break
            else:
                raise RuntimeError("Unreachable code.")

        else:
            conn_to_use = second_map_entry.next_connector(try_name=input_name)
            second_map_entry.add_scope_connectors(conn_to_use)
            state.add_edge(
                required_node,
                None,
                second_map_entry,
                "IN_" + conn_to_use,
                dace.Memlet.from_array(required_node.data, required_node.desc(sdfg)),
            )
            conn_to_use = "OUT_" + conn_to_use

        # Connect to the nested SDFG
        state.add_memlet_path(
            *second_inner_path,
            memlet=dace.Memlet.from_array(required_node.data, required_node.desc(sdfg)),
            src_conn=conn_to_use,
            dst_conn=input_name,
        )

    # In case there is no input use an empty edge to bind the nested SDFG into the scope.
    if len(input_node_map) == 0:
        state.add_edge(
            second_map_entry,
            None,
            nsdfg_node,
            None,
            dace.Memlet(),
        )

    state.add_edge(
        nsdfg_node,
        output_name,
        outer_output_node,
        None,
        dace.Memlet(f"{outer_output_node.data}[0]"),
    )

    # FIXME(benweb): can probably remove `edge_to_replace`

    # Now removing the edge that we just replaced. We will only replace at most the
    #  Memlet path, the actual source, i.e. the first Map, will still be there.
    #  To remove it, one should call a dead dataflow elimination.
    # state.remove_memlet_path(edge_to_replace)

    # remove deref tasklet and its directly connected edges
    for e in state.in_edges(deref_tlet):
        state.remove_memlet_path(e)
    out_edges = state.out_edges(deref_tlet)
    assert 1 == len(out_edges)
    state.remove_memlet_path(out_edges[0])
    state.remove_node(deref_tlet)

    # sdfg.view()
    # breakpoint()

    return nsdfg_node


def _insert_nested_sdfg(
    sdfg: dace.SDFG,
    state: dace.SDFGState,
    edge_to_replace: dace_graph.MultiConnectorEdge[dace.Memlet],
    second_map_entry: dace_nodes.MapEntry,
    nsdfg: dace.SDFG,
    input_node_map: dict[str, dace_nodes.Node],
    output_name: str,
    first_map_param_mapping: dict[str, dace_sym.SymbolicType],
    intermediate_node: dace_nodes.AccessNode,
) -> tuple[dace_nodes.NestedSDFG, dace_nodes.AccessNode]:
    """Helper function for the `perform_dataflow_inlining()` step.

    After `_populate_nested_sdfg()` has prepared the nested SDFG, this function
    is used to insert it into the second Map scope and to rewire the internal
    dataflow to actually use it. It will also remove the Memlet path of
    `edge_to_replace`.
    """

    # Find all data that is already inside Map.
    nodes_available_in_second_map: Final[dict[dace_nodes.AccessNode, str]] = {
        iedge.src: "OUT_" + iedge.dst_conn[3:]
        for iedge in state.in_edges(second_map_entry)
        # TODO(phimuell): Remove the view check once `_populate_nested_sdfg()` is able to handle them.
        if isinstance(iedge.src, dace_nodes.AccessNode)
        and (not gtx_transformations.utils.is_view(iedge.src, sdfg))
    }

    nsdfg_node = state.add_nested_sdfg(
        sdfg=nsdfg,
        inputs=input_node_map.keys(),
        outputs={output_name: None},
        symbol_mapping=first_map_param_mapping,
    )

    for input_name, required_node in input_node_map.items():
        if required_node in nodes_available_in_second_map:
            conn_to_use = nodes_available_in_second_map[required_node]

            # Update the range to ensure that everything is mapped into it.
            memlet_path_to_widen = state.memlet_path(
                next(iter(state.in_edges_by_connector(second_map_entry, "IN_" + conn_to_use[4:])))
            )
            for edge in memlet_path_to_widen:
                edge.data.try_initialize(
                    sdfg, state, edge
                )  # There is not `Memlet::set_src_subset()`.
                edge.data.src_subset = dace_sbs.Range.from_array(sdfg.arrays[required_node.data])
                if edge.dst is second_map_entry:
                    break
            else:
                raise RuntimeError("Unreachable code.")

        else:
            conn_to_use = second_map_entry.next_connector(try_name=input_name)
            second_map_entry.add_scope_connectors(conn_to_use)
            state.add_edge(
                required_node,
                None,
                second_map_entry,
                "IN_" + conn_to_use,
                dace.Memlet.from_array(required_node.data, required_node.desc(sdfg)),
            )
            conn_to_use = "OUT_" + conn_to_use

        # Connect to the nested SDFG
        state.add_edge(
            second_map_entry,
            conn_to_use,
            nsdfg_node,
            input_name,
            dace.Memlet.from_array(required_node.data, required_node.desc(sdfg)),
        )

    # In case there is no input use an empty edge to bind the nested SDFG into the scope.
    if len(input_node_map) == 0:
        state.add_edge(
            second_map_entry,
            None,
            nsdfg_node,
            None,
            dace.Memlet(),
        )

    # Now rewire the output.
    #  Instead of reading from the intermediate, we will now read from the output of the
    #  nested SDFG. For which we create a dedicated output.
    outer_output_name = sdfg.add_datadesc(
        output_name,
        nsdfg.arrays[output_name].clone(),
        find_new_name=True,
    )
    sdfg.arrays[outer_output_name].transient = True
    outer_output_node = state.add_access(outer_output_name)

    state.add_edge(
        nsdfg_node,
        output_name,
        outer_output_node,
        None,
        dace.Memlet.from_array(outer_output_name, sdfg.arrays[outer_output_name]),
    )

    offset = _compute_offset(edge_to_replace, second_map_entry.map.params)

    # NOTE: `_populate_nested_sdfg()` always creates a single element output (one
    #   value per consumer iteration), so the replacing read must address that
    #   buffer, not the original N-D subset of the intermediate.
    outer_output_desc = sdfg.arrays[outer_output_name]
    if outer_output_desc.total_size == 1:
        assert edge_to_replace.data.src_subset.num_elements() == 1
        replacing_subset = dace_sbs.Range.from_array(outer_output_desc)
    else:
        replacing_subset = edge_to_replace.data.src_subset.offset_new(offset, negative=True)

    replaced_edge = state.add_edge(
        outer_output_node,
        None,
        edge_to_replace.dst,
        edge_to_replace.dst_conn,
        dace.Memlet(
            data=outer_output_name,
            subset=replacing_subset,
            other_subset=copy.deepcopy(edge_to_replace.data.get_dst_subset(edge_to_replace, state)),
        ),
    )

    # Readjust all accesses.
    gtx_transformations.utils.reconfigure_dataflow_after_rerouting(
        is_producer_edge=False,
        new_edge=replaced_edge,
        ss_offset=offset,
        state=state,
        sdfg=sdfg,
        old_node=intermediate_node,
        new_node=outer_output_node,
    )

    # Now removing the edge that we just replaced. We will only replace at most the
    #  Memlet path, the actual source, i.e. the first Map, will still be there.
    #  To remove it, one should call a dead dataflow elimination.
    state.remove_memlet_path(edge_to_replace)

    return nsdfg_node, outer_output_node


def _populate_nested_sdfg(
    sdfg: dace.SDFG,
    state: dace.SDFGState,
    nodes_to_replicate: OrderedSet[dace_nodes.Node],
    first_map_exit: dace_nodes.MapExit,
    exchange_subset: dace_sbs.Range,
    intermediate_node: dace_nodes.AccessNode,
) -> tuple[dace.SDFG, dict[str, dace_nodes.Node], str]:
    """Helper function for the `perform_dataflow_inlining()` step.

    This is the first step of the inlining. The function will generate an SDFG
    and replicate the dataflow described by `nodes_to_replicate`. It will also
    prepare the mapping of all external data into the nested SDFG.
    """
    nsdfg = dace.SDFG(f"_inline_fused_nested_sdfg_{sdfg.name}_{first_map_exit.map.label}")
    nstate = nsdfg.add_state(is_start_block=True)

    # Maps the name of the input to the node on the outside that supplies it.
    input_node_map: dict[str, dace_nodes.Node] = dict()

    # Replicate the nodes into the nested SDFG.
    replicated_node_map: dict[dace_nodes.Node, dace_nodes.Node] = {}
    for node_to_replicate in nodes_to_replicate:
        if (
            isinstance(node_to_replicate, dace_nodes.AccessNode)
            and node_to_replicate.data not in nsdfg.arrays
        ):
            dname = node_to_replicate.data
            ddesc = sdfg.arrays[dname]
            nsdfg.add_datadesc(dname, ddesc.clone())
        replicated_node = copy.deepcopy(node_to_replicate)
        replicated_node_map[node_to_replicate] = replicated_node
        nstate.add_node(replicated_node)

    # This is the name used to store the output.
    output_name: Optional[str] = None

    # Replicate the connections.
    first_map_entry = state.entry_node(first_map_exit)
    for node_to_replicate in nodes_to_replicate:
        replicated_node = replicated_node_map[node_to_replicate]

        # All outgoing edges, with one exception, lead to a node that also has been
        #  replicated, and we can thus simply copy it. The exception is the final
        #  output edge, which connects the node to the first MapExit node and would
        #  write into the intermediate. Instead of this we create a new output node
        #  node and connect to it.
        for oedge in state.out_edges(node_to_replicate):
            dst_node = oedge.dst

            if dst_node is first_map_exit:
                # A connection to the MapExit node is indicating that we now write to
                #  the output, which is ultimately the intermediate. But since we can
                #  not use it we have to create a replacement.
                if output_name is not None:
                    raise ValueError("Found multiple connection to the MapExit node.")
                assert dst_node not in nodes_to_replicate

                # FIXME(amherz): MAybe here scalar woudl also be okay? I think it is also better
                #   because then transformations like RemoveScalarCopies and TaskletFusion can optimize it,
                #   right now I think they could struggle
                output_name, output_desc = nsdfg.add_array(
                    f"__inline_fuser_replacing_{intermediate_node.data}",
                    shape=(1,),
                    # shape=tuple(exchange_subset),
                    dtype=intermediate_node.desc(sdfg).dtype,
                    find_new_name=True,
                    transient=False,
                )
                nstate.add_edge(
                    replicated_node_map[oedge.src],
                    oedge.src_conn,
                    nstate.add_access(output_name),
                    None,
                    memlet=dace.Memlet(
                        data=output_name,
                        subset=dace_sbs.Range.from_array(output_desc),
                        other_subset=copy.deepcopy(oedge.data.get_src_subset(oedge, state)),
                    ),
                )

            elif oedge.src not in nodes_to_replicate:
                # This connection leads to a node that has not been replicated into the
                #  nested SDFG. This is only allowed if `oedge.src` is an AccessNode in
                #  that case we simply do not generate this edge. All other cases
                #  are harder to handle.
                # NOTE: In some cases it would be possible to handle views.
                if (
                    not isinstance(oedge.src, dace_nodes.AccessNode)
                ) or gtx_transformations.utils.is_view(oedge.src, sdfg):
                    raise NotImplementedError(
                        "Connections to a non replicated node are only allowed if the source node is an AccessNode"
                    )

                warnings.warn(
                    "Detected computation of data that might not be needed in inline fuser.",
                    stacklevel=0,
                )

            else:
                # A normal connection to a node that is also mapped into the nested
                #  SDFG. We just replicate it.
                nstate.add_edge(
                    replicated_node_map[oedge.src],
                    oedge.src_conn,
                    replicated_node_map[oedge.dst],
                    oedge.dst_conn,
                    dace.Memlet.from_memlet(oedge.data),
                )

        # We have to look at the input connections separately. There are two types of
        #  them. The first type comes from a node that has been replicated and was
        #  handled by the loop above. The second kind are connections from the
        #  MapEntry node. Such connections will trigger the mapping of the data from
        #  outside the Map into the nested SDFG.
        for iedge in state.in_edges(node_to_replicate):
            src_node = iedge.src
            if src_node is not first_map_entry:
                # This is a connection from a node that is also replicated into the
                #  nested SDFG. We will handle it later during the output nodes, thus
                #  there is nothing to do.
                assert src_node in nodes_to_replicate
                continue

            if iedge.data.is_empty():
                # Empty Memlets only bind input-less nodes (e.g. `out = False`) into the
                #  Map scope; inside the nested SDFG this is not needed.
                assert src_node is first_map_entry
                continue

            # If we are here then we have a connection from the MapEntry node. Thus
            #  we have to read from outside data.
            outside_input_node: dace_nodes.AccessNode = state.memlet_path(iedge)[0].src
            assert isinstance(outside_input_node, dace_nodes.AccessNode)

            # If we have not seen this node yet we have to map it into the nested SDFG.
            if outside_input_node not in replicated_node_map:
                if outside_input_node.data not in nsdfg.arrays:
                    # We have not yet mapped this data into the nested SDFG. For that
                    #  we use the same descriptor as on the outside, but we have to
                    #  mark it as non-transient.
                    nested_input_desc = outside_input_node.desc(sdfg).clone()
                    nested_input_desc.transient = False

                    if isinstance(nested_input_desc, dace_data.View):
                        raise NotImplementedError("Mapping of views is not supported.")

                    nsdfg.add_datadesc(outside_input_node.data, nested_input_desc)
                    replicated_node_map[outside_input_node] = nstate.add_access(
                        outside_input_node.data
                    )
                    input_node_map[outside_input_node.data] = outside_input_node

                else:
                    # We have not found this AccessNode yet but the data it refers
                    #  to has been found. In that case we reuse the AccessNode on
                    #  the inside we have already created.
                    # NOTE: That this will slightly change the dataflow as before,
                    #   on the outside the data was accessed through two different
                    #   AccessNodes and now only one is used, also only one of them
                    #   is mapped into the nested SDFG.
                    replicated_node_map[outside_input_node] = replicated_node_map[
                        input_node_map[outside_input_node.data]
                    ]

            # We will use the "last level Memlet" to read from it.
            nstate.add_edge(
                replicated_node_map[outside_input_node],
                None,
                replicated_node_map[iedge.dst],
                iedge.dst_conn,
                dace.Memlet.from_memlet(iedge.data),
            )

    assert len(input_node_map) == len(set(input_node_map.values()))
    assert output_name is not None

    return nsdfg, input_node_map, output_name


def _get_unstructured_first_map_parameter_to_second_map_mapping1(
    state: dace.SDFGState,
    first_map: dace_nodes.Map,
    write_edge: dace_graph.MultiConnectorEdge[dace.Memlet],
    second_map: dace_nodes.Map,
    read_edge: dace_graph.MultiConnectorEdge[dace.Memlet],
    indices_edge: dace_graph.MultiConnectorEdge[dace.Memlet],
    deref_indices: tuple[str, ...],
) -> dict[str, dace_sym.SymbolicType]:
    """Expresses the values of the first Map's parameter name in terms of the second map."""
    assert first_map.get_param_num() == second_map.get_param_num()
    assert isinstance(write_edge.dst, dace_nodes.MapExit)
    assert write_edge.data.get_dst_subset(write_edge, state) is not None
    assert isinstance(read_edge.src, dace_nodes.MapEntry)
    assert read_edge.data.get_src_subset(read_edge, state) is not None

    parameter_mapping: dict[str, str] = {}

    first_map_params = set(first_map.params)
    second_map_params = set(second_map.params)

    indices_connector = indices_edge.dst_conn

    write_edge_subset = write_edge.data.subset
    read_edge_subset = read_edge.data.subset
    read_edge_dims = read_edge_subset.dims()
    assert read_edge_dims == write_edge_subset.dims()
    read_edge_dim = deref_indices_dim = 0

    # solve for one dim at a time
    # (could technically do a full system of equations, but we're assuming a simpler scenario here,
    # i.e., each equation determines one map parameter of the first map depending on a single map parameter
    # of the second map)
    while read_edge_dim < read_edge_dims:

        rs, re, rt = read_edge_subset[read_edge_dim]
        ws, we, wt = write_edge_subset[read_edge_dim]

        # not sure if we really need this
        assert (rt == 1) == True and (wt == 1) == True

        # FIXME(benweb): should check scalar write
        assert (ws == we) == True

        write_index = ws

        if (rs == re) == True:
            # we assume we select this dimension, hence it won't appear in `deref_index`
            # FIXME(benweb): implement
            assert False
        else:
            # `deref_index` has to be taken into account for this dimension
            # FIXME(benweb): we assume the whole range of the data is covered, check that!
            read_index = dace_sym.pystr_to_symbolic(deref_indices[deref_indices_dim])

            deref_indices_dim += 1

        # FIXME(benweb): substitue `indices_connector` if necessary

        read_edge_dims += 1

    # breakpoint()

    # # If we read the data then we use the parameters of the second Map. However, we
    # #  must now figuring out to which value of the first map this corresponds to.
    # for dim in range(first_map.get_param_num()):
    #     first_map_param = first_map_param_mapping[dim]
    #     first_map_access = first_map_accesses[dim]
    #     second_map_access = second_map_accesses[dim]
    #
    #     first_map_param_uniq = dace_sym.pystr_to_symbolic(
    #         f"__unique_param_{dim}_{first_map_param!s}_{id(second_map_access)}"
    #     )
    #     first_map_access_uniq = first_map_access.subs({first_map_param: first_map_param_uniq})
    #
    #     res = sympy.solve(sympy.Eq(first_map_access_uniq, second_map_access), first_map_param_uniq)
    #     if len(res) != 1:
    #         raise ValueError(
    #             f"Could not solve access in dimension {dim}: '{first_map_access} == {second_map_access}'"
    #         )
    #     parameter_mapping[first_map_param] = res[0]

    return parameter_mapping


def _get_unstructured_first_map_parameter_to_second_map_mapping2(
    state: dace.SDFGState,
    first_map: dace_nodes.Map,
    write_edge: dace_graph.MultiConnectorEdge[dace.Memlet],
    second_map: dace_nodes.Map,
    read_edge: dace_graph.MultiConnectorEdge[dace.Memlet],
    indices_edge: dace_graph.MultiConnectorEdge[dace.Memlet],
    deref_indices: tuple[str, ...],
) -> dict[str, dace_sym.SymbolicType]:
    """Expresses the values of the first Map's parameter name in terms of the second map."""
    assert first_map.get_param_num() == second_map.get_param_num()
    assert isinstance(write_edge.dst, dace_nodes.MapExit)
    assert write_edge.data.get_dst_subset(write_edge, state) is not None
    assert isinstance(read_edge.src, dace_nodes.MapEntry)
    assert read_edge.data.get_src_subset(read_edge, state) is not None

    parameter_mapping: dict[str, str] = {}

    # we assume the `write_edge` one only writes a scalar
    first_map_accesses = write_edge.data.get_dst_subset(write_edge, state).min_element()
    second_map_accesses = read_edge.data.get_src_subset(read_edge, state)

    # We assume that the different dimensions are independent, i.e. each parameter is
    #  used to access exactly one dimension, this rules out accesses such as
    #  `a[i + j, i - j]`. This is okay for GT4Py. However, we have now to find out
    #  which parameter acts in which dimensions.
    first_map_param_mapping = _find_dimensions_access(first_map.params, first_map_accesses)

    # FIXME(benweb): we are completely ignoring the symbols of a possible _neighbor map_!

    indices_connector = indices_edge.dst_conn
    deref_dim = 0

    # If we read the data then we use the parameters of the second Map. However, we
    #  must now figuring out to which value of the first map this corresponds to.
    for dim in range(first_map.get_param_num()):
        first_map_param = first_map_param_mapping[dim]
        first_map_access = first_map_accesses[dim]
        second_map_access_range = second_map_accesses[dim]

        rs, re, rt = second_map_access_range
        assert (rt == 1) == True
        if (rs == re) == True:
            # we assume we select this dimension, hence it won't appear in `deref_index`
            # FIXME(benweb): do we need to take into account the ranges of the params of the maps?
            # FIXME(benweb): or we check that they're equal?
            second_map_access = rs
        else:
            # `deref_index` has to be taken into account for this dimension
            # FIXME(benweb): we assume the whole range of the data is covered, check that!
            second_map_access = dace_sym.pystr_to_symbolic(deref_indices[deref_dim])
            deref_dim += 1

        first_map_param_uniq = dace_sym.pystr_to_symbolic(
            f"__unique_param_{dim}_{first_map_param!s}_{id(second_map_access)}"
        )
        first_map_access_uniq = first_map_access.subs({first_map_param: first_map_param_uniq})

        res = sympy.solve(sympy.Eq(first_map_access_uniq, second_map_access), first_map_param_uniq)
        if len(res) != 1:
            raise ValueError(
                f"Could not solve access in dimension {dim}: '{first_map_access} == {second_map_access_range}'"
            )

        # substitue `indices_connector` if necessary
        res = str(res[0]).replace(indices_connector, str(indices_edge.data))
        parameter_mapping[first_map_param] = res

    assert deref_dim == len(deref_indices)

    return parameter_mapping


def _get_first_map_parameter_to_second_map_mapping(
    state: dace.SDFGState,
    first_map: dace_nodes.Map,
    write_edge: dace_graph.MultiConnectorEdge[dace.Memlet],
    second_map: dace_nodes.Map,
    read_edge: dace_graph.MultiConnectorEdge[dace.Memlet],
) -> dict[str, dace_sym.SymbolicType]:
    """Expresses the values of the first Map's parameter name in terms of the second map."""
    assert first_map.get_param_num() == second_map.get_param_num()
    assert isinstance(write_edge.dst, dace_nodes.MapExit)
    assert write_edge.data.get_dst_subset(write_edge, state) is not None
    assert isinstance(read_edge.src, dace_nodes.MapEntry)
    assert read_edge.data.get_src_subset(read_edge, state) is not None

    parameter_mapping: dict[str, str] = {}

    # Currently we only consider the lower bound and nothing else, which is probably
    #  okay for the GT4Py setting.
    #  NOTE: This assumes that all the magic happens in the lower bound.
    first_map_accesses = write_edge.data.get_dst_subset(write_edge, state).min_element()
    second_map_accesses = read_edge.data.get_src_subset(read_edge, state).min_element()

    # We assume that the different dimensions are independent, i.e. each parameter is
    #  used to access exactly one dimension, this rules out accesses such as
    #  `a[i + j, i - j]`. This is okay for GT4Py. However, we have now to find out
    #  which parameter acts in which dimensions.
    first_map_param_mapping = _find_dimensions_access(first_map.params, first_map_accesses)

    # If we read the data then we use the parameters of the second Map. However, we
    #  must now figuring out to which value of the first map this corresponds to.
    for dim in range(first_map.get_param_num()):
        first_map_param = first_map_param_mapping[dim]
        first_map_access = first_map_accesses[dim]
        second_map_access = second_map_accesses[dim]

        first_map_param_uniq = dace_sym.pystr_to_symbolic(
            f"__unique_param_{dim}_{first_map_param!s}_{id(second_map_access)}"
        )
        first_map_access_uniq = first_map_access.subs({first_map_param: first_map_param_uniq})

        res = sympy.solve(sympy.Eq(first_map_access_uniq, second_map_access), first_map_param_uniq)
        if len(res) != 1:
            raise ValueError(
                f"Could not solve access in dimension {dim}: '{first_map_access} == {second_map_access}'"
            )
        parameter_mapping[first_map_param] = res[0]

    return parameter_mapping


def _find_dimensions_access(
    params: Sequence[str], accesses: Iterable[dace_sym.SymbolicType]
) -> dict[int, str]:
    """Determine in which dimension a parameter is used inside `accesses`."""
    result_mapping: dict[int, str] = {}
    aparams: set[str] = set(params)

    for i, access in enumerate(accesses):
        free_symbs = {str(fs) for fs in access.free_symbols}

        if len(free_symbs) == 0:
            # This is the case for an access `a[_i, 1]`, so there is no dimension
            #  to associate it with.
            continue

        for aparam in aparams:
            if aparam in free_symbs:
                break
        else:
            raise ValueError(
                f"Could not associate access '{access}' to any of the parameters '{aparams}'"
            )
        result_mapping[i] = aparam
        aparams.discard(aparam)

    if len(aparams) != 0:
        raise ValueError(f"Could not associate parameters: {aparams}")

    return result_mapping


def _compute_offset(
    edge_to_replace: dace_graph.MultiConnectorEdge[dace.Memlet],
    second_map_params: Sequence[str],
) -> list[dace_sym.SymbolicType]:
    """The offset needed to adjust the reading subsets in the second Map."""
    offset: list[dace_sym.SymbolicType] = []
    avail_second_map_params = set(second_map_params)
    for start, _, _ in edge_to_replace.data.src_subset:
        if gtx_dace_utils.is_compile_time_size(start):
            offset.append(dace_sym.pystr_to_symbolic("0"))
        else:
            start_symbols = {str(sym) for sym in start.free_symbols}
            used_param_symbols = start_symbols.intersection(avail_second_map_params)
            assert len(used_param_symbols) == 1

            # We do not have to use `used_param_symbols[0]` as one might suspect.
            #  Because of the additional offset has been taken care of by
            #  `_get_first_map_parameter_to_second_map_mapping()`.
            offset.append(start)
            avail_second_map_params.discard(next(iter(used_param_symbols)))

    return offset


def _get_extended_range_and_condition(
        map1: dace_nodes.Map, map2: dace_nodes.Map
) -> Optional[tuple[dace_sbs.Range, str, str]]:
    if map1.params != map2.params:
        return None

    differing_dims = [i for i, (r1, r2) in enumerate(zip(map1.range, map2.range)) if r1 != r2]
    # TODO(amherz): Maybe it's okay if both dimensions differ if we have a good heuristic
    #   to select the two maps? Something like same inputs?
    if len(differing_dims) != 1:
        return None
    dim = differing_dims[0]
    param = map1.params[dim]
    (start1, end1, step1), (start2, end2, step2) = map1.range[dim], map2.range[dim]
    # FIXME(amherz): Here probably it's okay to have step sizes > 1 given that they are the same
    if step1 != 1 or step2 != 1:
        return None

    # NOTE: end is inclusive in DaCe.
    # FIXME(amherz): maaaaaaaaaybe it's okay if the maps differ by more than one?
    #     We would need multiple (2?) if's and conditions then tho.
    #     Maybe we could even have overlapping ranges
    if (start1 - end2 == 1) == True:  # noqa: E712 [true-false-comparison]
        extended, condition = (start2, end1, 1), f"{param} >= {dace_sym.symstr(start1)}"
    elif (start2 - end1 == 1) == True:  # noqa: E712 [true-false-comparison]
        extended, condition = (start1, end2, 1), f"{param} <= {dace_sym.symstr(end1)}"
    else:
        return None

    if start1 == end1: 
        condition = f"{param} == {dace_sym.symstr(start1)}"

    new_range = list(map1.range)
    new_range[dim] = extended
    return dace_sbs.Range(new_range), param, condition

def _merge_write_subsets(
    subset1: dace_sbs.Range, subset2: dace_sbs.Range, param: str
) -> Optional[dace_sbs.Range]:
    """Merges the per-iteration writes of two Maps that split the same work along `param`.

    Where the subsets differ, the one that contains `param` is taken, e.g. `[i, 79]` and
    `[i, K]` give `[i, K]`.
    """
    merged = []
    for rng1, rng2 in zip(subset1, subset2, strict=True):
        if rng1 == rng2:
            merged.append(rng1)
            continue
        uses_param = [param in dace_sbs.Range([rng]).free_symbols for rng in (rng1, rng2)]
        if uses_param == [True, False]:
            merged.append(rng1)
        elif uses_param == [False, True]:
            merged.append(rng2)
        else:
            return None
    return dace_sbs.Range(merged)


def horizontal_map_extending_range_fusion(
    sdfg: dace.SDFG,
    state: dace.SDFGState,
    map1: dace_nodes.MapEntry,
    map2: dace_nodes.MapEntry,
) -> Optional[dace_nodes.MapEntry]:
    # First we need to collect the updated range and the condition for the if-statement
    range_and_condition = _get_extended_range_and_condition(map1.map, map2.map)
    if range_and_condition is None:
        return None
    extended_range, param, condition = range_and_condition

    # Per-iteration writes of a map
    def _writes(map_entry: dace_nodes.MapEntry) -> dict[str, dace_sbs.Range]:
        return {
            iedge.data.data: copy.deepcopy(iedge.data.subset)
            for iedge in state.in_edges(state.exit_node(map_entry))
            if not iedge.data.is_empty()
        }

    # FIXME(amherz): nest_state_subgraph behaves a bit weirdly, not sure if it's a bug, but 
    #   it skips connecting edges with the same name (`if name in reconnected_out: continue`) 
    #   and since there are two edges to the same memlet (since both branches write to the same 
    #   memlet before being fused) one is skipped. Maybe they should somehow be merged?
    # FIXME(amherz): Additionally, fusing the two maps is not working super well since we're changing
    #   one range to "trick" the transofrmation into working
    # So we need to manually reshape some edges :D We save these values (`merged_writes`) for later, see 
    # `propagate_memlets_map_scope` below
    writes1, writes2 = _writes(map1), _writes(map2)
    merged_writes: dict[str, dace_sbs.Range] = {}
    for data in writes1.keys() & writes2.keys():
        merged = _merge_write_subsets(writes1[data], writes2[data], param)
        if merged is None:
            return None
        merged_writes[data] = merged

    # We change the range of the two maps, so that we can leverage the normal fusion 
    #   mechanism to fuse them withotu having to copy their bodies into a new map
    # Because of this, however, we need to keep track of a few things to undo 
    #   our changes if anythign goes wrong
    # NOTE(amherz): DO NOT VALIDATE THE SDFG IN BETWEEN THE FOLLOWING STEPS.
    old_range1, old_range2 = copy.deepcopy(map1.map.range), copy.deepcopy(map2.map.range)
    gtx_transformations.map_fusion_utils.update_map_range(map1.map, extended_range)
    gtx_transformations.map_fusion_utils.update_map_range(map2.map, extended_range)

    fusion = gtx_transformations.MapFusionHorizontal(only_toplevel_maps=True)
    fusion.setup_match(
        sdfg=sdfg,
        cfg_id=state.parent_graph.cfg_id,
        state_id=state.block_id,
        subgraph={
            gtx_transformations.MapFusionHorizontal.first_parallel_map_entry: map1,
            gtx_transformations.MapFusionHorizontal.second_parallel_map_entry: map2,
        },
        expr_index=0,
        override=True,
    )

    # FIXME(amherz): I don't really see an alternatvie to this
    #   I guess maybe we could modify can_be_applied ot ignore the ranges if given a flag,
    #   so that we could modify the ranges AFTER checking this but before merging.
    if not fusion.can_be_applied(state, 0, sdfg):
        gtx_transformations.map_fusion_utils.update_map_range(map1.map, old_range1)
        gtx_transformations.map_fusion_utils.update_map_range(map2.map, old_range2)
        return None

    # We need to remember what's in the body of the first map before fusing
    body1 = OrderedSet(
        state.scope_subgraph(map1, include_entry=False, include_exit=False).nodes()
    )
    name = f"_extending_range_fused_{map1.map.label}_{map2.map.label}"
    fusion.apply(state, sdfg)

    nsdfg_node = dace_helpers.nest_state_subgraph(
        sdfg,
        state,
        state.scope_subgraph(map1, include_entry=False, include_exit=False),
        name=name,
    )

    nsdfg = nsdfg_node.sdfg
    fused_state = nsdfg.start_block

    body1_with_outputs = OrderedSet(body1)
    for node in body1:
        body1_with_outputs.update(oedge.dst for oedge in fused_state.out_edges(node))
    then_state = dace_helpers.state_fission(
        dace_graph.SubgraphView(fused_state, body1_with_outputs), label="then_state"
    )
    else_state = fused_state

    # We can now remove the nodes and move then into the if block!
    nsdfg.remove_node(then_state)
    nsdfg.remove_node(else_state)
    if_block = dace.sdfg.state.ConditionalBlock("if")
    nsdfg.add_node(if_block, is_start_block=True, ensure_unique_name=True)
    for label, branch_condition, branch_state in [
        ("then_body", condition, then_state),
        ("else_body", None, else_state),
    ]:
        region = dace.sdfg.state.ControlFlowRegion(label, sdfg=nsdfg)
        region.add_node(branch_state, is_start_block=True)
        if_block.add_branch(branch_condition, region)

    # We need to make sure that we add the symbols for `param` and `condition`
    # to dace symbol table
    for symbol in {param} | dace.properties.CodeBlock(condition).get_free_symbols():
        nsdfg_node.symbol_mapping.setdefault(symbol, dace_sym.pystr_to_symbolic(symbol))

    # NOTE(amherz): (Maybe this should be a FIXME) This is a bit intricate (maybe a signal that this is the wrong
    #   approach?): if we try try to inline the nested SDFG, the flow will looke like:
    #       `nested SDFG -> MapExit`.
    #   This causes problems, because the inliner "rewires" the connection that writes into
    #   the MapExit to a one-element buffer (`__inline_fuser_replacing_*`, shape `(1,)`).
    #   That works for a Tasklet, but will fail for a nested SDFG, because it requires
    #   that the data descriptor behind a connector is equivalent to the container it is
    #   connected to.
    #   The solution is to make the nested SDFG write exactly one element per iteration,
    #   like a Tasklet would:
    #       `nested SDFG -> scalar -> MapExit`.
    for oedge in list(state.out_edges(nsdfg_node)):
        # NOTE(amherz): We only care about data that is written by both maps, ideally this is all the data. Maybe good heuristic?
        data = oedge.data.data
        if data not in merged_writes:
            continue
        conn = oedge.src_conn
        dtype = nsdfg.arrays[conn].dtype

        # We make the connector single-element.
        nsdfg.remove_data(conn, validate=False)
        nsdfg.add_scalar(conn, dtype=dtype, transient=False)
        # Then we set the subset accordingly
        for nstate in nsdfg.states():
            for nedge in nstate.edges():
                if nedge.data.data == conn:
                    nedge.data.subset = dace_sbs.Range.from_string("0")

        # We route the value through a scalar into the MapExit.
        tmp_name, _ = sdfg.add_array(
            f"{name}_{data}", shape=(1,), dtype=dtype, transient=True, find_new_name=True
        )
        tmp_node = state.add_access(tmp_name)
        state.add_edge(nsdfg_node, conn, tmp_node, None, dace.Memlet(f"{tmp_name}[0]"))
        state.add_edge(
            tmp_node,
            None,
            oedge.dst,
            oedge.dst_conn,
            dace.Memlet(
                data=data,
                subset=copy.deepcopy(merged_writes[data]),
                other_subset=dace_sbs.Range.from_string("0"),
            ),
        )
        state.remove_edge(oedge)

    # Cleanup :D
    sdfg.reset_cfg_list()
    # Need this to prune unused symbols, `nest_state_subgraph` copies all symbols 
    # in scope into the new SDFG
    pruner = dace_dataflow.PruneSymbols()
    pruner.setup_match(
        sdfg=sdfg,
        cfg_id=state.parent_graph.cfg_id,
        state_id=state.block_id,
        subgraph={dace_dataflow.PruneSymbols.nsdfg: nsdfg_node},
        expr_index=0,
        override=True,
    )
    if pruner.can_be_applied(state, 0, sdfg):
        pruner.apply(state, sdfg)

    # Propagate, this gives the inputs (an doutputs?) of the nested SDFG tight subsets
    dace_propagation.propagate_memlets_map_scope(sdfg, state, map1)

    return map1


def copy_nodes_into_nested_sdfg_state(
    sdfg: dace.SDFG,
    state: dace.SDFGState,
    nsdfg: dace.SDFG,
    nstate: dace.SDFGState,
    nodes_to_replicate: OrderedSet[dace_nodes.Node],
):

    # Replicate the nodes into the nested SDFG.
    replicated_node_map: dict[dace_nodes.Node, dace_nodes.Node] = {}

    for node_to_replicate in nodes_to_replicate:
        if (
            isinstance(node_to_replicate, dace_nodes.AccessNode)
            and node_to_replicate.data not in nsdfg.arrays
        ):
            dname = node_to_replicate.data
            ddesc = sdfg.arrays[dname]
            nsdfg.add_datadesc(dname, ddesc.clone())
        replicated_node = copy.deepcopy(node_to_replicate)
        replicated_node_map[node_to_replicate] = replicated_node
        nstate.add_node(replicated_node)

    # Replicate the connections.
    for node_to_replicate in nodes_to_replicate:
        replicated_node = replicated_node_map[node_to_replicate]

        for oedge in state.out_edges(node_to_replicate):
            dst_node = oedge.dst

            if dst_node not in nodes_to_replicate:
                # FIXME(benweb): check that
                # must be one of the map entries or exits
                continue

            nstate.add_edge(
                replicated_node_map[oedge.src],
                oedge.src_conn,
                replicated_node_map[oedge.dst],
                oedge.dst_conn,
                dace.Memlet.from_memlet(oedge.data),
            )
