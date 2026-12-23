# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import dace
import pytest
import numpy as np
import copy

from dace.sdfg import nodes as dace_nodes, graph as dace_graph
from dace import data as dace_data, subsets as dace_sbs
from dace.transformation import dataflow as dace_dftrafo, interstate as dace_interstate, pass_pipeline as dace_ppl
from dace.transformation.passes import analysis as dace_analysis

from gt4py.next import common as gtx_common, utils as gtx_utils

from gt4py.next.program_processors.runners.dace import (
    transformations as gtx_transformations,
)

from . import util


def _create_simple_fusable_sdfg() -> tuple[
    dace.SDFG,
    dace.SDFGState,
    dace_nodes.MapEntry,
    dace_nodes.AccessNode,
    dace_nodes.AccessNode,
    dace_nodes.AccessNode,
    dace_graph.MultiConnectorEdge[dace.Memlet],
]:
    sdfg = dace.SDFG(util.unique_name(f"simple_fusable_sdfg"))
    state = sdfg.add_state(is_start_block=True)

    for name in "abc":
        sdfg.add_array(
            name,
            shape=(10, 10),
            dtype=dace.float64,
            transient=False,
        )
    sdfg.arrays["b"].transient = True

    a, b, c = (state.add_access(name) for name in "abc")

    state.add_mapped_tasklet(
        "map1",
        map_ranges={
            "i1": "0:10",
            "j1": "0:10",
        },
        inputs={"__in": dace.Memlet("a[i1, j1]")},
        code="__out = __in + 1.0",
        outputs={"__out": dace.Memlet("b[i1, j1]")},
        input_nodes={a},
        output_nodes={b},
        external_edges=True,
    )
    _, me2, _ = state.add_mapped_tasklet(
        "map2",
        map_ranges={
            "i2": "0:10",
            "j2": "0:10",
        },
        inputs={"__in": dace.Memlet("b[i2, j2]")},
        code="__out = __in + 1.1",
        outputs={"__out": dace.Memlet("c[i2, j2]")},
        input_nodes={b},
        output_nodes={c},
        external_edges=True,
    )
    sdfg.validate()

    return sdfg, state, me2, a, b, c, next(iter(state.out_edges(me2)))


def test_inline_fuse_simple_case():
    sdfg, state, second_map_entry, a, b, c, edge_to_replace = _create_simple_fusable_sdfg()
    assert util.count_nodes(sdfg, dace_nodes.NestedSDFG) == 0

    nsdfg, output_node = gtx_transformations.inline_dataflow_into_map(
        sdfg=sdfg,
        state=state,
        edge=edge_to_replace,
    )
    sdfg.validate()

    assert all(oedge.dst is nsdfg for oedge in state.out_edges(second_map_entry))
    assert state.out_degree(b) == 0
    assert str(nsdfg.symbol_mapping["i1"]) == "i2"
    assert str(nsdfg.symbol_mapping["j1"]) == "j2"
    assert util.count_nodes(sdfg, dace_nodes.NestedSDFG) == 1

    nested_ac = util.count_nodes(nsdfg.sdfg, dace_nodes.AccessNode, True)
    assert len(nested_ac) == 2
    assert {a.data, output_node.data} == {ac.data for ac in nested_ac}

    nested_tlet = util.count_nodes(nsdfg.sdfg, dace_nodes.Tasklet, True)
    assert len(nested_tlet) == 1
    assert nested_tlet[0].code.as_string == "__out = (__in + 1.0)"

    ref, res = util.make_sdfg_args(sdfg)
    ref["c"] = ref["a"] + 2.1

    util.compile_and_run_sdfg(sdfg, **res)
    assert util.compare_sdfg_res(ref, res)


def _make_laplap_sdfg(
    zero_based_index: bool,
) -> tuple[
    dace.SDFG,
    dace.SDFGState,
    dace_nodes.AccessNode,
    dace_nodes.MapEntry,
    dace_graph.MultiConnectorEdge[dace.Memlet],
    dace_graph.MultiConnectorEdge[dace.Memlet],
    dace_nodes.Tasklet,
]:
    sdfg = dace.SDFG(util.unique_name(f"laplap1"))
    state = sdfg.add_state(is_start_block=True)

    sdfg.add_array(
        "a",
        shape=(10,),
        dtype=dace.float64,
        transient=False,
    )
    sdfg.add_array(
        "lap",
        shape=(8,),
        dtype=dace.float64,
        transient=True,
    )
    sdfg.add_array(
        "laplap",
        shape=(6,),
        dtype=dace.float64,
        transient=False,
    )
    lap = state.add_access("lap")

    state.add_mapped_tasklet(
        "lap",
        map_ranges={"__i": "0:8" if zero_based_index else "1:9"},
        inputs={
            "__in1": dace.Memlet(f"a[{'__i' if zero_based_index else '__i - 1'}]"),
            "__in2": dace.Memlet(f"a[{'__i + 2' if zero_based_index else '__i + 1'}]"),
        },
        code="__out = __in2 - __in1",
        outputs={"__out": dace.Memlet(f"lap[{'__i' if zero_based_index else '__i - 1'}]")},
        output_nodes={lap},
        external_edges=True,
    )
    laplap_tlet, laplap_me, _ = state.add_mapped_tasklet(
        "laplap",
        map_ranges={"__i": "0:6" if zero_based_index else "2:8"},
        inputs={
            "__in1": dace.Memlet(f"lap[{'__i' if zero_based_index else '__i - 1 - 1'}]"),
            "__in2": dace.Memlet(f"lap[{'__i + 2' if zero_based_index else '__i + 1 - 1'}]"),
        },
        code="__out = __in2 - __in1",
        outputs={"__out": dace.Memlet(f"laplap[{'__i' if zero_based_index else '__i - 2'}]")},
        input_nodes={lap},
        external_edges=True,
    )
    sdfg.validate()

    edge_m1 = next(iter(oedge for oedge in state.out_edges(laplap_me) if oedge.dst_conn == "__in1"))
    edge_p1 = next(iter(oedge for oedge in state.out_edges(laplap_me) if oedge.dst_conn == "__in2"))
    return sdfg, state, lap, laplap_me, edge_m1, edge_p1, laplap_tlet


@pytest.mark.parametrize("zero_based_index", [True, False])
def test_laplap(zero_based_index: bool):
    sdfg, state, lap, laplap_me, edge_m1, edge_p1, laplap_tlet = _make_laplap_sdfg(zero_based_index)

    ref, res = util.make_sdfg_args(sdfg)
    util.compile_and_run_sdfg(sdfg, **ref)

    sdfg.save("../icon4py/sdfgs/laplap_inlining_test_sdfg_before.sdfgz")

    breakpoint()
    nsdfg_m1, output_node_m1 = gtx_transformations.inline_dataflow_into_map(
        sdfg=sdfg,
        state=state,
        edge=edge_m1,
    )
    sdfg.validate()
    nsdfg_p1, output_node_p1 = gtx_transformations.inline_dataflow_into_map(
        sdfg=sdfg,
        state=state,
        edge=edge_p1,
    )

    sdfg.save("../icon4py/sdfgs/laplap_inlining_test_sdfg_after.sdfgz")

    assert state.out_degree(lap) == 0
    assert state.in_degree(laplap_tlet) == 2

    assert state.out_degree(output_node_m1) == 1
    assert next(iter(state.in_edges_by_connector(laplap_tlet, "__in1"))).src is output_node_m1
    assert str(nsdfg_m1.symbol_mapping["__i"]).replace(" ", "") == (
        "__i" if zero_based_index else "__i-1"
    )

    assert state.out_degree(output_node_p1) == 1
    assert next(iter(state.in_edges_by_connector(laplap_tlet, "__in2"))).src is output_node_p1
    assert str(nsdfg_p1.symbol_mapping["__i"]).replace(" ", "") == (
        "__i+2" if zero_based_index else "__i+1"
    )

    util.compile_and_run_sdfg(sdfg, **res)
    assert util.compare_sdfg_res(ref=ref, res=res)


def _make_multiple_value_read_sdfg(
    transmit_all: bool,
) -> tuple[
    dace.SDFG,
    dace.SDFGState,
    dace_nodes.AccessNode,
    dace_nodes.AccessNode,
    dace_nodes.MapEntry,
    dace_graph.MultiConnectorEdge[dace.Memlet],
]:
    sdfg = dace.SDFG(util.unique_name(f"multiple_value_generator"))
    state = sdfg.add_state(is_start_block=True)

    sdfg.add_array(
        "a",
        shape=(10,),
        dtype=dace.float64,
        transient=False,
    )
    sdfg.add_array(
        "b",
        shape=(10, 3),
        dtype=dace.float64,
        transient=True,
    )
    sdfg.add_array(
        "c",
        shape=(10,),
        dtype=dace.float64,
        transient=False,
    )
    sdfg.add_array(
        "z",
        shape=(3,),
        dtype=dace.float64,
        transient=True,
    )

    z_writeback_lower_bound = 0 if transmit_all else 1

    a, b, z = (state.add_access(name) for name in "abz")
    me1, mx1 = state.add_map("first_map", ndrange={"__i": "0:10"})
    me1_inner, mx1_inner = state.add_map(
        "first_map_inner",
        ndrange={"__k": f"{z_writeback_lower_bound}:3"},
        schedule=dace.dtypes.ScheduleType.Sequential,
    )
    tlet1_inner = state.add_tasklet(
        "inner_tasklet1",
        inputs={"__in"},
        outputs={"__out"},
        code="__out = __in + __k * 1.5",
    )

    state.add_edge(a, None, me1, "IN_a", dace.Memlet("a[0:10]"))
    state.add_edge(me1, "OUT_a", me1_inner, "IN_a", dace.Memlet("a[__i]"))
    state.add_edge(me1_inner, "OUT_a", tlet1_inner, "__in", dace.Memlet("a[__i]"))
    state.add_edge(tlet1_inner, "__out", mx1_inner, "IN_z", dace.Memlet("z[__k]"))
    state.add_edge(mx1_inner, "OUT_z", z, None, dace.Memlet(f"z[{z_writeback_lower_bound}:3]"))
    state.add_edge(
        z,
        None,
        mx1,
        "IN_b",
        dace.Memlet(f"b[__i, {z_writeback_lower_bound}:3] -> [{z_writeback_lower_bound}:3]"),
    )
    state.add_edge(mx1, "OUT_b", b, None, dace.Memlet(f"b[0:10, {z_writeback_lower_bound}:3]"))
    me1.add_scope_connectors("a")
    me1_inner.add_scope_connectors("a")
    mx1_inner.add_scope_connectors("z")
    mx1.add_scope_connectors("b")

    _, me2, _ = state.add_mapped_tasklet(
        "map2",
        map_ranges={"__i": "0:10"},
        inputs={"__in": dace.Memlet("b[__i, 1]")},
        code="__out = __in + 0.7",
        outputs={"__out": dace.Memlet("c[__i]")},
        input_nodes={b},
        external_edges=True,
    )
    edge_to_replace = next(iter(state.out_edges(me2)))

    sdfg.validate()

    return sdfg, state, z, b, me2, edge_to_replace


def test_multiple_value_exchange():
    sdfg, state, z, b, second_map_entry, edge_to_replace = _make_multiple_value_read_sdfg(
        transmit_all=True
    )

    ref, res = util.make_sdfg_args(sdfg)
    util.compile_and_run_sdfg(sdfg, **ref)

    nsdfg_node, output_node = gtx_transformations.inline_dataflow_into_map(
        sdfg=sdfg,
        state=state,
        edge=edge_to_replace,
    )

    sdfg.validate()

    assert state.out_degree(b) == 0
    assert sdfg.arrays[output_node.data].shape == (1, 3)
    assert sdfg.arrays[output_node.data].transient

    nsdfg = nsdfg_node.sdfg
    nstate = nsdfg.start_block
    inner_z = next(iter(dnode for dnode in nstate.data_nodes() if dnode.data == "z"))
    inner_output_name = next(iter(nsdfg_node.out_connectors))
    inner_output_node = next(
        iter(dnode for dnode in nstate.data_nodes() if dnode.data == inner_output_name)
    )
    inner_output_edge = next(iter(nstate.in_edges(inner_output_node)))

    assert nstate.out_degree(inner_output_node) == 0
    assert nstate.in_degree(inner_output_node) == 1
    assert not inner_output_node.desc(nsdfg).transient
    assert inner_output_node.desc(nsdfg).shape == (1, 3)
    assert inner_output_edge.data.dst_subset == dace_sbs.Range.from_string("0, 0:3")

    outer_output_edge = next(iter(state.in_edges(output_node)))
    outer_read_edge = next(iter(state.out_edges(output_node)))

    assert state.in_degree(output_node) == 1
    assert state.in_degree(output_node) == 1
    assert outer_output_edge.data.dst_subset == dace_sbs.Range.from_string("0, 0:3")
    assert outer_read_edge.data.src_subset == dace_sbs.Range.from_string("0, 1")

    util.compile_and_run_sdfg(sdfg, **res)
    assert util.compare_sdfg_res(ref=ref, res=res)


def test_multiple_value_exchange_partial():
    """
    This test is similar to `test_multiple_value_exchange()` with the difference that
    only `z[1:3]` contains meaningful value. The transformation can not apply because
    of that. Note that it could apply, but we do not handle that case in the transformation.
    """
    sdfg, state, z, b, second_map_entry, edge_to_replace = _make_multiple_value_read_sdfg(
        transmit_all=False
    )

    case_not_supported_and_thus_none = gtx_transformations.inline_dataflow_into_map(
        sdfg=sdfg,
        state=state,
        edge=edge_to_replace,
    )
    assert case_not_supported_and_thus_none is None


def _make_sdfg_with_dref_tasklet(
    horizontal_size: int = 100,
    vertical_size: int = 30,
    first_map_offset: int = 5,
):
    sdfg = dace.SDFG(util.unique_name(f"sdfg_with_dref_target"))
    state = sdfg.add_state(is_start_block=True)


    for name in "abc":
        sdfg.add_array(
            name,
            shape=(horizontal_size, vertical_size),
            dtype=dace.float64,
            transient=name == "b",
        )
    sdfg.add_array(
        "idx",
        shape=(horizontal_size, 2),
        dtype=dace.int32,
        transient=False,
    )

    b = state.add_access("b")
    idx = state.add_access("idx")
    state.add_mapped_tasklet(
        "producer",
        map_ranges={"__i": f"{first_map_offset}:{first_map_offset + horizontal_size}", "__k": f"0:{vertical_size}"},
        inputs={"__in": dace.Memlet(f"a[__i - {first_map_offset}, __k]")},
        outputs={"__out": dace.Memlet(f"b[__i - {first_map_offset}, __k]")},
        code="__out = math.sin(__in) + 1.0",
        output_nodes={b},
        external_edges=True,
    )
    consumer_map_entry, consumer_map_exit = state.add_map(
        "consumer_map",
        ndrange={"__i": f"0:{horizontal_size}", "__k": f"0:{vertical_size}"},
    )

    consumer_deref_0 = state.add_tasklet(
        "tlet_0_deref",
        inputs={
            "__tlet_field": None,
            "__tlet_index": dace.int32,
        },
        outputs={
            "__tlet_val": dace.float64,
        },
        code="__tlet_val = __tlet_field[(__tlet_index - 7), __k]",
    )
    consumer_deref_1 = state.add_tasklet(
        "tlet_1_deref",
        inputs={
            "__tlet_field": None,
            "__tlet_index": dace.int32,
        },
        outputs={
            "__tlet_val": dace.float64,
        },
        code="__tlet_val = __tlet_field[(__tlet_index - 7), __k]",
    )
    consumer_computation = state.add_tasklet(
        "tlet_2_multiplies",
        inputs={
            "__tlet_arg0": None,
            "__tlet_arg1": None
        },
        outputs={
            "__tlet_result": None
        },
        code="__tlet_result = (__tlet_arg0 * __tlet_arg1)",
    )

    consumer_map_entry.add_scope_connectors("b")
    state.add_edge(b, None, consumer_map_entry, "IN_b", dace.Memlet(f"b[0:{horizontal_size}, 0:{vertical_size}]"))
    edges_to_replace = []
    # FIXME(benweb): change memlet subset to "b[0:100, __k]" to test reshaping
    edges_to_replace.append(
        state.add_edge(consumer_map_entry, "OUT_b", consumer_deref_0, "__tlet_field", dace.Memlet(f"b[0:{horizontal_size}, 0:{vertical_size}]"))
    )
    edges_to_replace.append(
        state.add_edge(consumer_map_entry, "OUT_b", consumer_deref_1, "__tlet_field", dace.Memlet(f"b[0:{horizontal_size}, 0:{vertical_size}]"))
    )

    consumer_map_entry.add_scope_connectors("idx")
    state.add_edge(idx, None, consumer_map_entry, "IN_idx", dace.Memlet(f"idx[0:{horizontal_size}, 0:2]"))
    state.add_edge(consumer_map_entry, "OUT_idx", consumer_deref_0, "__tlet_index", dace.Memlet("idx[__i, 0]"))
    state.add_edge(consumer_map_entry, "OUT_idx", consumer_deref_1, "__tlet_index", dace.Memlet("idx[__i, 1]"))

    sdfg.add_array(
        f"tmp_deref_0",
        shape=(1,),
        dtype=dace.float64,
        transient=True,
        storage=dace.dtypes.StorageType.Register,
    )
    tmp_deref_0 = state.add_access(f"tmp_deref_0")
    sdfg.add_array(
        f"tmp_deref_1",
        shape=(1,),
        dtype=dace.float64,
        transient=True,
        storage=dace.dtypes.StorageType.Register,
    )
    tmp_deref_1 = state.add_access(f"tmp_deref_1")
    state.add_edge(consumer_deref_0, "__tlet_val", tmp_deref_0, None, dace.Memlet("tmp_deref_0[0]"))
    state.add_edge(consumer_deref_1, "__tlet_val", tmp_deref_1, None, dace.Memlet("tmp_deref_1[0]"))
    state.add_edge(tmp_deref_0, None, consumer_computation, "__tlet_arg0", dace.Memlet("tmp_deref_0[0]"))
    state.add_edge(tmp_deref_1, None, consumer_computation, "__tlet_arg1", dace.Memlet("tmp_deref_1[0]"))

    consumer_map_exit.add_scope_connectors("c")
    state.add_edge(consumer_computation, "__tlet_result", consumer_map_exit, "IN_c", dace.Memlet("c[__i, __k]"))
    state.add_edge(consumer_map_exit, "OUT_c", state.add_access("c"), None, dace.Memlet(f"c[0:{horizontal_size}, 0:{vertical_size}]"))

    # sdfg.view()
    # sdfg.save("../icon4py/sdfgs/unstructured_inlining_test_sdfg_building.sdfgz")
    sdfg.validate()

    return sdfg, state, edges_to_replace


def test_deref_tasklet():
    horizontal_size = 20
    vertical_size = 5
    first_map_offset = 5

    sdfg, state, edges_to_replace = _make_sdfg_with_dref_tasklet(
        horizontal_size=horizontal_size,
        vertical_size=vertical_size,
        first_map_offset=first_map_offset,
    )
    sdfg.simplify()

    rng = np.random.default_rng(42)
    a = rng.random((horizontal_size, vertical_size), dtype=np.float64)
    idx = np.empty((horizontal_size, 2), dtype=np.int32)
    from random import sample
    idx[:, 0] = sample(list(range(horizontal_size)), k=horizontal_size)
    idx[:, 1] = sample(list(range(horizontal_size)), k=horizontal_size)
    # idx[:] += 7

    # idx[:, 0] = list(range(horizontal_size))
    # idx[:, 1] = list(range(horizontal_size))
    idx[:] += 7

    c_unfused = rng.random((horizontal_size, vertical_size), dtype=np.float64)
    c_fused = rng.random((horizontal_size, vertical_size), dtype=np.float64)

    sdfg(
        a=a,
        idx=idx,
        c=c_unfused,
    )

    sdfg.save("../icon4py/sdfgs/unstructured_inlining_test_sdfg_before.sdfgz")
    nsdfg1 = gtx_transformations.inline_fuser.inline_unstructured_dataflow_into_map(
        sdfg, state, edges_to_replace[0],
    )
    # sdfg.view()
    nsdfg2 = gtx_transformations.inline_fuser.inline_unstructured_dataflow_into_map(
        sdfg, state, edges_to_replace[1],
    )
    sdfg.save("../icon4py/sdfgs/unstructured_inlining_test_sdfg_after.sdfgz")
    sdfg.validate()
    # sdfg.view()

    assert nsdfg1 is not None
    assert nsdfg2 is not None

    # FIXME(benweb): make sure we can actually remove the producer
    gtx_transformations.gt_eliminate_dead_dataflow(
        sdfg,
        # run_simplify=False,
        run_simplify=True, # FIXME(benweb): I don't think this should be necessary
        validate=False,
    )
    # sdfg.view()
    sdfg.name = "second"
    sdfg.validate()

    sdfg(
        a=a,
        idx=idx,
        c=c_fused,
    )

    # print(a)
    # print(c_unfused)
    # print(c_fused)
    assert np.allclose(c_unfused, c_fused)


def test_dace_symbol_shadowing():

    M = dace.symbol("M")
    N = dace.symbol("N")

    @dace.program
    def symbol_shadowing_sdfg(
        A: dace.float32[N],
        B: dace.float32[N],
        C: dace.float32[N],
    ):
        for i in dace.map[0:M]:
            # this leads to a C++ for loop like:
            #
            # for (int i = 0; i < i; i += 1) {
            #
            # The issue being the `i < i`!
            for i in dace.map[0:i]:
                C[i] = A[i] + B[i]

    sdfg = symbol_shadowing_sdfg.to_sdfg(simplify=True)
    # sdfg.view()
    sdfg.validate()

    dtype = np.float32
    rng = np.random.default_rng(42)
    _M = 2
    _N = 2
    A = rng.random((_N), dtype=dtype)
    B = rng.random((_N), dtype=dtype)
    C = rng.random((_N), dtype=dtype)
    C_ref = rng.random((_N), dtype=dtype)
    C_ref[:] = C
    C_ref[:_M - 1] = A[:_M - 1] + B[:_M - 1]

    sdfg(
        A=A,
        B=B,
        C=C,
        N=_N,
        M=_M,
    )

    assert np.allclose(C, C_ref)


def test_compute_velocity_advection_in_corrector_step():


    sdfg = dace.SDFG.from_file("./compute_velocity_advection_in_corrector_step_after_pointwise_fusion.sdfgz")
    sdfg.validate()

    # FIXME(benweb): doesn't work if metric collection is enabled, because it will insert a new start state before
    state = sdfg.start_block
    validate_all = False

    def move_literals_into_producer(access):
        data = next(filter(lambda node: node.label == access, state.nodes()))
        producer_entry = state.entry_node(state.in_edges(data)[0].src)
        move_tasklet = gtx_transformations.GT4PyMoveTaskletIntoMap
        for iedge in list(state.in_edges(producer_entry)):
            scalar_node = iedge.src
            if not (
                isinstance(scalar_node, dace_nodes.AccessNode)
                and state.in_degree(scalar_node) == 1
                and isinstance(state.in_edges(scalar_node)[0].src, dace_nodes.Tasklet)
            ):
                continue
            candidate = move_tasklet(uids=gtx_utils.IDGeneratorPool())
            candidate.setup_match(
                sdfg,
                sdfg.cfg_id,
                sdfg.node_id(state),
                {
                    move_tasklet.tasklet: state.node_id(state.in_edges(scalar_node)[0].src),
                    move_tasklet.access_node: state.node_id(scalar_node),
                    move_tasklet.map_entry: state.node_id(producer_entry),
                },
                0,
            )
            if candidate.can_be_applied(state, 0, sdfg):
                candidate.apply(state, sdfg)

    def inline_structured(edges_to_replace):
        for e in edges_to_replace:
            result = gtx_transformations.inline_fuser.inline_dataflow_into_map(sdfg, state, e)
            assert result is not None
            dace_interstate.InlineSDFG.apply_to(sdfg, verify=True, nested_sdfg=result[0])
            sdfg.validate()

    def fuse_into_consumer(access):
        data = next(filter(lambda node: node.label == access, state.nodes()))
        assert 1 == len(state.in_edges(data)) and 1 == len(state.out_edges(data))
        gtx_transformations.MapFusionVertical.apply_to(
            sdfg,
            verify=True,
            first_map_exit=state.in_edges(data)[0].src,
            array=data,
            second_map_entry=state.out_edges(data)[0].dst,
        )
        sdfg.validate()

    def get_map(label):
        return next(
            node
            for node in state.nodes()
            if isinstance(node, dace_nodes.MapEntry) and node.label.startswith(label)
        )

    def get_edges_from_access(access):
        data = next(filter(lambda node: node.label == access, state.nodes()))
        edge_to_map = state.out_edges(data)
        assert 1 == len(state.in_edges(data))
        return [
            edge
            for oedge in edge_to_map
            for edge in state.out_edges(oedge.dst)
            if edge.data.data == access
        ]

    def inline(edges_to_replace):
        for e in edges_to_replace:
            gtx_transformations.inline_fuser.inline_unstructured_dataflow_into_map(
                sdfg, state, e,
            )
            sdfg.validate()

    if sdfg.name == "compute_velocity_advection_in_corrector_step":
        # inline(get_edges_from_access("gtir_tmp_101"))
        inline(get_edges_from_access("gtir_tmp_161"))
        sdfg.reset_cfg_list()
        inline(get_edges_from_access("gtir_tmp_126"))
        sdfg.reset_cfg_list()
        inline(get_edges_from_access("gtir_tmp_155"))
        sdfg.reset_cfg_list()

        move_literals_into_producer("gtir_tmp_4")
        sdfg.reset_cfg_list()
        inline_structured(get_edges_from_access("gtir_tmp_4"))
        sdfg.reset_cfg_list()
        move_literals_into_producer("vertical_cfl")
        sdfg.reset_cfg_list()
        fuse_into_consumer("vertical_cfl")
        sdfg.reset_cfg_list()

        # seems to be needed here
        sdfg.to_json(hash=False)
        
        # Simplify turns replicated copy Tasklets into scalar-to-scalar copies.
        sdfg.apply_transformations_repeated(
            gtx_transformations.RemoveScalarCopies(
                single_use_data=dace_analysis.FindSingleUseData().apply_pass(sdfg, None),
            ),
            validate=False,
        )
        sdfg.reset_cfg_list()
        
        gtx_transformations.horizontal_map_extending_range_fusion(
            sdfg, state, get_map("map_57_fieldop"), get_map("map_54_fieldop")
        )

        inline(get_edges_from_access("gtir_tmp_135"))

        sdfg.reset_cfg_list()

        gtx_transformations.gt_eliminate_dead_dataflow(
                sdfg,
                # run_simplify=False,
                run_simplify=True, # FIXME(benweb): I don't think this should be necessary
                validate=False,
            )

        sdfg.reset_cfg_list()

    sdfg.validate()

    sdfg.save("./compute_velocity_advection_in_corrector_step_after_inlining.sdfgz")

    return # below the attempts to get `horizontal_map_extending_range_fusion` working

    map1 = next(
        node for node in sdfg.start_block.nodes()
        if node.label.startswith("map_57_fieldop") and isinstance(node, dace_nodes.MapEntry)
    )
    map2 = next(
        node for node in sdfg.start_block.nodes()
        if node.label.startswith("map_54_fieldop") and isinstance(node, dace_nodes.MapEntry)
    )
    # gtx_transformations.horizontal_map_extending_range_fusion(sdfg, state, map1, map2)

    return # below the attempts to get `MapFusionVertical` working

    vertical_map_fusion = gtx_transformations.MapFusionVertical(
        only_toplevel_maps=True,
        consolidate_edges_only_if_not_extending=True,
        require_exclusive_intermediates=True, # added by Ben
    )
    # TODO(phimuell): Remove that hack once [issue#1911](https://github.com/spcl/dace/issues/1911)
    #   has been solved.
    from ordered_set import OrderedSet
    single_use_data = {sdfg: OrderedSet("gtir_tmp_4")}
    vertical_map_fusion._single_use_data = single_use_data

    # Fold single iteration Map dimensions first, otherwise their Memlets still
    #  refer to the parameter symbolically and `Range.covers()` fails to see that
    #  a producer covers a consumer, rejecting legal fusions.
    sdfg.apply_transformations_repeated(
        gtx_transformations.TrivialMapDimensionFolding(only_toplevel_maps=True),
        validate=False,
        validate_all=validate_all,
    )

    sdfg.apply_transformations_repeated(
        vertical_map_fusion,
        validate=False,
        validate_all=validate_all,
    )

    sdfg.save("../icon4py/sdfgs/compute_velocity_advection_in_corrector_step/compute_velocity_advection_in_corrector_step_after_inlining.sdfgz")
