from __future__ import annotations

import ast
import copy
import dataclasses
from typing import Optional

import dace
from dace import data as dace_data
from dace.sdfg import graph as dace_graph, nodes as dace_nodes

@dataclasses.dataclass
class _ConstantBroadcast:
    """
    "Container" for a matching pass. Here we store all data regarding the broadcasts that we'd like to fuse.

    We're lookign for structures with the pattern
        tlet1(out = some constant) -> s ->           Map[i, k]{ tlet2(`out = inp`) } -> A[i, k]
        TaskLet1                   -> AccessNode1 -> Map {TaskLet2}                  -> AccessNode2
    If then every consume rmaps reads the same value, we can just fuse this into it.
    """

    array_node: dace_nodes.AccessNode  # AccessNode2, i.e. the map A
    map_entry: dace_nodes.MapEntry  # The producer map
    map_tasklet: dace_nodes.Tasklet  # The Tasklet inside the producer Map
    folded_code: str  # The Map's Tasklet code with the literals substituted
    sources: list[tuple[dace_nodes.Tasklet, dace_nodes.AccessNode]]  # (TaskLet1, AccessNode1)
    reads: list[dace_graph.MultiConnectorEdge[dace.Memlet]]  # Consumers of AccessNode2
    # The following we only set if A is a transient (program output) and therefore MUST be written
    writer_entry: Optional[dace_nodes.MapEntry] = None # Consumer map that will now write to the global
    write_subset: Optional[dace.subsets.Range] = None # "Content" of the write


def _literal_value_of(tasklet: dace_nodes.Tasklet) -> Optional[str]:
    """
    If `tasklet` is `out = <Python literal>` return the literal's source, else `None`.
    """
    # Inputs => Not a constant for sure
    if tasklet.in_connectors:
        return None
    if len(tasklet.out_connectors) != 1 or getattr(tasklet, "side_effects", False):
        return None
    try:
        body = ast.parse(tasklet.code.as_string.strip()).body
    except SyntaxError:
        return None
    # TODO(amherz): I guess here we could have longer bodies that are still valid targets?
    if len(body) != 1 or not isinstance(body[0], ast.Assign) or len(body[0].targets) != 1:
        return None
    rhs = ast.unparse(body[0].value)
    try:
        # TODO(amherz): Maybe here we could accept operations between literals such as +/-/...?
        ast.literal_eval(rhs)  
    except ValueError:
        return None
    return rhs

def _fold_literals_into_code(code: str, literals: dict[str, str]) -> str:
    """
    Replace every use of an input connector in `code` by its literal.
    """
    class _Substitute(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.AST:
            if isinstance(node.ctx, ast.Load) and node.id in literals:
                return ast.copy_location(ast.parse(literals[node.id], mode="eval").body, node)
            return node

    tree = _Substitute().visit(ast.parse(code))
    return ast.unparse(ast.fix_missing_locations(tree))

def _find_writer_map(
    state: dace.SDFGState,
    producer_entry: dace_nodes.MapEntry,
    array_node: dace_nodes.AccessNode,
) -> Optional[dace_nodes.MapEntry]:
    """
    Return a top level consumer Map of array_node with the producer's exact range.
    """
    scope_dict = state.scope_dict()
    producer_ranges = [str(r) for r in producer_entry.map.range.ranges]
    for oedge in state.out_edges(array_node):
        consumer = oedge.dst
        if scope_dict[consumer] is not None:
            continue
        if len(consumer.map.params) != len(producer_entry.map.params):
            continue
        # Check that the range is the same, to be safe
        if [str(r) for r in consumer.map.range.ranges] == producer_ranges:
            return consumer
    return None


def _rename_params(
    subset: dace.subsets.Range, old_params: list[str], new_params: list[str]
) -> dace.subsets.Range:
    """Rewrite `subset` from the producer's Map parameters to the writer's ones."""
    new_subset = copy.deepcopy(subset)
    # Go through temporary names, in case the two Maps use overlapping names.
    tmp = {old: f"__tmp_param_{i}" for i, old in enumerate(old_params)}
    new_subset.replace({dace.symbolic.symbol(o): dace.symbolic.symbol(t) for o, t in tmp.items()})
    new_subset.replace(
        {dace.symbolic.symbol(tmp[o]): dace.symbolic.symbol(n) for o, n in zip(old_params, new_params)}
    )
    return new_subset

def _match(
    sdfg: dace.SDFG,
    state: dace.SDFGState,
    array_node: dace_nodes.AccessNode,
    data_occurrences: dict[str, int],
) -> Optional[_ConstantBroadcast]:
    """
    Check if `array_node` is a constant broadcast that can be fully removed.
    """
    # A itself: a temporary, used only here, written once by a Map
    desc = array_node.desc(sdfg)
    is_global = not desc.transient
    if isinstance(desc, dace_data.View):
        return None
    if not isinstance(desc, dace_data.Array):
        return None
    if data_occurrences.get(array_node.data, 0) != 1:
        return None
    if state.in_degree(array_node) != 1 or state.out_degree(array_node) == 0:
        return None
    map_exit = next(iter(state.in_edges(array_node))).src
    if not isinstance(map_exit, dace_nodes.MapExit) or state.out_degree(map_exit) != 1:
        return None
    map_entry = state.entry_node(map_exit)
    params = set(map_entry.map.params)

    # The producer Map: its body is exactly one Tasklet whos ecomputations do not include the indices
    body = [
        n for n in state.scope_subgraph(map_entry).nodes() if n is not map_entry and n is not map_exit
    ]
    # TODO(amherz): I guess here we could have longer bodies that are still valid targets?
    if len(body) != 1 or not isinstance(body[0], dace_nodes.Tasklet):
        return None
    map_tasklet: dace_nodes.Tasklet = body[0]
    if map_tasklet.language != dace.dtypes.Language.Python:
        return None
    if params & {str(s) for s in map_tasklet.free_symbols}:
        return None  
    if len(map_tasklet.out_connectors) != 1 or state.out_degree(map_tasklet) != 1:
        return None
    
    # Every input of that Tasklet must come from a top level `out = <literal>`.
    literals: dict[str, str] = {}
    sources: list[tuple[dace_nodes.Tasklet, dace_nodes.AccessNode]] = []
    for iedge in state.in_edges(map_tasklet):
        if iedge.data.is_empty():
            continue  
        if params & {str(s) for s in iedge.data.free_symbols}:
            return None
        scalar_node = state.memlet_path(iedge)[0].src
        if not isinstance(scalar_node, dace_nodes.AccessNode):
            return None
        scalar_desc = scalar_node.desc(sdfg)
        if not scalar_desc.transient or scalar_desc.total_size != 1:
            return None
        if data_occurrences.get(scalar_node.data, 0) != 1 or state.in_degree(scalar_node) != 1:
            return None
        literal_tasklet = next(iter(state.in_edges(scalar_node))).src
        if not isinstance(literal_tasklet, dace_nodes.Tasklet):
            return None
        if state.out_degree(literal_tasklet) != 1:
            return None
        literal = _literal_value_of(literal_tasklet)
        if literal is None:
            return None
        literals[iedge.dst_conn] = literal
        sources.append((literal_tasklet, scalar_node))
    if set(literals) != set(map_tasklet.in_connectors):
        return None
    
    # Every reader of A is inside a Map and reads exactly one element.
    reads: list[dace_graph.MultiConnectorEdge[dace.Memlet]] = []
    for oedge in state.out_edges(array_node):
        if not isinstance(oedge.dst, dace_nodes.MapEntry):
            return None
        for leaf in state.memlet_tree(oedge).leaves():
            if not isinstance(leaf.src, dace_nodes.MapEntry):
                return None
            if (leaf.data.src_subset.num_elements() == 1) != True:  
                return None
            reads.append(leaf)

    # If we're replacing a transient node that we must write th eocnsume rmap will take over
    # the write and output it as a parameter. 
    writer_entry = None
    write_subset = None
    if is_global:
        writer_entry = _find_writer_map(state, map_entry, array_node)
        if writer_entry is None:
            return None
        producer_write = next(iter(state.in_edges(map_exit))).data.subset
        write_subset = _rename_params(
            producer_write, map_entry.map.params, writer_entry.map.params
        )

    folded_code = _fold_literals_into_code(map_tasklet.code.as_string, literals)
    return _ConstantBroadcast(
        array_node=array_node,
        map_entry=map_entry,
        map_tasklet=map_tasklet,
        folded_code=folded_code,
        sources=sources,
        reads=reads,
        writer_entry=writer_entry,
        write_subset=write_subset,
    )

def _apply(sdfg: dace.SDFG, state: dace.SDFGState, match: _ConstantBroadcast) -> None:
    """Rewire every read to a local constant Tasklet and remove the broadcast chain."""
    out_conn = next(iter(match.map_tasklet.out_connectors))
    out_type = match.map_tasklet.out_connectors[out_conn]
    dtype = match.array_node.desc(sdfg).dtype

    # One constant per map (no need to duplicate)
    constant_in_map: dict[dace_nodes.MapEntry, dace_nodes.AccessNode] = {}

    def get_constant(map_entry: dace_nodes.MapEntry) -> dace_nodes.AccessNode:
        if map_entry in constant_in_map:
            return constant_in_map[map_entry]
        local_name, _ = sdfg.add_scalar(
            f"__const_{match.array_node.data}", dtype, transient=True, find_new_name=True
        )
        const_tasklet = state.add_tasklet(
            name=f"{match.map_tasklet.label}_const",
            inputs={},
            outputs={out_conn: out_type},
            code=match.folded_code,
        )
        local_node = state.add_access(local_name)
        # The empty Memlet places the new Tasklet inside the Map scope.
        state.add_nedge(map_entry, const_tasklet, dace.Memlet())
        state.add_edge(const_tasklet, out_conn, local_node, None, dace.Memlet(f"{local_name}[0]"))
        constant_in_map[map_entry] = local_node
        return local_node

    # 1. Next to every read, compute the constant locally.
    for read in match.reads:
        local_node = get_constant(read.src)
        other_subset = None
        if isinstance(read.dst, dace_nodes.AccessNode):
            other_subset = copy.deepcopy(read.data.get_dst_subset(read, state))
        state.add_edge(
            local_node,
            None,
            read.dst,
            read.dst_conn,
            dace.Memlet(data=local_node.data, subset="0", other_subset=other_subset),
        )

    # 2. Disconnect the old reads (also removes unused connectors on the Map entries)
    for read in match.reads:
        state.remove_memlet_path(read, remove_orphans=False)
    print(f"Done removing edges")

    # 3. Remove the producer Map and handle A
    map_nodes = set(state.scope_subgraph(match.map_entry).nodes())
    if match.writer_entry is None:
        state.remove_nodes_from(map_nodes | {match.array_node})
        sdfg.remove_data(match.array_node.data, validate=False)
    else:
        state.remove_nodes_from(map_nodes)
        local_node = get_constant(match.writer_entry)
        # local -> MapExit -> A
        state.add_memlet_path(
            local_node,
            state.exit_node(match.writer_entry),
            match.array_node,
            memlet=dace.Memlet(
                data=match.array_node.data,
                subset=copy.deepcopy(match.write_subset),
                other_subset="0",
            ),
        )

    # 4. Remove the literal Tasklets and their scalars if nobody else reads them
    for literal_tasklet, scalar_node in match.sources:
        if scalar_node in state.nodes() and state.out_degree(scalar_node) == 0:
            state.remove_nodes_from([literal_tasklet, scalar_node])
            sdfg.remove_data(scalar_node.data, validate=False)

def gt_inline_constant_broadcasts(sdfg: dace.SDFG) -> list[str]:
    """
    Inline every constant broadcast of sdfg into its readers.
    """
    data_occurrences: dict[str, int] = {}
    for st in sdfg.states():
        for dnode in st.data_nodes():
            data_occurrences[dnode.data] = data_occurrences.get(dnode.data, 0) + 1

    removed: list[str] = []
    for state in sdfg.states():
        scope_dict = state.scope_dict()
        candidates = [n for n in state.data_nodes() if scope_dict[n] is None]
        for array_node in candidates:
            if array_node not in state.nodes():
                continue  # Already removed by an earlier match.
            match = _match(sdfg, state, array_node, data_occurrences)
            if match is None:
                continue
            name = array_node.data
            _apply(sdfg, state, match)
            removed.append(name)
            scope_dict = state.scope_dict()


    sdfg.validate()
    return removed