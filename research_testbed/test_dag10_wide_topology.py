from research_testbed import test_dag10_wide as dag10


def test_dag10_topology_has_10_unique_agents():
    layers = dag10.topological_layers()
    flat = [node for layer in layers for node in layer]
    assert len(flat) == 10
    assert len(set(flat)) == 10
    assert flat[0] == "agent00"
    assert flat[-1] == "agent09"


def test_dag10_prefix_targets_sum_to_18000_without_tiny_agent():
    targets = dag10.DAG10_PREFIX_TARGET_TOKENS
    assert set(targets) == set(dag10.AGENT_IDS)
    assert sum(targets.values()) == 18000
    assert min(targets.values()) >= 800
    assert len(set(targets.values())) > 1


def test_dag10_topology_layers_are_expected_widths():
    layers = dag10.topological_layers()
    assert [len(layer) for layer in layers] == [1, 3, 4, 1, 1]
    assert layers[2] == ["agent04", "agent05", "agent06", "agent07"]


def test_dag10_join_dependencies_and_next_agent_labels():
    preds = dag10.predecessors()
    assert preds["agent08"] == ["agent04", "agent06"]
    assert preds["agent09"] == ["agent05", "agent07", "agent08"]
    assert dag10.next_agent_label("agent00") == "agent01,agent02,agent03"
    assert dag10.next_agent_label("agent09") is None


def test_install_dag10_globals_updates_shared_diamond_helpers():
    dag10._install_dag10_globals()
    assert len(dag10.diamond.AGENT_IDS) == 10
    assert dag10.diamond._ROLE_NAMES["agent08"] == "ImplementationLead"
