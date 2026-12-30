use athena_prism::graph::{Graph, Pass};

#[test]
fn reversed_order_pruning_imports_and_aliasing() {
    let mut graph = Graph::default();
    graph.import("environment");
    graph.add(Pass::new("display", 3).read("b").write("c", 1));
    graph.add(Pass::new("shade", 2).read("a").read("environment").write("b", 1));
    graph.add(Pass::new("opaque", 1).write("a", 1).write("id", 1));
    graph.add(Pass::new("debug", 4).read("a").write("unused", 2));
    let plan = graph.compile(&["c", "id"]).unwrap();
    assert_eq!(
        plan.passes
            .iter()
            .map(|p| {
                p.op
            })
            .collect::<Vec<_>>(),
        [1, 2, 3]
    );
    assert_eq!(plan.slot("a"), plan.slot("c"));
    assert_ne!(plan.slot("id"), plan.slot("c"));
    assert_ne!(plan.slot("b"), plan.slot("c"));
    assert!(plan.slot("environment").is_none());
    assert_eq!(plan.slots.len(), 3);
}

#[test]
fn rejects_bad_wiring() {
    for bad in ["missing", "cycle", "collision", "import"] {
        let mut graph = Graph::default();
        graph.add(Pass::new("first", ()).read("b").write("a", 1));
        match bad {
            "cycle" => {
                graph.add(Pass::new("second", ()).read("a").write("b", 1));
            }
            "collision" => {
                graph.add(Pass::new("second", ()).write("a", 1).write("b", 1));
            }
            "import" => {
                graph.import("a");
                graph.import("b");
            }
            _ => {}
        }
        assert!(graph.compile(&["a"]).is_err());
    }
}
