import Foundation
import Metal

struct TowerGraph {
    let ctx: MetalContext
    let graph: Graph
    let wires: Wires
    let width: Int
    let area: ArgArea

    init(_ ctx: MetalContext, _ graph: Graph, _ wires: Wires, width: Int) {
        self.ctx = ctx
        self.graph = graph
        self.wires = wires
        self.width = width
        area = ArgArea(ctx)
    }

    private func framed(_ scratch: [MTLBuffer], _ rows: Int) -> GraphFrame {
        precondition(scratch.count == wires.scratch,
                     "\(scratch.count) scratch buffers for \(wires.scratch)")
        var vars = [Int](repeating: 0, count: GraphVar.count)
        vars[GraphVar.rows] = rows
        return GraphFrame(bufs: scratch + wires.fixed, tensors: wires.tensors,
                          refs: wires.refs, pools: wires.pools, vars: vars,
                          area: area, srqs: wires.srqs)
    }

    func run(_ tag: String, what: String, scratch: [MTLBuffer], rows: Int,
             stop: () -> Bool) throws {
        let frame = framed(scratch, rows)
        Verify.clean(graph, frame, what)
        try GPUGate.shared.layers(
            tag, what: what, count: graph.marks.count - 1, state: scratch[0],
            floats: rows * width, stop: stop) { il in
            GPUGate.encoded(ctx) { f in
                Runner.run(graph, graph.layer(il), f, frame)
            }
        }
    }
}
