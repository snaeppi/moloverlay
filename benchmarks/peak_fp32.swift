// Measures the GPU's peak FP32 rate with a chain of independent fused multiply-adds.
// Prints one line: <lane operations per second> <FLOP per second>, where a fused
// multiply-add counts as one lane operation and two FLOP.
//
//     swift benchmarks/peak_fp32.swift
import Metal

let source = """
#include <metal_stdlib>
using namespace metal;
kernel void fma_chain(device float *out [[buffer(0)]], constant uint &iters [[buffer(1)]],
                      uint gid [[thread_position_in_grid]]) {
  float a = gid * 1e-9f, b = a + 1, c = a + 2, d = a + 3, e = a + 4, f = a + 5, g = a + 6, h = a + 7;
  for (uint i = 0; i < iters; ++i) {
    a = fma(a, 0.999f, 0.001f); b = fma(b, 0.999f, 0.001f); c = fma(c, 0.999f, 0.001f); d = fma(d, 0.999f, 0.001f);
    e = fma(e, 0.999f, 0.001f); f = fma(f, 0.999f, 0.001f); g = fma(g, 0.999f, 0.001f); h = fma(h, 0.999f, 0.001f);
  }
  out[gid] = a + b + c + d + e + f + g + h;
}
"""

let device = MTLCreateSystemDefaultDevice()!
let library = try! device.makeLibrary(source: source, options: nil)
let pipeline = try! device.makeComputePipelineState(function: library.makeFunction(name: "fma_chain")!)
let queue = device.makeCommandQueue()!
let threads = 1 << 20
var iters: UInt32 = 32768
let out = device.makeBuffer(length: threads * 4, options: .storageModeShared)!

func run() -> Double {
  let command = queue.makeCommandBuffer()!
  let encoder = command.makeComputeCommandEncoder()!
  encoder.setComputePipelineState(pipeline)
  encoder.setBuffer(out, offset: 0, index: 0)
  encoder.setBytes(&iters, length: 4, index: 1)
  encoder.dispatchThreads(MTLSize(width: threads, height: 1, depth: 1),
                          threadsPerThreadgroup: MTLSize(width: pipeline.maxTotalThreadsPerThreadgroup, height: 1, depth: 1))
  encoder.endEncoding()
  command.commit()
  command.waitUntilCompleted()
  return command.gpuEndTime - command.gpuStartTime
}

_ = run()
let best = (0..<5).map { _ in run() }.min()!
let ops = Double(threads) * Double(iters) * 8 / best
print(ops, 2 * ops)
