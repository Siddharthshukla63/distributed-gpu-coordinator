// ring_allreduce.hpp
//
// A from-scratch implementation of the Ring-AllReduce collective communication
// algorithm over raw TCP, the same algorithm Horovod/NCCL use to synchronise
// gradients across GPUs without a central parameter-server bottleneck.
//
// Topology
// --------
// N nodes are arranged in a logical ring. Node r only ever talks to two peers:
//   right = (r + 1) % N   (we send to it)
//   left  = (r - 1 + N) % N (we receive from it)
//
// Algorithm (operates on a float buffer split into N equal chunks)
// ----------------------------------------------------------------
// Phase 1 - reduce-scatter (N-1 steps):
//   Each step, every node sends one chunk to its right neighbour and adds the
//   chunk it receives from its left neighbour into the corresponding slot.
//   After N-1 steps, each node holds exactly one fully-reduced chunk.
//
// Phase 2 - all-gather (N-1 steps):
//   The fully-reduced chunks are passed around the ring so that, after another
//   N-1 steps, every node has every reduced chunk.
//
// Cost: 2(N-1) sends of size (total/N) per node. Bandwidth-optimal: the total
// data each node moves is independent of N, which is the whole reason this
// scales where a star topology (central server) does not.

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "socket_util.hpp"

namespace gpucoord {

// How to combine values arriving from peers. SUM is what gradient averaging
// needs (sum then divide by N); the others are included to mirror a real
// collective-comm API surface.
enum class ReduceOp { Sum, Max, Min, Prod };

// One participant in the ring. Construction performs the connection handshake:
// every node listens for its left neighbour and dials its right neighbour, so
// once all RingNode objects are constructed the ring is fully wired.
class RingNode {
public:
    // rank      : this node's index in [0, world_size)
    // world_size: total number of nodes N
    // peers     : host:port of every rank, indexed by rank. peers[rank] is our
    //             own listen address; peers[(rank+1)%N] is who we dial.
    RingNode(int rank, int world_size, const std::vector<std::string>& peers);

    // Run an in-place all-reduce over `data`. Length must be divisible by
    // world_size (the caller pads if necessary). Returns the synchronised
    // buffer; after the call every rank holds identical contents.
    std::vector<float> all_reduce(std::vector<float> data, ReduceOp op = ReduceOp::Sum);

    // Convenience wrapper: all_reduce with Sum followed by a divide-by-N, i.e.
    // the gradient-averaging operation used in data-parallel training.
    std::vector<float> all_reduce_mean(std::vector<float> data);

    int rank() const { return rank_; }
    int world_size() const { return world_size_; }

    // Total bytes pushed onto the wire across this node's lifetime. Used by the
    // benchmark harness to verify the 2(N-1) bandwidth claim empirically.
    uint64_t bytes_sent() const { return bytes_sent_; }

private:
    // Split a host:port string into its two parts.
    static void parse_endpoint(const std::string& ep, std::string& host, uint16_t& port);

    // Apply `op` element-wise: dst[i] = op(dst[i], src[i]).
    static void apply_op(float* dst, const float* src, size_t n, ReduceOp op);

    int rank_;
    int world_size_;
    Socket send_sock_;  // connection to right neighbour
    Socket recv_sock_;  // connection from left neighbour
    uint64_t bytes_sent_ = 0;
};

}  // namespace gpucoord
