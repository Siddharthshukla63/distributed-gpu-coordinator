// ring_allreduce.cpp
#include "ring_allreduce.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <thread>

namespace gpucoord {

void RingNode::parse_endpoint(const std::string& ep, std::string& host, uint16_t& port) {
    auto colon = ep.find(':');
    if (colon == std::string::npos) {
        throw std::invalid_argument("endpoint must be host:port, got '" + ep + "'");
    }
    host = ep.substr(0, colon);
    port = static_cast<uint16_t>(std::stoi(ep.substr(colon + 1)));
}

RingNode::RingNode(int rank, int world_size, const std::vector<std::string>& peers)
    : rank_(rank), world_size_(world_size) {
    if (world_size < 1) throw std::invalid_argument("world_size must be >= 1");
    if (rank < 0 || rank >= world_size) throw std::invalid_argument("rank out of range");
    if (static_cast<int>(peers.size()) != world_size) {
        throw std::invalid_argument("peers vector must have exactly world_size entries");
    }

    // A single-node "ring" needs no sockets; all_reduce is the identity.
    if (world_size == 1) return;

    // Our own listen endpoint is peers[rank]; the right neighbour we dial is
    // peers[(rank+1)%N].
    std::string my_host;
    uint16_t my_port;
    parse_endpoint(peers[rank], my_host, my_port);

    int right = (rank + 1) % world_size;
    std::string right_host;
    uint16_t right_port;
    parse_endpoint(peers[right], right_host, right_port);

    // Deadlock-free connection setup: every node both listens (for its left
    // neighbour) and dials (its right neighbour). If every node tried to
    // connect first and accept second in lockstep, a fully-connected ring
    // could still wire up, but to be safe we open the listener first, then
    // spawn a thread that accepts while the main thread dials. connect_to
    // retries with backoff, so ordering between processes does not matter.
    Socket listener = listen_on(my_port);

    Socket accepted;
    std::exception_ptr accept_err;
    std::thread accept_thread([&]() {
        try {
            accepted = accept_one(listener);
        } catch (...) {
            accept_err = std::current_exception();
        }
    });

    // If connect_to throws, we must still join the accept thread before the
    // std::thread object is destroyed, otherwise the runtime calls
    // std::terminate. Capture the error, always join, then rethrow.
    std::exception_ptr connect_err;
    try {
        send_sock_ = connect_to(right_host, right_port);
    } catch (...) {
        connect_err = std::current_exception();
    }

    accept_thread.join();

    if (connect_err) std::rethrow_exception(connect_err);
    if (accept_err) std::rethrow_exception(accept_err);
    recv_sock_ = std::move(accepted);
}

void RingNode::apply_op(float* dst, const float* src, size_t n, ReduceOp op) {
    switch (op) {
        case ReduceOp::Sum:
            for (size_t i = 0; i < n; ++i) dst[i] += src[i];
            break;
        case ReduceOp::Max:
            for (size_t i = 0; i < n; ++i) dst[i] = std::max(dst[i], src[i]);
            break;
        case ReduceOp::Min:
            for (size_t i = 0; i < n; ++i) dst[i] = std::min(dst[i], src[i]);
            break;
        case ReduceOp::Prod:
            for (size_t i = 0; i < n; ++i) dst[i] *= src[i];
            break;
    }
}

std::vector<float> RingNode::all_reduce(std::vector<float> data, ReduceOp op) {
    const int N = world_size_;
    if (N == 1) return data;  // nothing to reduce

    const size_t total = data.size();
    if (total % static_cast<size_t>(N) != 0) {
        throw std::invalid_argument(
            "buffer length (" + std::to_string(total) +
            ") must be divisible by world_size (" + std::to_string(N) + ")");
    }
    const size_t chunk = total / static_cast<size_t>(N);

    // chunk_offset(i) gives the start index of chunk i within the flat buffer.
    auto chunk_offset = [chunk](int i) { return static_cast<size_t>(i) * chunk; };
    const size_t chunk_bytes = chunk * sizeof(float);

    // Scratch buffer for the chunk arriving from the left neighbour.
    std::vector<float> recv_buf(chunk);

    // --- Phase 1: reduce-scatter -------------------------------------------
    // On step s, rank r sends chunk index (r - s + N) % N to the right and
    // receives chunk index (r - s - 1 + N) % N from the left, accumulating it.
    // After N-1 steps, rank r owns the fully-reduced chunk at index
    // (r + 1) % N.
    for (int step = 0; step < N - 1; ++step) {
        int send_idx = (rank_ - step + N) % N;
        int recv_idx = (rank_ - step - 1 + N) % N;

        std::vector<uint8_t> out(chunk_bytes);
        std::memcpy(out.data(), data.data() + chunk_offset(send_idx), chunk_bytes);

        // Send-then-receive on separate sockets. Because send and recv use
        // different TCP connections (right vs left neighbour) and the OS socket
        // buffers absorb a full chunk, this does not deadlock even though every
        // node sends before it receives.
        send_framed(send_sock_, out);
        bytes_sent_ += out.size() + sizeof(uint32_t);

        std::vector<uint8_t> in = recv_framed(recv_sock_);
        if (in.size() != chunk_bytes) throw std::runtime_error("reduce-scatter: chunk size mismatch");
        std::memcpy(recv_buf.data(), in.data(), chunk_bytes);

        apply_op(data.data() + chunk_offset(recv_idx), recv_buf.data(), chunk, op);
    }

    // --- Phase 2: all-gather -----------------------------------------------
    // Now circulate the reduced chunks. On step s, rank r sends chunk index
    // (r + 1 - s + N) % N and overwrites the chunk it receives (it is already
    // fully reduced, so we copy rather than accumulate). After N-1 steps every
    // rank holds every reduced chunk.
    for (int step = 0; step < N - 1; ++step) {
        int send_idx = (rank_ + 1 - step + N) % N;
        int recv_idx = (rank_ - step + N) % N;

        std::vector<uint8_t> out(chunk_bytes);
        std::memcpy(out.data(), data.data() + chunk_offset(send_idx), chunk_bytes);

        send_framed(send_sock_, out);
        bytes_sent_ += out.size() + sizeof(uint32_t);

        std::vector<uint8_t> in = recv_framed(recv_sock_);
        if (in.size() != chunk_bytes) throw std::runtime_error("all-gather: chunk size mismatch");
        std::memcpy(data.data() + chunk_offset(recv_idx), in.data(), chunk_bytes);
    }

    return data;
}

std::vector<float> RingNode::all_reduce_mean(std::vector<float> data) {
    auto reduced = all_reduce(std::move(data), ReduceOp::Sum);
    const float inv = 1.0f / static_cast<float>(world_size_);
    for (float& v : reduced) v *= inv;
    return reduced;
}

}  // namespace gpucoord
