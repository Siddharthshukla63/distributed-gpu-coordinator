// socket_util.hpp
//
// Thin RAII wrappers around POSIX BSD sockets. The goal is to give the
// Ring-AllReduce layer a tiny, exception-safe surface for opening listening
// sockets, dialing peers, and shuttling fixed-size byte buffers with the
// length-prefix framing that TCP (a stream protocol) requires.
//
// We deliberately avoid any third-party networking library here: the whole
// point of the project is to show that the collective-communication layer
// is built from raw syscalls, the same primitives NCCL/Gloo sit on top of.

#pragma once

#include <cstdint>
#include <cstddef>
#include <string>
#include <stdexcept>
#include <vector>

namespace gpucoord {

// Thrown for any unrecoverable socket-level failure. Carries the errno text
// so the Python side can surface a useful message instead of a bare code.
class SocketError : public std::runtime_error {
public:
    explicit SocketError(const std::string& what) : std::runtime_error(what) {}
};

// Owns a single file descriptor. Move-only: copying a socket fd and letting
// two objects close() it independently is a classic double-close bug.
class Socket {
public:
    Socket() noexcept : fd_(-1) {}
    explicit Socket(int fd) noexcept : fd_(fd) {}

    // No copying.
    Socket(const Socket&) = delete;
    Socket& operator=(const Socket&) = delete;

    // Moving transfers ownership and nulls the source.
    Socket(Socket&& other) noexcept : fd_(other.fd_) { other.fd_ = -1; }
    Socket& operator=(Socket&& other) noexcept {
        if (this != &other) {
            close();
            fd_ = other.fd_;
            other.fd_ = -1;
        }
        return *this;
    }

    ~Socket() { close(); }

    int fd() const noexcept { return fd_; }
    bool valid() const noexcept { return fd_ >= 0; }
    void close() noexcept;

    // Disable Nagle's algorithm. For latency-sensitive gradient exchange we
    // never want the kernel to coalesce our small framing headers.
    void set_no_delay();

    // Allow immediate reuse of the bound address after a restart, so a node
    // that crashed and respawns doesn't hit "Address already in use".
    void set_reuse_addr();

    // Blocking send/recv that loop until the *entire* buffer is transferred
    // or the peer disconnects. Plain ::send / ::recv can do partial I/O.
    void send_all(const void* data, size_t len);
    void recv_all(void* data, size_t len);

private:
    int fd_;
};

// Open a listening socket bound to `port` on all interfaces. `backlog` is the
// accept queue depth. Returns a Socket in the LISTEN state.
Socket listen_on(uint16_t port, int backlog = 16);

// Block until one inbound connection arrives on `listener`, then return it.
Socket accept_one(const Socket& listener);

// Dial `host:port`. Retries up to `max_retries` times with a short backoff so
// that a coordinator can come up before/after its peers without a strict
// ordering requirement (peers race to connect during cluster bootstrap).
Socket connect_to(const std::string& host, uint16_t port,
                  int max_retries = 50, int backoff_ms = 100);

// --- Length-prefixed message framing ----------------------------------------
// TCP is a byte stream with no message boundaries. We prepend a 4-byte
// big-endian length so the receiver knows exactly how many bytes to pull for
// one logical message (a tensor chunk).

void send_framed(Socket& sock, const std::vector<uint8_t>& payload);
std::vector<uint8_t> recv_framed(Socket& sock);

}  // namespace gpucoord
