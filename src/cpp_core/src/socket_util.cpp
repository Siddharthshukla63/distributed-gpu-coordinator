// socket_util.cpp
#include "socket_util.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <thread>
#include <chrono>

namespace gpucoord {

static std::string errno_str(const std::string& prefix) {
    return prefix + ": " + std::strerror(errno);
}

void Socket::close() noexcept {
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
}

void Socket::set_no_delay() {
    int flag = 1;
    if (::setsockopt(fd_, IPPROTO_TCP, TCP_NODELAY, &flag, sizeof(flag)) < 0) {
        throw SocketError(errno_str("setsockopt(TCP_NODELAY)"));
    }
}

void Socket::set_reuse_addr() {
    int flag = 1;
    if (::setsockopt(fd_, SOL_SOCKET, SO_REUSEADDR, &flag, sizeof(flag)) < 0) {
        throw SocketError(errno_str("setsockopt(SO_REUSEADDR)"));
    }
}

void Socket::send_all(const void* data, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    size_t sent = 0;
    while (sent < len) {
        // MSG_NOSIGNAL: a write to a peer that has gone away should return
        // EPIPE rather than raising SIGPIPE and killing the whole process.
        ssize_t n = ::send(fd_, p + sent, len - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;  // interrupted by signal, retry
            throw SocketError(errno_str("send"));
        }
        if (n == 0) throw SocketError("send: peer closed connection");
        sent += static_cast<size_t>(n);
    }
}

void Socket::recv_all(void* data, size_t len) {
    uint8_t* p = static_cast<uint8_t*>(data);
    size_t got = 0;
    while (got < len) {
        ssize_t n = ::recv(fd_, p + got, len - got, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            throw SocketError(errno_str("recv"));
        }
        if (n == 0) throw SocketError("recv: peer closed connection");
        got += static_cast<size_t>(n);
    }
}

Socket listen_on(uint16_t port, int backlog) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) throw SocketError(errno_str("socket"));

    Socket s(fd);
    s.set_reuse_addr();

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
    addr.sin_port = htons(port);

    if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        throw SocketError(errno_str("bind"));
    }
    if (::listen(fd, backlog) < 0) {
        throw SocketError(errno_str("listen"));
    }
    return s;
}

Socket accept_one(const Socket& listener) {
    int fd = ::accept(listener.fd(), nullptr, nullptr);
    if (fd < 0) throw SocketError(errno_str("accept"));
    Socket s(fd);
    s.set_no_delay();
    return s;
}

Socket connect_to(const std::string& host, uint16_t port,
                  int max_retries, int backoff_ms) {
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) <= 0) {
        throw SocketError("inet_pton: invalid host '" + host + "'");
    }

    for (int attempt = 0; attempt <= max_retries; ++attempt) {
        int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) throw SocketError(errno_str("socket"));
        Socket s(fd);

        if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
            s.set_no_delay();
            return s;
        }
        // Peer not up yet (ECONNREFUSED) is expected during bootstrap; back off
        // and retry. Any other error, or running out of retries, is fatal.
        s.close();
        if (attempt == max_retries) {
            throw SocketError(errno_str("connect to " + host + ":" + std::to_string(port)));
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(backoff_ms));
    }
    throw SocketError("connect: exhausted retries");  // unreachable
}

void send_framed(Socket& sock, const std::vector<uint8_t>& payload) {
    uint32_t len = htonl(static_cast<uint32_t>(payload.size()));
    sock.send_all(&len, sizeof(len));
    if (!payload.empty()) sock.send_all(payload.data(), payload.size());
}

std::vector<uint8_t> recv_framed(Socket& sock) {
    uint32_t net_len = 0;
    sock.recv_all(&net_len, sizeof(net_len));
    uint32_t len = ntohl(net_len);
    std::vector<uint8_t> buf(len);
    if (len > 0) sock.recv_all(buf.data(), len);
    return buf;
}

}  // namespace gpucoord
