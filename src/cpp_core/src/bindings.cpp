// bindings.cpp
//
// Pybind11 glue that exposes the native Ring-AllReduce engine to Python as the
// module `gpucoord_core`. NumPy arrays cross the boundary zero-copy on the way
// in (we read directly from the buffer) and as a fresh array on the way out.

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>

#include "ring_allreduce.hpp"
#include "socket_util.hpp"

namespace py = pybind11;
using namespace gpucoord;

// Accept a 1-D float32 NumPy array, run all_reduce, return a new float32 array.
static py::array_t<float> all_reduce_numpy(RingNode& self,
                                           py::array_t<float, py::array::c_style | py::array::forcecast> arr,
                                           ReduceOp op) {
    auto buf = arr.request();
    if (buf.ndim != 1) {
        throw std::invalid_argument("all_reduce expects a 1-D array; flatten first");
    }
    const float* ptr = static_cast<const float*>(buf.ptr);
    std::vector<float> data(ptr, ptr + buf.shape[0]);

    std::vector<float> result;
    {
        py::gil_scoped_release release;  // blocks on socket I/O
        result = self.all_reduce(std::move(data), op);
    }

    py::array_t<float> out(result.size());
    std::memcpy(out.request().ptr, result.data(), result.size() * sizeof(float));
    return out;
}

static py::array_t<float> all_reduce_mean_numpy(RingNode& self,
                                                py::array_t<float, py::array::c_style | py::array::forcecast> arr) {
    auto buf = arr.request();
    if (buf.ndim != 1) {
        throw std::invalid_argument("all_reduce_mean expects a 1-D array; flatten first");
    }
    const float* ptr = static_cast<const float*>(buf.ptr);
    std::vector<float> data(ptr, ptr + buf.shape[0]);

    std::vector<float> result;
    {
        py::gil_scoped_release release;  // blocks on socket I/O
        result = self.all_reduce_mean(std::move(data));
    }

    py::array_t<float> out(result.size());
    std::memcpy(out.request().ptr, result.data(), result.size() * sizeof(float));
    return out;
}

PYBIND11_MODULE(gpucoord_core, m) {
    m.doc() = "Native Ring-AllReduce collective communication engine (raw TCP + POSIX sockets)";

    py::enum_<ReduceOp>(m, "ReduceOp")
        .value("SUM", ReduceOp::Sum)
        .value("MAX", ReduceOp::Max)
        .value("MIN", ReduceOp::Min)
        .value("PROD", ReduceOp::Prod);

    py::register_exception<SocketError>(m, "SocketError");

    py::class_<RingNode>(m, "RingNode")
        .def(py::init([](int rank, int world_size, const std::vector<std::string>& peers) {
                 // Release the GIL: the constructor blocks on socket connect/
                 // accept. If we held the GIL, other Python threads acting as
                 // ring peers in the same process could never run to set up
                 // their own endpoints, deadlocking the handshake.
                 py::gil_scoped_release release;
                 return std::make_unique<RingNode>(rank, world_size, peers);
             }),
             py::arg("rank"), py::arg("world_size"), py::arg("peers"),
             "Construct a ring participant. Blocks until the ring is fully "
             "wired (listens for left neighbour, dials right neighbour).")
        .def("all_reduce", &all_reduce_numpy,
             py::arg("array"), py::arg("op") = ReduceOp::Sum,
             "In-place all-reduce over a 1-D float32 array. Length must be "
             "divisible by world_size.")
        .def("all_reduce_mean", &all_reduce_mean_numpy,
             py::arg("array"),
             "Sum-all-reduce followed by divide-by-N (gradient averaging).")
        .def_property_readonly("rank", &RingNode::rank)
        .def_property_readonly("world_size", &RingNode::world_size)
        .def_property_readonly("bytes_sent", &RingNode::bytes_sent,
                               "Total bytes this node has pushed onto the wire.");
}
