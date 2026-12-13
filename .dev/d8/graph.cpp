#include <mlx/mlx.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <stdexcept>
#include <unordered_map>
namespace nb = nanobind;
namespace mx = mlx::core;
using A = mx::array;
using V = std::vector<A>;
struct Node {
  std::vector<size_t> inputs;
  std::vector<mx::Shape> shapes;
  std::vector<mx::Dtype> types;
  std::shared_ptr<mx::Primitive> primitive;
};
struct Graph {
  std::vector<Node> ops;
  V constants;
  std::vector<size_t> result;
  std::vector<mx::Shape> shapes;
  std::vector<mx::Dtype> types;
  std::vector<bool> used;
  size_t count = 0;
  Graph(const V &args, const V &out) {
    std::unordered_map<uintptr_t, size_t> ids;
    for (auto &x : args) {
      if (!ids.emplace(x.id(), count++).second)
        throw std::invalid_argument("aliased graph inputs");
      shapes.push_back(x.shape());
      types.push_back(x.dtype());
      used.push_back(false);
    }
    auto visit = [&](auto &&self, const A &x) -> size_t {
      auto pos = ids.find(x.id());
      if (pos != ids.end()) {
        if (pos->second < args.size())
          used[pos->second] = true;
        return pos->second;
      }
      if (!x.has_primitive() || x.status() != A::Status::unscheduled) {
        size_t id = ~constants.size();
        constants.push_back(x);
        ids.emplace(x.id(), id);
        return id;
      }
      Node node;
      for (auto &v : x.inputs())
        node.inputs.push_back(self(self, v));
      node.primitive = x.primitive_ptr();
      for (auto &y : x.outputs()) {
        if (!ids.emplace(y.id(), count++).second)
          throw std::invalid_argument("partially bound sibling outputs");
        node.shapes.push_back(y.shape());
        node.types.push_back(y.dtype());
      }
      ops.push_back(std::move(node));
      return ids.at(x.id());
    };
    for (auto &x : out)
      result.push_back(visit(visit, x));
    for (size_t i = 0; i < used.size(); i++)
      if (!used[i])
        throw std::invalid_argument("unconnected dynamic input " +
                                    std::to_string(i));
  }
  V run(const V &args) const {
    if (args.size() != shapes.size())
      throw std::invalid_argument("arity mismatch");
    V v;
    v.reserve(count);
    for (size_t i = 0; i < args.size(); i++) {
      if (args[i].shape() != shapes[i] || args[i].dtype() != types[i])
        throw std::invalid_argument("shape or dtype mismatch");
      v.push_back(args[i]);
    }
    auto get = [&](size_t i) -> const A & {
      return i < count ? v[i] : constants[~i];
    };
    for (auto &op : ops) {
      V in;
      in.reserve(op.inputs.size());
      for (auto i : op.inputs)
        in.push_back(get(i));
      if (op.shapes.size() == 1)
        v.emplace_back(op.shapes[0], op.types[0], op.primitive, std::move(in));
      else {
        auto out = A::make_arrays(op.shapes, op.types, op.primitive, in);
        for (auto &x : out)
          v.push_back(std::move(x));
      }
    }
    V output;
    for (auto i : result)
      output.push_back(get(i));
    return output;
  }
};
#include "loop.h"
NB_MODULE(_d8, m) {
  nb::class_<Loop>(m, "Loop")
      .def("__next__", &Loop::next)
      .def("close", &Loop::close);
  m.def("decode", &decode<false>);
  m.def("adaptive", &decode<true>);
  nb::class_<Graph>(m, "Graph")
      .def(nb::init<const V &, const V &>())
      .def("__call__", &Graph::run)
      .def_prop_ro("nodes", [](Graph &g) { return g.ops.size(); });
}
