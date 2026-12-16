#pragma once
#include "metal_plan.h"
namespace replay {
using V = std::vector<A>;
struct Node {
  std::vector<size_t> inputs;
  std::vector<gbr::Shape> shapes;
  std::vector<gbr::Dtype> types;
  std::shared_ptr<gbr::Primitive> primitive;
};
struct Graph {
  std::vector<Node> ops;
  V constants;
  std::vector<size_t> result;
  std::vector<gbr::Shape> shapes;
  std::vector<gbr::Dtype> types;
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
    lower(out);
  }
  void lower(const V &outputs) {
    using namespace native;
    for (auto &op : ops)
      if (!dynamic_cast<Plan *>(op.primitive.get())) return;
    Node layer;
    vector<Binding> slots;
    for (size_t i = 0; i < shapes.size(); ++i) {
      layer.inputs.push_back(i);
      slots.push_back(in(i));
    }
    for (size_t i = 0; i < constants.size(); ++i)
      layer.inputs.push_back(~i);

    vector<Dispatch> steps;
    vector<size_t> offsets;
    size_t bytes = Workspace::capacity;
    size_t independent = shapes.size();
    for (auto &op : ops) {
      auto &plan = static_cast<Plan &>(*op.primitive);
      size_t base = slots.size();
      // Unpooled nodes have disjoint output ranges. Delay the barrier until
      // the first consumer or the next use of the shared scratch region.
      if (plan.workspace) independent = base + op.shapes.size();
      else {
        for (auto id : op.inputs)
          if (id >= independent && id < base) independent = base;
        if (independent < base) steps.back().fence = false;
      }
      for (size_t i = 0; i < op.shapes.size(); ++i) {
        auto it = find(result.begin(), result.end(), slots.size());
        if (it != result.end()) {
          slots.push_back(out(it - result.begin()));
        } else {
          bytes = (bytes + 255) & ~size_t(255);
          slots.push_back(tmp(offsets.size()));
          offsets.push_back(bytes);
          size_t size = op.types[i].size();
          for (int dim : op.shapes[i]) size *= dim;
          bytes += size;
        }
      }
      size_t scratch = offsets.size();
      offsets.insert(offsets.end(), plan.offsets.begin(), plan.offsets.end());
      for (auto step : plan.steps) {
        for (auto &binding : step.bindings) {
          if (binding.source == Binding::Input) {
            size_t id = op.inputs.at(binding.index);
            binding = id < count ? slots.at(id) : in(shapes.size() + ~id);
          } else if (binding.source == Binding::Output) {
            binding = slots.at(base + binding.index);
          } else {
            binding.index += scratch;
          }
        }
        steps.push_back(std::move(step));
      }
    }
    for (auto &value : outputs) {
      layer.shapes.push_back(value.shape());
      layer.types.push_back(value.dtype());
    }
    layer.primitive = make_shared<Plan>(std::move(steps),std::move(offsets),bytes);
    count = shapes.size();
    for (auto &id : result) id = count++;
    ops = {std::move(layer)};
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
}
