#pragma once
#include "metal_plan.h"
namespace replay {
using V = std::vector<A>;
struct Node {
  std::vector<size_t> inputs;
  std::vector<bool> consume;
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
  bool lowered = false;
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
    struct Frame {
      A tensor;
      Node node;
    };
    std::vector<Frame> stack;
    auto attach = [&](size_t id) {
      (stack.empty() ? result : stack.back().node.inputs).push_back(id);
    };
    auto visit = [&](const A &x) {
      auto pos = ids.find(x.id());
      if (pos != ids.end()) {
        if (pos->second < args.size())
          used[pos->second] = true;
        attach(pos->second);
        return false;
      }
      if (!x.has_primitive() || x.status() != A::Status::unscheduled) {
        size_t id = ~constants.size();
        constants.push_back(x);
        ids.emplace(x.id(), id);
        attach(id);
        return false;
      }
      stack.push_back({x, {}});
      return true;
    };
    auto visit_root = [&](unsigned i) { return visit(out[i]); };
    auto pending_inputs = [&] {
      auto &frame = stack.back();
      return frame.node.inputs.size() < frame.tensor.inputs().size();
    };
    auto visit_input = [&] {
      auto &frame = stack.back();
      return visit(frame.tensor.inputs()[frame.node.inputs.size()]);
    };
    auto publish_node = [&] {
      auto &[x, node] = stack.back();
      node.primitive = x.primitive_ptr();
      for (auto &y : x.outputs()) {
        if (!ids.emplace(y.id(), count++).second)
          throw std::invalid_argument("partially bound sibling outputs");
        node.shapes.push_back(y.shape());
        node.types.push_back(y.dtype());
      }
      ops.push_back(std::move(node));
      size_t id = ids.at(x.id());
      stack.pop_back();
      attach(id);
    };
    size_t roots = out.size();
#include "rattle/graph_visit.inc"
    for (size_t i = 0; i < used.size(); i++)
      if (!used[i])
        throw std::invalid_argument("unconnected dynamic input " +
                                    std::to_string(i));
    std::vector<size_t> last(count);
    std::vector<size_t> external(count, result.size());
    size_t nodes = ops.size(), slots = count, outputs = result.size();
    auto input_count = [&](size_t i) { return ops[i].inputs.size(); };
    auto read_slot = [&](size_t i, size_t j) { return std::min(slots, ops[i].inputs[j]); };
    auto set_last = [&](size_t id, size_t node) { last[id] = node; };
    auto mark_result = [&](size_t i, size_t end) {
      if (result[i] < count) {
        last[result[i]] = end;
        external[result[i]] = std::min(external[result[i]], i);
      }
    };
    auto schedule = [&] {
#include "rattle/graph_schedule.inc"
    };
    schedule();
    lower(out, last, external);
    if (lowered) return;
    for (auto& op : ops) op.consume.resize(op.inputs.size());
    auto last_read = [&](size_t id) { return last[id]; };
    auto consume = [&](size_t node, size_t index, size_t id) {
      ops[node].consume[index] = true;
      last[id] = nodes;
    };
    auto mark_consumed = [&] {
#include "rattle/graph_consume.inc"
    };
    mark_consumed();
  }
  void lower(const V &outputs, const std::vector<size_t>& last, const std::vector<size_t>& external) {
    using namespace native;
    size_t bytes = Workspace::capacity;
    for (auto &op : ops) {
      auto* plan = dynamic_cast<Plan *>(op.primitive.get());
      if (!plan) return;
      if (plan->workspace) bytes = std::max(bytes, size_t(plan->workspace->length()));
    }
    Node layer;
    vector<Binding> slots;
    for (size_t i = 0; i < shapes.size(); ++i) {
      slots.push_back(in(i));
    }

    vector<Dispatch> steps;
    vector<size_t> offsets;
    size_t independent = shapes.size();
    struct Block { size_t offset, size, last; };
    vector<Block> blocks;
    size_t completed = 0;
    for (size_t node = 0; node < ops.size(); ++node) {
      auto &op = ops[node];
      auto &plan = static_cast<Plan &>(*op.primitive);
      size_t base = slots.size();
      auto graph_fence = [&] {
        size_t outputs = op.shapes.size(), inputs = op.inputs.size();
        bool workspace = bool(plan.workspace);
        auto depends_on = [&](size_t i, size_t first, size_t end) {
          return op.inputs[i] >= first && op.inputs[i] < end;
        };
        auto drop_fence = [&] { steps.back().fence = false; };
#include "rattle/graph_fence.inc"
      };
      independent = graph_fence();
      if (!steps.empty() && steps.back().fence) completed = node;
      auto allocate = [&](size_t width, size_t outputs) {
        size_t size = 0;
        auto external_index = [&](size_t id) { return external[id]; };
        auto bind_output = [&](size_t index) { slots.push_back(out(index)); };
        auto last_read = [&](size_t id) { return last[id]; };
        auto block_count = [&] { return blocks.size(); };
        auto find_block = [&](size_t i, size_t completed) {
          size = op.types[i].size();
          for (int dim : op.shapes[i]) size *= dim;
          size_t count = blocks.size();
          auto last_use = [&](size_t j) { return blocks[j].last; };
          auto fits = [&](size_t j) { return blocks[j].size >= size; };
          auto smaller = [&](size_t a, size_t b) { return blocks[a].size < blocks[b].size; };
#include "rattle/graph_slot.inc"
        };
        auto reserve_block = [&](size_t) {
          bytes = (bytes + 255) & ~size_t(255);
          blocks.push_back({bytes, size, 0});
          bytes += size;
        };
        auto bind_block = [&](size_t index, size_t end) {
          auto &block = blocks.at(index);
          block.last = end;
          slots.push_back(tmp(offsets.size()));
          offsets.push_back(block.offset);
        };
#include "rattle/graph_allocate.inc"
      };
      allocate(op.shapes.size(), result.size());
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
    ops = {std::move(layer)};
    lowered = true;
  }
  V run(const V &args) const {
    if (args.size() != shapes.size())
      throw std::invalid_argument("arity mismatch");
    for (size_t i = 0; i < args.size(); ++i)
      if (args[i].shape() != shapes[i] || args[i].dtype() != types[i])
        throw std::invalid_argument("shape or dtype mismatch");
    if (lowered) {
      V in;
      in.reserve(args.size() + constants.size());
      in.insert(in.end(), args.begin(), args.end());
      in.insert(in.end(), constants.begin(), constants.end());
      auto& op = ops.front();
      if (op.shapes.size() == 1)
        return {A(op.shapes[0], op.types[0], op.primitive, std::move(in))};
      return A::make_arrays(op.shapes, op.types, op.primitive, in);
    }
    V v;
    v.reserve(count);
    for (auto& arg : args) v.push_back(arg);
    auto get = [&](size_t i) -> const A & {
      return i < count ? v[i] : constants[~i];
    };
    for (auto& op : ops) {
      V in;
      in.reserve(op.inputs.size());
      for (size_t j = 0; j < op.inputs.size(); ++j) {
        auto i = op.inputs[j];
        if (op.consume[j])
          in.push_back(std::move(v[i]));
        else
          in.push_back(get(i));
      }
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
