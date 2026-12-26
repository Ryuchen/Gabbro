#pragma once
#include "metal_plan.h"
#include <iterator>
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
    size_t inputs = args.size();
    auto register_input = [&](size_t i) {
      auto &x = args[i];
      bool inserted = ids.emplace(x.id(), count++).second;
      shapes.push_back(x.shape());
      types.push_back(x.dtype());
      used.push_back(false);
      return inserted;
    };
    auto aliased_input = [] { throw std::invalid_argument("aliased graph inputs"); };
    auto is_used = [&](size_t i) { return bool(used[i]); };
    auto disconnected = [](size_t i) {
      throw std::invalid_argument("unconnected dynamic input " + std::to_string(i));
    };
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
      bool known = pos != ids.end();
      auto known_slot = [&] { return pos->second; };
      auto mark_input = [&] { used[pos->second] = true; };
      auto attach_known = [&] { attach(pos->second); };
      auto has_primitive = [&] { return x.has_primitive(); };
      auto scheduled = [&] { return x.status() != A::Status::unscheduled; };
      auto attach_constant = [&] {
        size_t id = ~constants.size();
        constants.push_back(x);
        ids.emplace(x.id(), id);
        attach(id);
      };
      auto push_frame = [&] { stack.push_back({x, {}}); };
#include "rattle/graph_resolve.inc"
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
    V siblings;
    auto collect_outputs = [&] {
      siblings = stack.back().tensor.outputs();
      return siblings.size();
    };
    auto register_output = [&](size_t i) {
      auto &node = stack.back().node;
      auto &y = siblings[i];
      node.shapes.push_back(y.shape());
      node.types.push_back(y.dtype());
      return ids.emplace(y.id(), count++).second;
    };
    auto partial_output = [] { throw std::invalid_argument("partially bound sibling outputs"); };
    auto publish_node = [&] {
      siblings.clear();
      auto &[x, node] = stack.back();
      node.primitive = x.primitive_ptr();
      ops.push_back(std::move(node));
      size_t id = ids.at(x.id());
      stack.pop_back();
      attach(id);
    };
    size_t roots = out.size();
#include "rattle/graph_visit.inc"
    std::vector<size_t> last(count);
    std::vector<size_t> external(count, result.size());
    size_t nodes = ops.size(), slots = count, outputs = result.size();
    auto input_count = [&](size_t i) { return ops[i].inputs.size(); };
    auto read_slot = [&](size_t i, size_t j) { return ops[i].inputs[j]; };
    auto set_last = [&](size_t id, size_t node) { last[id] = node; };
    auto result_id = [&](size_t i) { return result[i]; };
    auto export_index = [&](size_t id) { return external[id]; };
    auto mark_result = [&](size_t id, size_t index) { external[id] = index; };
    auto lower_graph = [&] { return lower(out, last, external); };
    auto reserve_flags = [&](size_t i, size_t width) { ops[i].consume.resize(width); };
    auto last_read = [&](size_t id) { return last[id]; };
    auto consume = [&](size_t node, size_t index, size_t id) {
      ops[node].consume[index] = true;
      last[id] = nodes;
    };
    auto plan_consumption = [&] {
#include "rattle/graph_consume.inc"
    };
#include "rattle/graph_schedule.inc"
  }
  bool lower(const V &outputs, const std::vector<size_t>& last, const std::vector<size_t>& external) {
    using namespace native;
    size_t bytes = 0;
    auto min_workspace = [] { return Workspace::capacity; };
    auto inspect_node = [&](size_t i) -> uint64_t {
      auto* plan = dynamic_cast<Plan *>(ops[i].primitive.get());
      if (!plan) return UINT64_MAX;
      return plan->workspace ? plan->workspace->length() : 0;
    };
    auto set_workspace = [&](size_t value) { bytes = value; };
    Node layer;
    vector<Binding> slots;
    auto bind_input = [&](size_t i) { slots.push_back(in(i)); };

    vector<Dispatch> steps;
    vector<size_t> offsets;
    size_t independent = shapes.size();
    struct Block { size_t offset, size, last; };
    vector<Block> blocks;
    size_t completed = 0;
    auto lower_node = [&](size_t node) {
      auto &op = ops[node];
      auto &plan = static_cast<Plan &>(*op.primitive);
      size_t base = slots.size();
      auto graph_fence = [&] {
        size_t outputs = op.shapes.size(), inputs = op.inputs.size();
        bool workspace = bool(plan.workspace);
        auto input_slot = [&](size_t i) { return op.inputs[i]; };
        auto drop_fence = [&] { steps.back().fence = false; };
#include "rattle/graph_fence.inc"
      };
      independent = graph_fence();
      auto allocate = [&](size_t width, size_t outputs) {
        auto fenced = [&] { return !steps.empty() && steps.back().fence; };
        auto set_completed = [&](size_t i) { completed = i; };
        auto element_bytes = [&](size_t i) { return op.types[i].size(); };
        auto rank = [&](size_t i) { return op.shapes[i].size(); };
        auto dimension = [&](size_t i, size_t j) { return op.shapes[i][j]; };
        auto external_index = [&](size_t id) { return external[id]; };
        auto bind_output = [&](size_t index) { slots.push_back(out(index)); };
        auto last_read = [&](size_t id) { return last[id]; };
        auto block_count = [&] { return blocks.size(); };
        auto find_block = [&](size_t size, size_t completed) {
          size_t count = blocks.size();
          auto last_use = [&](size_t j) { return blocks[j].last; };
          auto required_bytes = [&] { return size; };
          auto block_bytes = [&](size_t i) { return blocks[i].size; };
#include "rattle/graph_slot.inc"
        };
        auto reserve_block = [&](size_t size) {
          bytes = Workspace::layout(bytes, SIZE_MAX, {size}, [&](size_t offset) {
            blocks.push_back({offset, size, 0});
          });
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
      auto rebind = [&](size_t steps, size_t args, auto &program) {
        auto append_step = [&](size_t i) {
          program.push_back(plan.steps[i]);
          return program.back().bindings.size();
        };
        auto binding = [&](size_t i) -> Binding& { return program.back().bindings[i]; };
        auto binding_source = [&](size_t i) { return binding(i).source; };
        auto binding_index = [&](size_t i) { return binding(i).index; };
        auto resolve_input = [&](size_t i) { return op.inputs.at(i); };
        auto bind_slot = [&](size_t i, size_t id) { binding(i) = slots.at(id); };
        auto bind_constant = [&](size_t i, size_t id) { binding(i) = in(id); };
        auto bind_scratch = [&](size_t i, size_t id) { binding(i) = tmp(id); };
#include "rattle/graph_rebind.inc"
      };
      rebind(plan.steps.size(), shapes.size(), steps);
    };
    auto result_slot = [&](size_t i) { return result[i]; };
    auto external_slot = [&](size_t id) { return external[id]; };
    auto append_shape = [&](size_t i) {
      layer.shapes.push_back(outputs[i].shape());
      layer.types.push_back(outputs[i].dtype());
    };
    auto bind_result = [&](size_t i, size_t id) { result[i] = id; };
    auto publish_plan = [&] {
      layer.primitive = make_shared<Plan>(std::move(steps),std::move(offsets),bytes);
      ops = {std::move(layer)};
      lowered = true;
    };
    auto assemble = [&](size_t nodes, size_t inputs, size_t outputs) {
#include "rattle/graph_lower.inc"
    };
    return assemble(ops.size(), shapes.size(), outputs.size());
  }
  V run(const V &args) const {
    size_t provided = args.size(), expected = shapes.size();
    auto invalid_arity = [] { throw std::invalid_argument("arity mismatch"); };
    auto matches = [&](size_t i) {
      return args[i].shape() == shapes[i] && args[i].dtype() == types[i];
    };
    auto invalid_tensor = [] { throw std::invalid_argument("shape or dtype mismatch"); };
    V inputs, output, v;
    auto result_slot = [&](size_t i) { return result[i]; };
    auto output_count = [&](size_t i) { return ops[i].shapes.size(); };
    auto bind_arguments = [&] {
      inputs.reserve(args.size() + constants.size());
      inputs.insert(inputs.end(), args.begin(), args.end());
    };
    auto bind_constants = [&] { inputs.insert(inputs.end(), constants.begin(), constants.end()); };
    auto export_results = [&] {
      auto computed_count = v.size();
      if (computed_count != result.size()) output.reserve(result.size());
      auto export_all = [&] { output = std::move(v); };
      auto export_constant = [&](size_t i) { output.push_back(constants[i]); };
      auto export_input = [&](size_t i) { output.push_back(args[i]); };
      auto export_tensor = [&](size_t i) { output.push_back(v[i]); };
      size_t inputs = args.size(), outputs = result.size();
#include "rattle/graph_results.inc"
    };
    auto begin_replay = [&] {
      v.reserve(count);
      v.insert(v.end(), args.begin(), args.end());
    };
    auto input_slot = [&](size_t node, size_t i) { return ops[node].inputs[i]; };
    auto copy_tensor = [&](size_t i, bool end) { (end ? output : inputs).push_back(v[i]); };
    auto copy_constant = [&](size_t i, bool end) { (end ? output : inputs).push_back(constants[i]); };
    size_t nodes = ops.size(), outputs = result.size();
    auto begin_node = [&](size_t node) {
      auto width = ops[node].inputs.size();
      inputs.clear();
      inputs.reserve(width);
      return width;
    };
    auto consumes = [&](size_t node, size_t i) { return ops[node].consume[i]; };
    auto take_input = [&](size_t node, size_t i) { inputs.push_back(std::move(v[ops[node].inputs[i]])); };
    auto run_single = [&](size_t node, size_t slot) {
      auto &op = ops[node];
      v.emplace_back(op.shapes.at(slot), op.types.at(slot), op.primitive, std::move(inputs));
    };
    auto run_many = [&](size_t node) {
      auto &op = ops[node];
      auto out = A::make_arrays(op.shapes, op.types, op.primitive, inputs);
      if (lowered) v = std::move(out);
      else v.insert(v.end(), std::make_move_iterator(out.begin()), std::make_move_iterator(out.end()));
    };
#include "rattle/graph_replay.inc"
    return output;
  }
};
}
