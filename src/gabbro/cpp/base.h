#pragma once
#include "cli/runtime.h"
#include "rattle/constants.h"
#include <json-c/json.h>
#include "gabbro/backend.h"
#include <array>
#include <optional>
#include <sstream>
#include <functional>
#include <cmath>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <unordered_map>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

using A = gbr::array;
using namespace std;
using Clock = chrono::steady_clock;
using J = json_object*;
using Json = unique_ptr<json_object, decltype(&json_object_put)>;
inline Json own(J x) {
    if (!x) throw invalid_argument("Invalid JSON");
    return Json(x, json_object_put);
}
inline J get(J x, const string& k) { return json_object_object_get(x,k.c_str()); }
inline int num(J x, const string& k) { return json_object_get_int(get(x,k)); }
inline string str(J x) {
    if (!json_object_is_type(x,json_type_string)) throw invalid_argument("Expected a string");
    return {json_object_get_string(x),size_t(json_object_get_string_len(x))};
}
inline double seconds(Clock::time_point t) {
    return chrono::duration<double>(Clock::now()-t).count();
}
inline A halfval(float x) { return A(x,gbr::float16); }
inline A fp16(const A& x) { return gbr::astype(x,gbr::float16); }
inline A fp32(const A& x) { return gbr::astype(x,gbr::float32); }
inline A rows(const A& x,int start,int end) {
    return gbr::slice(x,{start,0},{end,x.shape(1)});
}
