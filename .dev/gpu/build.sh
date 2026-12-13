set -eu
clang++ -O2 -std=c++17 -include memory -dynamiclib -fobjc-arc -framework Metal -framework Foundation .dev/gpu/times.mm -o .dev/gpu/times.dylib
