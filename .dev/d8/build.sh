set -eu
p=.venv/lib/python3.11/site-packages
n=$p/nanobind
m="$PWD/$p/mlx"
d=.dev/d8
py=$(python -c 'import sysconfig;print(sysconfig.get_paths()["include"])')
build_object() {
    clang++ -fPIC -O3 -std=c++20 -fvisibility=hidden -DNDEBUG -DNB_DOMAIN=mlx -I"$py" -I"$n/include" -I"$n/ext/robin_map/include" -I"$m/include" -c "$1" -o "$2"
}
if [ ! -e "$d/nb.o" ];then build_object "$n/src/nb_combined.cpp" "$d/nb.o";fi
build_object "$d/graph.cpp" "$d/graph.o"
clang++ -bundle -Wl,-undefined,dynamic_lookup -Wl,-rpath,"$m/lib" -L"$m/lib" -lmlx "$d/nb.o" "$d/graph.o" -o "$d/_d8.so"
