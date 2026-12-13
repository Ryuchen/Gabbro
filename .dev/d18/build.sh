set -eu
.dev/run clang -std=c17 -O3 -mcpu=apple-m1 -Wall -Wextra -Werror -fblocks -dynamiclib .dev/d18/neon.c -o .dev/d18/neon.dylib
