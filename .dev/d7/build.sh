set -eu
/opt/homebrew/bin/rustc --edition=2021 --crate-type cdylib -C opt-level=3 -C panic=abort -C link-arg=-Wl,-undefined,dynamic_lookup .dev/d7/bridge.rs -o .dev/d7/bridge.dylib
