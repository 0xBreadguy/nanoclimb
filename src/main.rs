#[cfg(not(target_family = "wasm"))]
fn main() -> std::process::ExitCode {
    nanoclimb::main_entry()
}

#[cfg(target_family = "wasm")]
fn main() {}
