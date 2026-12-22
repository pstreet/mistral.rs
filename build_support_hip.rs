// Included by the build scripts of the crates that link a HIP companion library.

/// Linker arguments that export the `extern "C"` entries of `objects` from a companion DLL:
/// unlike an ELF shared object, a DLL exports nothing by default.
fn dll_exports(rocm: &std::path::Path, objects: &[std::path::PathBuf]) -> Vec<String> {
    if !cfg!(windows) {
        return Vec::new();
    }
    let out = std::process::Command::new(rocm.join("lib/llvm/bin/llvm-nm"))
        .args(["--defined-only", "--extern-only", "--format=just-symbols"])
        .args(objects)
        .output()
        .expect("failed to run llvm-nm");
    assert!(out.status.success(), "llvm-nm failed on the HIP objects");
    let symbols = String::from_utf8_lossy(&out.stdout);
    // C++ names are mangled with `?`, and nothing looks them up.
    let names: std::collections::BTreeSet<&str> = symbols
        .lines()
        .map(str::trim)
        .filter(|s| !s.is_empty() && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_'))
        .collect();
    let def = std::path::PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("exports.def");
    let names: Vec<&str> = names.into_iter().collect();
    std::fs::write(&def, format!("EXPORTS\n{}\n", names.join("\n"))).expect("write exports.def");
    vec![format!("-Wl,/DEF:{}", def.display())]
}
