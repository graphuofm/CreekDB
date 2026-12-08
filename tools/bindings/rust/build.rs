// Links libcreekdb.so from CREEKDB_LIB_DIR (default: the deb / rpm layout). The rpath covers this package's
// own tests and examples; a program using the crate sets its own rpath or LD_LIBRARY_PATH.
fn main() {
    println!("cargo:rerun-if-env-changed=CREEKDB_LIB_DIR");
    let dir = std::env::var("CREEKDB_LIB_DIR").unwrap_or_else(|_| "/opt/creekdb/lib".to_string());
    println!("cargo:rustc-link-search=native={dir}");
    println!("cargo:rustc-link-lib=dylib=creekdb");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{dir}");
}
