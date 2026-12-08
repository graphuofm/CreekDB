{
  # CREEKDB_INCLUDE_DIR and CREEKDB_LIB_DIR locate the installed library (default: the deb / rpm layout).
  "variables": {
    "creekdb_include%": "<!(node -p \"process.env.CREEKDB_INCLUDE_DIR || '/opt/creekdb/include'\")",
    "creekdb_lib%": "<!(node -p \"process.env.CREEKDB_LIB_DIR || '/opt/creekdb/lib'\")"
  },
  "targets": [
    {
      "target_name": "creekdb_node",
      "sources": ["src/creekdb_node.cc"],
      "include_dirs": ["<(creekdb_include)"],
      "defines": ["NAPI_VERSION=8"],
      "cflags_cc!": ["-fno-exceptions", "-fno-rtti"],
      "cflags_cc": ["-std=c++17", "-fexceptions"],
      "libraries": ["-L<(creekdb_lib)", "-lcreekdb", "-Wl,-rpath,<(creekdb_lib)"]
    }
  ]
}
