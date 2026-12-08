// swift-tools-version:6.0
// swift build -Xcc -I<include dir> -Xlinker -L<lib dir> -Xlinker -rpath -Xlinker <lib dir>
// Without the flags: the deb / rpm layout under /opt/creekdb. Nothing is published.
import PackageDescription

let package = Package(
    name: "Creekdb",
    products: [.library(name: "Creekdb", targets: ["Creekdb"])],
    targets: [
        .systemLibrary(name: "CCreekdb", path: "Sources/CCreekdb"),
        .target(
            name: "Creekdb", dependencies: ["CCreekdb"],
            cSettings: [.unsafeFlags(["-I/opt/creekdb/include"])],
            swiftSettings: [.unsafeFlags(["-Xcc", "-I/opt/creekdb/include"])],
            linkerSettings: [.unsafeFlags(["-L/opt/creekdb/lib", "-Xlinker", "-rpath", "-Xlinker", "/opt/creekdb/lib"])]),
        .executableTarget(name: "CreekdbDriverTest", dependencies: ["Creekdb"]),
    ])
