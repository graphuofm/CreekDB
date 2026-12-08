#pragma once

#include <cstdint>
#include <vector>

namespace creekdb::tsuite {

// splitmix64(0), H(0,0), H(42,0,0,0,0,0), H(1..6), H(7,0,0,3,INT64_MIN,0), pick(~0,10), pick(0,10),
// then the three step keys of the QY-06 vector and their picks, all computed by a device kernel.
std::vector<uint64_t> rngVectorsOnDevice();

} // namespace creekdb::tsuite
