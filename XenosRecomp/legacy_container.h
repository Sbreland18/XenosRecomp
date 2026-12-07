#pragma once

// Older shader container format (flags 0x102A0E00 pixel / 0x102A0E01 vertex), produced by the
// Xbox 360 shader compiler 2.0.1901 and found in Condemned: Criminal Origins. The recompiler
// works on the newer 0x102A11xx layout (shader.h), so an older container is rewritten into
// that layout before recompiling.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

// True if the bytes at data start a plausible older container that fits in the given size
// (flags, header and microcode sizes in range); the container size is returned in dataSize.
bool isLegacyShaderContainer(const uint8_t* data, size_t size, size_t& dataSize);

// Rewrites an older container into the newer layout. Returns false, with a reason in error,
// if a field does not match what the converter knows how to map.
bool convertLegacyShaderContainer(const uint8_t* data, size_t size, std::vector<uint8_t>& out, std::string& error);
