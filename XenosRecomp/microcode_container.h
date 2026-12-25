#pragma once

// Containers synthesised from bare Xenos microcode, for callers that see shaders the way the
// GPU does (a command processor receiving IM_LOAD packets) rather than as D3D containers.
// The synthesised container has a fixed, generic interface:
//   - float4 constants: one array "C" covering registers 0-255 of the shader's half of the
//     ALU constant file;
//   - samplers: s0-s31, one per texture fetch constant;
//   - vertex inputs: one TEXCOORDn element per vertex fetch instruction, in instruction order
//     (at most 16);
//   - interpolators: TEXCOORD0-15. A vertex shader exports interpolator n to TEXCOORDn; a
//     pixel shader receives TEXCOORDn in register rn for the first interpolatorCount registers.
// Literal constants are not part of microcode: they are in the constant file already.

#include <cstdint>
#include <vector>

struct MicrocodeVertexFetch
{
    uint32_t address = 0;       // instruction slot of the fetch
    uint32_t usageIndex = 0;    // TEXCOORDn input it reads
    uint32_t fetchConstant = 0; // vertex fetch constant 0-95 (two dwords each from fetch register 0)
    uint32_t offset = 0;        // in dwords, from the start of the element
    uint32_t stride = 0;        // in dwords
    uint32_t format = 0;        // Xenos vertex format (k_32_32_FLOAT = 37, ...)
    bool isSigned = false;      // formatCompAll: signed components
    bool signedRfNoZero = false; // signedRfModeAll: signed normalisation without the -1 clamp
    int32_t expAdjust = 0;      // result scaled by 2^expAdjust
    bool isInteger = false;     // numFormatAll: unnormalised integer
    bool isMini = false;        // mini fetch: constant and stride from the preceding full fetch
};

// Vertex fetch instructions of a vertex shader, in instruction order. microcode is in host
// byte order. Returns false if the control flow could not be walked or there are more than 16.
bool findMicrocodeVertexFetches(const uint32_t* microcode, uint32_t dwords, std::vector<MicrocodeVertexFetch>& fetches);

// True if a vertex fetch of the shader takes its index from anywhere but the vertex index the
// hardware puts in r0.x before the shader starts (instanced draws that divide the index
// themselves): an input layout cannot supply those, the shader has to read the vertex data.
bool microcodeComputesFetchIndex(const uint32_t* microcode, uint32_t dwords);

// Texture fetch constants (0-31) that the shader's texture fetch instructions read, sorted and
// without duplicates. microcode is in host byte order. Returns false if the control flow
// could not be walked.
bool findMicrocodeTextureFetches(const uint32_t* microcode, uint32_t dwords, std::vector<uint32_t>& fetchConstants);

// Builds a 0x102A11xx container around the microcode (host byte order). interpolatorCount is
// used for pixel shaders (0-16); svPosRegister is the pixel shader register that receives the
// pixel position, or 0xFF for none.
bool buildMicrocodeShaderContainer(const uint32_t* microcode, uint32_t dwords, bool isPixelShader,
    uint32_t interpolatorCount, uint32_t svPosRegister, std::vector<uint8_t>& out);
