#include "microcode_container.h"

#include "shader.h"
#include "shader_code.h"

#include <algorithm>
#include <cstring>
#include <string>

namespace
{
    constexpr uint32_t kSamplerCount = 32;
    constexpr uint32_t kInterpolatorCount = 16;
    constexpr uint32_t kUsageTexCoord = 5;

    void put32(std::vector<uint8_t>& v, uint32_t value)
    {
        v.push_back(uint8_t(value >> 24));
        v.push_back(uint8_t(value >> 16));
        v.push_back(uint8_t(value >> 8));
        v.push_back(uint8_t(value));
    }

    void put16(std::vector<uint8_t>& v, uint16_t value)
    {
        v.push_back(uint8_t(value >> 8));
        v.push_back(uint8_t(value));
    }

    void set32(std::vector<uint8_t>& v, size_t offset, uint32_t value)
    {
        v[offset] = uint8_t(value >> 24);
        v[offset + 1] = uint8_t(value >> 16);
        v[offset + 2] = uint8_t(value >> 8);
        v[offset + 3] = uint8_t(value);
    }

    // Walks the exec clauses of the control flow program, as ShaderRecompiler::recompile does:
    // control flow instructions come in pairs (three dwords) at the start of the microcode and
    // end where the first clause's instructions begin.
    template <typename Visitor>
    bool forEachExecSlot(const uint32_t* microcode, uint32_t dwords, Visitor&& visit)
    {
        uint32_t limit = dwords;
        for (uint32_t pair = 0; pair * 3 + 3 <= limit; pair++)
        {
            union
            {
                ControlFlowInstruction controlFlow[2];
                struct
                {
                    uint32_t code0;
                    uint32_t code1;
                    uint32_t code2;
                    uint32_t code3;
                };
            };
            const uint32_t* p = microcode + pair * 3;
            code0 = p[0];
            code1 = p[1] & 0xFFFF;
            code2 = (p[1] >> 16) | (p[2] << 16);
            code3 = p[2] >> 16;

            for (auto& cf : controlFlow)
            {
                uint32_t address = 0, count = 0, sequence = 0;
                switch (cf.opcode)
                {
                case ControlFlowOpcode::Exec:
                case ControlFlowOpcode::ExecEnd:
                    address = cf.exec.address;
                    count = cf.exec.count;
                    sequence = cf.exec.sequence;
                    break;
                case ControlFlowOpcode::CondExec:
                case ControlFlowOpcode::CondExecEnd:
                case ControlFlowOpcode::CondExecPredClean:
                case ControlFlowOpcode::CondExecPredCleanEnd:
                    address = cf.condExec.address;
                    count = cf.condExec.count;
                    sequence = cf.condExec.sequence;
                    break;
                case ControlFlowOpcode::CondExecPred:
                case ControlFlowOpcode::CondExecPredEnd:
                    address = cf.condExecPred.address;
                    count = cf.condExecPred.count;
                    sequence = cf.condExecPred.sequence;
                    break;
                default:
                    continue;
                }
                if (count == 0)
                    continue;
                if (address * 3 < limit)
                    limit = address * 3;
                if ((address + count) * 3 > dwords)
                    return false;
                for (uint32_t i = 0; i < count; i++, sequence >>= 2)
                    visit(address + i, microcode + (address + i) * 3, (sequence & 1) != 0);
            }
        }
        return true;
    }
}

bool findMicrocodeVertexFetches(const uint32_t* microcode, uint32_t dwords, std::vector<MicrocodeVertexFetch>& fetches)
{
    fetches.clear();
    bool tooMany = false;
    MicrocodeVertexFetch lastFull;
    const bool walked = forEachExecSlot(microcode, dwords, [&](uint32_t address, const uint32_t* code, bool isFetch)
        {
            if (!isFetch)
                return;
            union
            {
                VertexFetchInstruction vertexFetch;
                struct
                {
                    uint32_t code0;
                    uint32_t code1;
                    uint32_t code2;
                };
            };
            code0 = code[0];
            code1 = code[1];
            code2 = code[2];
            if (vertexFetch.opcode != FetchOpcode::VertexFetch)
                return;
            for (const auto& f : fetches)
                if (f.address == address)
                    return; // clause visited twice
            if (fetches.size() == 32)
            {
                tooMany = true;
                return;
            }
            MicrocodeVertexFetch f;
            f.address = address;
            f.usageIndex = uint32_t(fetches.size());
            f.isMini = vertexFetch.isMiniFetch != 0;
            f.offset = uint32_t(vertexFetch.offset);
            f.format = vertexFetch.format;
            f.isSigned = vertexFetch.formatCompAll != 0;
            f.signedRfNoZero = vertexFetch.signedRfModeAll != 0;
            f.expAdjust = vertexFetch.expAdjust;
            f.isInteger = vertexFetch.numFormatAll != 0;
            if (f.isMini)
            {
                f.fetchConstant = lastFull.fetchConstant;
                f.stride = lastFull.stride;
            }
            else
            {
                f.fetchConstant = vertexFetch.constIndex * 3 + vertexFetch.constIndexSelect;
                f.stride = vertexFetch.stride;
                lastFull = f;
            }
            fetches.push_back(f);
        });
    return walked && !tooMany;
}

bool microcodeComputesFetchIndex(const uint32_t* microcode, uint32_t dwords)
{
    bool written = false, computed = false; // r0.x written so far, in instruction order
    forEachExecSlot(microcode, dwords, [&](uint32_t, const uint32_t* code, bool isFetch)
        {
            union
            {
                VertexFetchInstruction vertexFetch;
                TextureFetchInstruction textureFetch;
                AluInstruction alu;
                struct
                {
                    uint32_t code0;
                    uint32_t code1;
                    uint32_t code2;
                };
            };
            code0 = code[0];
            code1 = code[1];
            code2 = code[2];
            constexpr uint32_t kKeep = 7; // destination swizzle: lane not written
            if (!isFetch)
            {
                if (!alu.exportData)
                    written |= ((alu.vectorDest == 0 || alu.vectorDestRelative) && (alu.vectorWriteMask & 1) != 0) ||
                               ((alu.scalarDest == 0 || alu.scalarDestRelative) && (alu.scalarWriteMask & 1) != 0);
            }
            else if (vertexFetch.opcode == FetchOpcode::VertexFetch)
            {
                if (!vertexFetch.isMiniFetch)
                    computed |= written || vertexFetch.srcRegister != 0 || vertexFetch.srcRegisterAm || vertexFetch.srcSwizzle != 0;
                written |= (vertexFetch.dstRegister == 0 || vertexFetch.dstRegisterAam) && (vertexFetch.dstSwizzle & 7) != kKeep;
            }
            else
                written |= (textureFetch.dstRegister == 0 || textureFetch.dstRegisterAm) && (textureFetch.dstSwizzle & 7) != kKeep;
        });
    return computed;
}

bool findMicrocodeTextureFetches(const uint32_t* microcode, uint32_t dwords, std::vector<uint32_t>& fetchConstants)
{
    fetchConstants.clear();
    const bool walked = forEachExecSlot(microcode, dwords, [&](uint32_t, const uint32_t* code, bool isFetch)
        {
            if (!isFetch)
                return;
            union
            {
                TextureFetchInstruction textureFetch;
                struct
                {
                    uint32_t code0;
                    uint32_t code1;
                    uint32_t code2;
                };
            };
            code0 = code[0];
            code1 = code[1];
            code2 = code[2];
            if (textureFetch.opcode != FetchOpcode::TextureFetch && textureFetch.opcode != FetchOpcode::GetTextureWeights)
                return;
            const uint32_t index = textureFetch.constIndex;
            if (std::find(fetchConstants.begin(), fetchConstants.end(), index) == fetchConstants.end())
                fetchConstants.push_back(index);
        });
    std::sort(fetchConstants.begin(), fetchConstants.end());
    return walked;
}

// The pixel outputs the microcode exports to (ALU exports to PSColor0-3 and PSDepth), as the
// shader description's "outputs" bits. COLOR0 is always set: the translated shader declares
// oC0 even when it only kills or writes depth, as before.
static uint32_t findMicrocodePixelOutputs(const uint32_t* microcode, uint32_t dwords)
{
    uint32_t outputs = PIXEL_SHADER_OUTPUT_COLOR0;
    forEachExecSlot(microcode, dwords, [&](uint32_t, const uint32_t* code, bool isFetch)
        {
            if (isFetch)
                return;
            union
            {
                AluInstruction alu;
                uint32_t raw[3];
            };
            raw[0] = code[0];
            raw[1] = code[1];
            raw[2] = code[2];
            if (!alu.exportData)
                return;
            auto add = [&](uint32_t dest, uint32_t mask)
                {
                    if (mask == 0)
                        return;
                    if (dest <= uint32_t(ExportRegister::PSColor3))
                        outputs |= PIXEL_SHADER_OUTPUT_COLOR0 << dest;
                    else if (dest == uint32_t(ExportRegister::PSDepth))
                        outputs |= PIXEL_SHADER_OUTPUT_DEPTH;
                };
            // An export's vector and scalar results both go to the export register named by
            // vectorDest (a depth export is usually the scalar half: vectorDest 61, scalar mask).
            add(alu.vectorDest, alu.vectorWriteMask | alu.scalarWriteMask);
        });
    return outputs;
}

bool buildMicrocodeShaderContainer(const uint32_t* microcode, uint32_t dwords, bool isPixelShader,
    uint32_t interpolatorCount, uint32_t svPosRegister, std::vector<uint8_t>& out)
{
    if (dwords == 0 || (dwords % 3) != 0 || interpolatorCount > kInterpolatorCount)
        return false;

    std::vector<MicrocodeVertexFetch> fetches;
    if (!isPixelShader && !findMicrocodeVertexFetches(microcode, dwords, fetches))
        return false;

    out.clear();
    for (uint32_t i = 0; i < 9; i++)
        put32(out, 0); // ShaderContainer, filled in at the end

    // Constant table container: size, then D3DXSHADER_CONSTANTTABLE with offsets relative to
    // the table: header (28 bytes), constant infos (20 bytes each), names.
    const size_t containerStart = out.size();
    put32(out, 0);
    const size_t tableStart = out.size();
    const uint32_t constantCount = 1 + kSamplerCount;
    std::vector<std::string> names{"C"};
    for (uint32_t i = 0; i < kSamplerCount; i++)
        names.push_back("s" + std::to_string(i));

    std::vector<uint8_t> nameBytes;
    std::vector<uint32_t> nameOffsets;
    const uint32_t namesStart = 28 + 20 * constantCount;
    for (const auto& name : names)
    {
        nameOffsets.push_back(namesStart + uint32_t(nameBytes.size()));
        nameBytes.insert(nameBytes.end(), name.begin(), name.end());
        nameBytes.push_back(0);
    }
    const uint32_t creatorOffset = namesStart + uint32_t(nameBytes.size());
    const char creator[] = "XenosRecomp microcode";
    nameBytes.insert(nameBytes.end(), creator, creator + sizeof(creator));

    put32(out, 28);                                          // size of the header
    put32(out, creatorOffset);                               // creator
    put32(out, isPixelShader ? 0xFFFF0300 : 0xFFFE0300);     // version
    put32(out, constantCount);                               // constants
    put32(out, 28);                                          // constantInfo
    put32(out, 0);                                           // flags
    put32(out, 0);                                           // target
    for (uint32_t i = 0; i < constantCount; i++)
    {
        put32(out, nameOffsets[i]);
        put16(out, i == 0 ? 2 : 3);                          // Float4 / Sampler
        put16(out, uint16_t(i == 0 ? 0 : i - 1));            // registerIndex
        put16(out, uint16_t(i == 0 ? 256 : 1));              // registerCount
        put16(out, 0);
        put32(out, 0);                                       // typeInfo
        put32(out, 0);                                       // defaultValue
    }
    out.insert(out.end(), nameBytes.begin(), nameBytes.end());
    while (out.size() % 4)
        out.push_back(0);
    set32(out, containerStart, uint32_t(out.size() - tableStart));

    // Shader description (newer layout, see shader.h).
    const size_t shaderOffset = out.size();
    const uint32_t interpolators = isPixelShader ? interpolatorCount : kInterpolatorCount;
    put32(out, 0);                                           // physicalOffset
    put32(out, dwords * 4);                                  // size
    put32(out, 0);                                           // field8
    put32(out, (svPosRegister & 0xFF) << 8);                 // fieldC: svPos register
    put32(out, 0);                                           // field10
    put32(out, interpolators << 5);                          // interpolatorInfo
    auto interpolator = [](uint32_t i) { return i | (kUsageTexCoord << 4) | (i << 8); };
    if (isPixelShader)
    {
        put32(out, 0);                                       // field18
        put32(out, findMicrocodePixelOutputs(microcode, dwords)); // outputs: COLOR0, and what else it exports
        for (uint32_t i = 0; i < interpolators; i++)
            put32(out, interpolator(i));
    }
    else
    {
        put32(out, 0);                                       // field18
        put32(out, uint32_t(fetches.size()));                // vertexElementCount
        put32(out, 0);                                       // field20
        for (const auto& f : fetches)
            put32(out, (f.address & 0xFFF) | (kUsageTexCoord << 12) | ((f.usageIndex & 15) << 16) | ((f.usageIndex >> 4) << 31));
        for (uint32_t i = 0; i < interpolators; i++)
            put32(out, interpolator(i));
    }

    const uint32_t virtualSize = uint32_t(out.size());
    for (uint32_t i = 0; i < dwords; i++)
        put32(out, microcode[i]);

    set32(out, 0x00, 0x102A1100 | (isPixelShader ? 0 : 1));
    set32(out, 0x04, virtualSize);
    set32(out, 0x08, dwords * 4);
    set32(out, 0x10, uint32_t(containerStart));
    set32(out, 0x18, uint32_t(shaderOffset));
    return true;
}
