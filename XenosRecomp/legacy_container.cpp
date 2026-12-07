#include "legacy_container.h"

// Older container layout, worked out from the 15 containers in Condemned's executable and
// checked against the title at run time (see the Condemned port's docs/phase2-render.md).
// All words are big-endian.
//
// Header (the "virtual" part; the microcode follows it directly):
//   +0x00 flags              0x102A0E00 pixel shader, 0x102A0E01 vertex shader
//   +0x04 virtual size       size of the header part = offset of the microcode
//   +0x08 physical size      microcode size in bytes
//   +0x0C definition table   offset, 0 if the shader has no literal constants
//   +0x10 constant table     offset of the constant table container (same format as the new one)
//   +0x14 shader             offset of the shader description
//
// Definition table: four words, a byte size, one word that is not used here (0 or an
// arbitrary value), then float4 definitions until a zero word. Each definition is one word
// followed by its values inline (the newer format keeps them in the physical part):
//   bits 20-31  register, encoded as the ALU constant index + 0x30 (vertex c0-c255 = 0x030-0x12F,
//               pixel c0-c255 = 0x130-0x22F). Checked at run time: definition 0x22E00008 of the
//               movie pixel shader lands in ALU constants 510-511 (pixel c254-c255), and 0x12F00004
//               of a vertex shader in constant 255.
//   bits 0-15   number of value dwords (4 per register)
//
// Shader description, common part (six words):
//   +0x00..+0x0C  not used by the recompiler; +0x0C was 0 in every container
//   +0x10         interpolator info, same encoding as the newer interpolatorInfo
//                 (count = (value >> 5) & 0x1F)
//   +0x14         not used by the recompiler
// Pixel shader: +0x18 a word kept as field18, +0x1C output mask (PixelShaderOutputs),
//   +0x20 interpolators (same encoding as the newer format).
// Vertex shader: +0x18 number of leading entries (the newer field18), +0x1C vertex element
//   count, +0x20 number of trailing entries, +0x24 not used, +0x28 entries: the leading ones,
//   the vertex elements, the interpolators, then the trailing ones (same encodings as the
//   newer format).
//
// No container in the title uses the pixel position input (svPos), so the converted
// container marks it as absent.

namespace
{
    constexpr uint32_t kLegacyFlags = 0x102A0E00;
    constexpr uint32_t kNewFlags = 0x102A1100;
    constexpr size_t kNewHeaderSize = 9 * 4; // ShaderContainer
    constexpr uint32_t kRegisterBias = 0x30;

    uint32_t read32(const uint8_t* p)
    {
        return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | uint32_t(p[3]);
    }

    void put32(std::vector<uint8_t>& v, uint32_t value)
    {
        v.push_back(uint8_t(value >> 24));
        v.push_back(uint8_t(value >> 16));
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

    struct Definition
    {
        uint32_t registerIndex; // 0-511, pixel constants from 256
        std::vector<uint32_t> values;
    };
}

bool isLegacyShaderContainer(const uint8_t* data, size_t size, size_t& dataSize)
{
    if (size < 0x18 || (read32(data) & 0xFFFFFFFE) != kLegacyFlags)
        return false;
    const uint32_t virtualSize = read32(data + 4), physicalSize = read32(data + 8);
    if (virtualSize < 0x24 || virtualSize > 0x10000 || (virtualSize % 4) != 0 || physicalSize == 0 ||
        physicalSize > 0x10000 || (physicalSize % 12) != 0)
        return false;
    const uint32_t constantTable = read32(data + 0x10), shader = read32(data + 0x14);
    if (constantTable == 0 || constantTable >= virtualSize || shader == 0 || shader >= virtualSize)
        return false;
    dataSize = size_t(virtualSize) + physicalSize;
    return dataSize <= size;
}

bool convertLegacyShaderContainer(const uint8_t* data, size_t size, std::vector<uint8_t>& out, std::string& error)
{
    size_t dataSize = 0;
    if (!isLegacyShaderContainer(data, size, dataSize))
    {
        error = "not an older-format shader container";
        return false;
    }

    const bool isPixelShader = (read32(data) & 1) == 0;
    const uint32_t virtualSize = read32(data + 4), physicalSize = read32(data + 8);
    const uint32_t definitionTable = read32(data + 0xC), constantTable = read32(data + 0x10), shader = read32(data + 0x14);
    auto inHeader = [&](uint32_t offset, uint32_t bytes) { return offset <= virtualSize && bytes <= virtualSize - offset; };

    // Literal constants.
    std::vector<Definition> definitions;
    if (definitionTable != 0)
    {
        if (!inHeader(definitionTable, 0x18))
        {
            error = "definition table out of range";
            return false;
        }
        const uint32_t tableBytes = read32(data + definitionTable + 0x10);
        const uint32_t begin = definitionTable + 0x14;
        if (!inHeader(begin, tableBytes) || tableBytes < 8 || (tableBytes % 4) != 0)
        {
            error = "definition table size out of range";
            return false;
        }
        const uint32_t end = begin + tableBytes;
        uint32_t p = begin + 4; // the first word is not used
        for (;;)
        {
            if (p + 4 > end)
            {
                error = "definition table has no terminator";
                return false;
            }
            const uint32_t header = read32(data + p);
            p += 4;
            if (header == 0)
                break;
            const uint32_t encoded = header >> 20, dwords = header & 0xFFFF;
            if ((header & 0xF0000) != 0 || encoded < kRegisterBias || dwords == 0 || (dwords % 4) != 0 ||
                p + 4 * dwords > end)
            {
                error = "unexpected definition header";
                return false;
            }
            const uint32_t registerIndex = encoded - kRegisterBias;
            const uint32_t registers = dwords / 4;
            if (registerIndex + registers > 512 || (isPixelShader ? registerIndex < 256 : registerIndex + registers > 256))
            {
                error = "definition register outside the shader's constant range";
                return false;
            }
            Definition definition{registerIndex, {}};
            for (uint32_t i = 0; i < dwords; i++)
                definition.values.push_back(read32(data + p + 4 * i));
            p += 4 * dwords;
            definitions.push_back(std::move(definition));
        }
        if (p != end)
        {
            error = "definition table has integer or boolean definitions, which are not mapped";
            return false;
        }
    }

    // Shader description.
    const uint32_t fixedWords = isPixelShader ? 8 : 10;
    if (!inHeader(shader, 4 * fixedWords))
    {
        error = "shader description out of range";
        return false;
    }
    auto shaderWord = [&](uint32_t index) { return read32(data + shader + 4 * index); };
    const uint32_t interpolatorInfo = shaderWord(4);
    const uint32_t interpolatorCount = (interpolatorInfo >> 5) & 0x1F;
    uint32_t entryCount;
    if (isPixelShader)
        entryCount = interpolatorCount;
    else
        entryCount = shaderWord(6) + shaderWord(7) + interpolatorCount + shaderWord(8);
    if (entryCount > 64 || !inHeader(shader + 4 * fixedWords, 4 * entryCount))
    {
        error = "shader description entries out of range";
        return false;
    }

    // Converted container: new header, the old header part copied whole (the constant table
    // container is self-relative), then the new definition table and shader description. The
    // physical part holds the microcode followed by the literal values.
    out.clear();
    for (uint32_t i = 0; i < 9; i++)
        put32(out, 0);
    out.insert(out.end(), data, data + virtualSize);

    const size_t newDefinitionTable = definitions.empty() ? 0 : out.size();
    if (!definitions.empty())
    {
        for (uint32_t i = 0; i < 4; i++)
            put32(out, 0);
        const size_t sizeOffset = out.size();
        put32(out, 0);
        uint32_t physicalOffset = physicalSize;
        for (const auto& definition : definitions)
        {
            put32(out, (definition.registerIndex << 16) | uint32_t(definition.values.size()));
            put32(out, physicalOffset);
            physicalOffset += uint32_t(definition.values.size() * 4);
        }
        put32(out, 0); // end of float4 definitions
        put32(out, 0); // no int4 definitions
        put32(out, 0); // no bool definitions
        set32(out, sizeOffset, uint32_t(out.size() - sizeOffset - 4));
    }

    const size_t newShader = out.size();
    put32(out, 0);                // physicalOffset: the microcode starts the physical part
    put32(out, physicalSize);     // size
    put32(out, 0);                // field8
    put32(out, 0xFF00);           // fieldC: no svPos register
    put32(out, 0);                // field10
    put32(out, interpolatorInfo); // interpolatorInfo
    put32(out, shaderWord(6));    // field18
    put32(out, shaderWord(7));    // pixel: outputs; vertex: vertexElementCount
    if (!isPixelShader)
        put32(out, shaderWord(8)); // field20
    for (uint32_t i = 0; i < entryCount; i++)
        put32(out, shaderWord(fixedWords + i));

    const uint32_t newVirtualSize = uint32_t(out.size());
    out.insert(out.end(), data + virtualSize, data + virtualSize + physicalSize);
    for (const auto& definition : definitions)
        for (uint32_t value : definition.values)
            put32(out, value);

    set32(out, 0x00, kNewFlags | (isPixelShader ? 0 : 1));
    set32(out, 0x04, newVirtualSize);
    set32(out, 0x08, uint32_t(out.size()) - newVirtualSize);
    set32(out, 0x0C, 0);
    set32(out, 0x10, uint32_t(kNewHeaderSize + constantTable));
    set32(out, 0x14, uint32_t(newDefinitionTable));
    set32(out, 0x18, uint32_t(newShader));
    set32(out, 0x1C, 0);
    set32(out, 0x20, 0);
    return true;
}
