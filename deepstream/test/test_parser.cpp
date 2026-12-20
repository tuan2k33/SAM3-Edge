#include <cassert>
#include <cstdio>

#include "../nvdsparsebbox_sam3.cpp"

static uint16_t to_half(float f)
{
    uint32_t x; std::memcpy(&x, &f, 4);
    return f == 0 ? 0 : (uint16_t)(((x >> 16) & 0x8000) | ((((x >> 23) & 0xff) - 127 + 15) << 10) | ((x >> 13) & 0x3ff));
}

static NvDsInferLayerInfo layer(const char *name, NvDsInferDataType t, void *buf, unsigned n, unsigned a, unsigned b)
{
    return {t, {3, {n, a, b}, n * a * b}, name, buf};
}

int main()
{
    float det[4][6] = {{10, 10, 50, 50, 0.9f, 0}, {12, 12, 52, 52, 0.8f, 0}, {0, 0, 100, 30, 0.7f, 1}, {60, 60, 90, 90, 0.1f, 0}};
    uint16_t det16[4][6]; for (int i = 0; i < 4; ++i) for (int j = 0; j < 6; ++j) det16[i][j] = to_half(det[i][j]);
    float mask[4][4][4]; uint16_t mask16[4][4][4];
    for (int i = 0; i < 4; ++i) for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) { mask[i][r][c] = i + 0.1f * c + 0.01f * r; mask16[i][r][c] = to_half(mask[i][r][c]); }
    NvDsInferNetworkInfo net = {100, 100, 3};
    NvDsInferParseDetectionParams params = {2, {}, {0.3f, 0.3f}};

    for (int half = 0; half < 2; ++half) {
        std::vector<NvDsInferLayerInfo> out = {half ? layer("detections", HALF, det16, 4, 6, 1) : layer("detections", FLOAT, det, 4, 6, 1)};
        out[0].inferDims.numDims = 2;
        std::vector<NvDsInferObjectDetectionInfo> objs;
        assert(NvDsInferParseSAM3Det(out, net, params, objs));
        assert(objs.size() == 2);
        assert(objs[0].classId == 0 && std::abs(objs[0].detectionConfidence - 0.9f) < 2e-3f && std::abs(objs[0].left - 10) < 0.1f);
        assert(objs[1].classId == 1);
        std::vector<NvDsInferObjectDetectionInfo> objs2;
        assert(NvDsInferParseSam3OpenDet(out, net, params, objs2) && objs2.size() == objs.size());

        NvDsInferParseDetectionParams strict = {2, {}, {0.3f, 0.95f}};
        objs.clear();
        assert(NvDsInferParseSAM3Det(out, net, strict, objs) && objs.size() == 1 && objs[0].classId == 0);

        std::vector<NvDsInferLayerInfo> both = {out[0], half ? layer("masks", HALF, mask16, 4, 4, 4) : layer("masks", FLOAT, mask, 4, 4, 4)};
        std::vector<NvDsInferInstanceMaskInfo> inst;
        assert(NvDsInferParseSAM3Full(both, net, params, inst) && inst.size() == 2);
        auto near = [](float a, float b) { return std::abs(a - b) < 3e-3f; };
        const float u0[4] = {0.1f, 0.5f, 0.9f, 1.3f};
        assert(inst[0].mask && inst[0].mask_width == 4 && inst[0].mask_height == 4 && inst[0].mask_size == 16 * sizeof(float));
        for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) assert(near(inst[0].mask[r * 4 + c], 0.1f * u0[c] + 0.01f * u0[r]));
        const float u2[8] = {0, 0.25f, 0.75f, 1.25f, 1.75f, 2.25f, 2.75f, 3}, v2[3] = {0, 0.1f, 0.5f};
        assert(inst[1].mask && inst[1].mask_width == 8 && inst[1].mask_height == 3 && std::abs(inst[1].left) < 0.1f && std::abs(inst[1].width - 100) < 0.1f);
        for (int r = 0; r < 3; ++r) for (int c = 0; c < 8; ++c) assert(near(inst[1].mask[r * 8 + c], 2 + 0.1f * u2[c] + 0.01f * v2[r]));
        for (auto &o : inst) std::free(o.mask);
    }
    std::puts("parser tests passed (float32 and float16)");
}
