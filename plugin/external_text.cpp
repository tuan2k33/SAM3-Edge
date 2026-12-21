#include <NvInferRuntime.h>
#include <cuda_runtime_api.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

using namespace nvinfer1;

namespace
{
constexpr int32_t kCap = 64;
constexpr int32_t kLen = 32;
constexpr int32_t kDim = 256;
constexpr size_t kFeatSlot = size_t(kLen) * kDim * sizeof(uint16_t);
constexpr int32_t kGenMod = 8;
constexpr uint16_t kHalfInt[kGenMod] = {0x0000, 0x3C00, 0x4000, 0x4200, 0x4400, 0x4500, 0x4600, 0x4700};

struct Store
{
    std::mutex m;
    bool ready = false;
    uint16_t* feat[2] = {nullptr, nullptr};
    uint8_t* mask[2] = {nullptr, nullptr};
    int64_t* count[2] = {nullptr, nullptr};
    uint16_t* gen[2] = {nullptr, nullptr};
    cudaEvent_t done[2] = {nullptr, nullptr};
    cudaStream_t copy = nullptr;
    std::atomic<int> active{0};
    std::atomic<uint64_t> version{0};

    bool init()
    {
        if (ready)
            return true;
        if (cudaStreamCreateWithFlags(&copy, cudaStreamNonBlocking) != cudaSuccess)
            return false;
        for (int s = 0; s < 2; ++s)
        {
            if (cudaHostAlloc(reinterpret_cast<void**>(&feat[s]), kFeatSlot * kCap, cudaHostAllocPortable) != cudaSuccess
                || cudaHostAlloc(reinterpret_cast<void**>(&mask[s]), size_t(kLen) * kCap, cudaHostAllocPortable) != cudaSuccess
                || cudaHostAlloc(reinterpret_cast<void**>(&count[s]), sizeof(int64_t), cudaHostAllocPortable) != cudaSuccess
                || cudaHostAlloc(reinterpret_cast<void**>(&gen[s]), sizeof(uint16_t), cudaHostAllocPortable) != cudaSuccess
                || cudaEventCreateWithFlags(&done[s], cudaEventDisableTiming) != cudaSuccess)
                return false;
            std::memset(feat[s], 0, kFeatSlot * kCap);
            std::memset(mask[s], 0, size_t(kLen) * kCap);
            *count[s] = 1;
            *gen[s] = kHalfInt[0];
        }
        ready = true;
        return true;
    }
};

Store& store()
{
    static Store s;
    return s;
}

int32_t readInt(PluginFieldCollection const* fc, char const* name, int32_t fallback)
{
    for (int32_t i = 0; fc && i < fc->nbFields; ++i)
    {
        PluginField const& f = fc->fields[i];
        if (std::strcmp(f.name, name) != 0 || !f.data)
            continue;
        if (f.type == PluginFieldType::kINT32)
            return *static_cast<int32_t const*>(f.data);
        if (f.type == PluginFieldType::kINT64)
            return static_cast<int32_t>(*static_cast<int64_t const*>(f.data));
    }
    return fallback;
}

class ExternalText : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime
{
public:
    ExternalText(int32_t k, int32_t dynamic) : mK(k), mDynamic(dynamic)
    {
        mFields.emplace_back("k", &mK, PluginFieldType::kINT32, 1);
        mFields.emplace_back("dynamic", &mDynamic, PluginFieldType::kINT32, 1);
        mFc.nbFields = static_cast<int32_t>(mFields.size());
        mFc.fields = mFields.data();
    }

    IPluginCapability* getCapabilityInterface(PluginCapabilityType type) noexcept override
    {
        if (type == PluginCapabilityType::kBUILD)
            return static_cast<IPluginV3OneBuild*>(this);
        if (type == PluginCapabilityType::kRUNTIME)
            return static_cast<IPluginV3OneRuntime*>(this);
        return static_cast<IPluginV3OneCore*>(this);
    }

    IPluginV3* clone() noexcept override
    {
        return new ExternalText(mK, mDynamic);
    }

    AsciiChar const* getPluginName() const noexcept override
    {
        return "OvdExternalText";
    }

    AsciiChar const* getPluginVersion() const noexcept override
    {
        return "2";
    }

    AsciiChar const* getPluginNamespace() const noexcept override
    {
        return "";
    }

    int32_t getNbOutputs() const noexcept override
    {
        return mDynamic ? 4 : 3;
    }

    int32_t configurePlugin(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) noexcept override
    {
        return 0;
    }

    int32_t getOutputDataTypes(DataType* out, int32_t nbOutputs, DataType const*, int32_t) const noexcept override
    {
        out[0] = DataType::kHALF;
        out[1] = DataType::kBOOL;
        if (nbOutputs > 3)
            out[2] = DataType::kINT64;
        out[nbOutputs - 1] = DataType::kHALF;
        return 0;
    }

    int32_t getOutputShapes(DimsExprs const*, int32_t, DimsExprs const*, int32_t, DimsExprs* outputs, int32_t nbOutputs,
        IExprBuilder& eb) noexcept override
    {
        IDimensionExpr const* rows = eb.constant(mK);
        if (mDynamic)
        {
            rows = eb.declareSizeTensor(2, *eb.constant(mK), *eb.constant(mK));
            outputs[2].nbDims = 0;
        }
        outputs[0].nbDims = 3;
        outputs[0].d[0] = rows;
        outputs[0].d[1] = eb.constant(kLen);
        outputs[0].d[2] = eb.constant(kDim);
        outputs[1].nbDims = 2;
        outputs[1].d[0] = rows;
        outputs[1].d[1] = eb.constant(kLen);
        outputs[nbOutputs - 1].nbDims = 1;
        outputs[nbOutputs - 1].d[0] = eb.constant(1);
        return 0;
    }

    bool supportsFormatCombination(int32_t pos, DynamicPluginTensorDesc const* io, int32_t nbInputs, int32_t) noexcept override
    {
        PluginTensorDesc const& d = io[pos].desc;
        if (d.format != TensorFormat::kLINEAR)
            return false;
        if (pos < nbInputs)
            return true;
        int32_t o = pos - nbInputs;
        if (o == 0)
            return d.type == DataType::kHALF;
        if (o == 1)
            return d.type == DataType::kBOOL;
        if (o == getNbOutputs() - 1)
            return d.type == DataType::kHALF;
        return d.type == DataType::kINT64;
    }

    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override
    {
        return 0;
    }

    int32_t enqueue(PluginTensorDesc const*, PluginTensorDesc const*, void const* const*, void* const* outputs, void*,
        cudaStream_t stream) noexcept override
    {
        Store& s = store();
        std::lock_guard<std::mutex> lock(s.m);
        if (!s.init())
            return 1;
        int a = s.active.load();
        int32_t rows = mK;
        if (mDynamic)
        {
            int64_t k = *s.count[a];
            rows = static_cast<int32_t>(k < 1 ? 1 : (k > mK ? mK : k));
            if (cudaMemcpyAsync(outputs[2], s.count[a], sizeof(int64_t), cudaMemcpyHostToDevice, stream) != cudaSuccess)
                return 1;
        }
        if (cudaMemcpyAsync(outputs[0], s.feat[a], kFeatSlot * rows, cudaMemcpyHostToDevice, stream) != cudaSuccess
            || cudaMemcpyAsync(outputs[1], s.mask[a], size_t(kLen) * rows, cudaMemcpyHostToDevice, stream) != cudaSuccess
            || cudaMemcpyAsync(outputs[getNbOutputs() - 1], s.gen[a], sizeof(uint16_t), cudaMemcpyHostToDevice, stream) != cudaSuccess)
            return 1;
        cudaEventRecord(s.done[a], stream);
        return 0;
    }

    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override
    {
        return clone();
    }

    PluginFieldCollection const* getFieldsToSerialize() noexcept override
    {
        return &mFc;
    }

private:
    int32_t mK;
    int32_t mDynamic;
    std::vector<PluginField> mFields;
    PluginFieldCollection mFc{};
};

class ExternalTextCreator : public IPluginCreatorV3One
{
public:
    ExternalTextCreator()
    {
        mFields.emplace_back("k", nullptr, PluginFieldType::kINT32, 1);
        mFields.emplace_back("dynamic", nullptr, PluginFieldType::kINT32, 1);
        mFc.nbFields = static_cast<int32_t>(mFields.size());
        mFc.fields = mFields.data();
    }

    IPluginV3* createPlugin(AsciiChar const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override
    {
        int32_t k = readInt(fc, "k", 1);
        if (k < 1 || k > kCap)
            return nullptr;
        return new ExternalText(k, readInt(fc, "dynamic", 0));
    }

    PluginFieldCollection const* getFieldNames() noexcept override
    {
        return &mFc;
    }

    AsciiChar const* getPluginName() const noexcept override
    {
        return "OvdExternalText";
    }

    AsciiChar const* getPluginVersion() const noexcept override
    {
        return "2";
    }

    AsciiChar const* getPluginNamespace() const noexcept override
    {
        return "";
    }

private:
    std::vector<PluginField> mFields;
    PluginFieldCollection mFc{};
};

ExternalTextCreator gCreator;

struct Registrar
{
    Registrar()
    {
        getPluginRegistry()->registerCreator(gCreator, "");
    }
} gRegistrar;
}

extern "C" __attribute__((visibility("default"))) int ovd_set_text(void const* feat, void const* mask, int k)
{
    if (k < 0 || k > kCap)
        return 2;
    Store& s = store();
    int slot;
    {
        std::lock_guard<std::mutex> lock(s.m);
        if (!s.init())
            return 1;
        slot = 1 - s.active.load();
    }
    cudaEventSynchronize(s.done[slot]);
    std::lock_guard<std::mutex> lock(s.m);
    if (k > 0
        && (cudaMemcpyAsync(s.feat[slot], feat, kFeatSlot * k, cudaMemcpyDefault, s.copy) != cudaSuccess
            || cudaMemcpyAsync(s.mask[slot], mask, size_t(kLen) * k, cudaMemcpyDefault, s.copy) != cudaSuccess
            || cudaStreamSynchronize(s.copy) != cudaSuccess))
        return 1;
    std::memset(reinterpret_cast<uint8_t*>(s.feat[slot]) + kFeatSlot * k, 0, kFeatSlot * (kCap - k));
    std::memset(s.mask[slot] + size_t(kLen) * k, 0, size_t(kLen) * (kCap - k));
    *s.count[slot] = k < 1 ? 1 : k;
    *s.gen[slot] = kHalfInt[(s.version.load() + 1) % kGenMod];
    s.active.store(slot);
    s.version.fetch_add(1);
    return 0;
}

extern "C" __attribute__((visibility("default"))) unsigned long long ovd_text_version()
{
    return store().version.load();
}
