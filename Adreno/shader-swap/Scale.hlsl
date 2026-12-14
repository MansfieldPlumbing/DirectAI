// Contract: llama.cpp dcd387a412ca54e172a8d60eb71ef6753850c8ca,
// scale.comp and generic_unary_head.glsl. FP32 shader substitution test.
struct Parameters {
    uint ne;
    uint ne00; uint ne01; uint ne02; uint ne03;
    uint nb00; uint nb01; uint nb02; uint nb03;
    uint ne10; uint ne11; uint ne12; uint ne13;
    uint nb10; uint nb11; uint nb12; uint nb13;
    uint misalign_offsets;
    float param1; float param2; float param3; float param4;
    uint ne0_012mp; uint ne0_01mp; uint ne0_0mp; uint ne0_Ls;
    uint ne1_012mp; uint ne1_01mp; uint ne1_0mp; uint ne1_Ls;
};

[[vk::push_constant]] ConstantBuffer<Parameters> p;
[[vk::binding(0, 0)]] StructuredBuffer<float> inputValues;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> outputValues;

[numthreads(128, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint index = id.z * 262144u + id.y * 512u + id.x;
    uint inputOffset = p.misalign_offsets >> 16;
    uint outputOffset = p.misalign_offsets & 0xffffu;
    // Keep the upstream dispatch denominator: 128 threads * 4 elements.
    [unroll] for (uint iteration = 0; iteration < 4; ++iteration) {
        if (index < p.ne) {
            precise float value = inputValues[inputOffset + index] * p.param1 + p.param2;
            outputValues[outputOffset + index] = value;
        }
        index += 128u;
    }
}
