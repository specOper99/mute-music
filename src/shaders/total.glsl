#extension GL_KHR_shader_subgroup_arithmetic : require
// The sum and the highest of what all invocations of a group have.
shared float part[64];
float total(float v) {
    v = subgroupAdd(v);
    if (gl_NumSubgroups > 1) {
        if (subgroupElect()) part[gl_SubgroupID] = v;
        barrier();
        v = 0.0;
        for (uint i = 0; i < gl_NumSubgroups; i++) v += part[i];
        barrier();
    }
    return v;
}
float highest(float v) {
    v = subgroupMax(v);
    if (gl_NumSubgroups > 1) {
        if (subgroupElect()) part[gl_SubgroupID] = v;
        barrier();
        for (uint i = 0; i < gl_NumSubgroups; i++) v = max(v, part[i]);
        barrier();
    }
    return v;
}
